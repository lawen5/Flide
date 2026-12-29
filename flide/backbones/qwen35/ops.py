"""Pointwise pieces of the Qwen3.5 decoder (the Triton kernels of kernels/pointwise.py, compiled once per process
with no code generation at run time) and the last layer at the read rows. Arithmetic as in transformers' Qwen3.5
modules."""
from __future__ import annotations

import torch

from ... import settings
from ...kernels import attention as attn_kernel, pointwise as pw
from ..base import norm_eps
from ...kernels.fp8 import Fp8Weight, mm, mm_into, swiglu_mm
from ...kernels.fp8_block import Fp8BlockWeight
from ...kernels.int8 import Int8Weight


def merge(linears) -> torch.Tensor:
    """One weight matrix for several nn.Linear that read the same input; each module's weight
    becomes a row slice of it, so the HF modules keep working and no memory is added."""
    for m in linears:
        if m.bias is not None:
            raise ValueError("fused projections assume bias-free linear layers")
    w = torch.cat([m.weight.data for m in linears], 0)
    at = 0
    for m in linears:
        n = m.weight.shape[0]
        m.weight.data = w[at: at + n]
        at += n
    return w


def rms(x, w, eps: float, dtype=None):
    """`dtype`: the output's (x's by default), the products' input when x is a float32 residual stream."""
    return pw.rms_norm(x, w, eps, dtype=dtype)


# with the batch-invariant products the final norm is the Triton kernel (one program per row): torch's reduction
# changes its order with the number of rows, so a question read with its siblings would not keep its bits


def final_norm(norm, h):
    return pw.rms_norm(h, norm.weight, norm_eps(norm)) if settings.batch_invariant else norm(h)


def add_rms(h, d, w, eps: float, dtype=None, *, inplace=False):
    return pw.rms_norm(h, w, eps, residual=d, dtype=dtype, inplace=inplace)


def lerp(x, y, g: float):
    """x + g (y - x) in float32, rounded to x's type: one step of a checkpoint's recurrent depth (midloop)."""
    xf = x.float()
    return (xf + g * (y.float() - xf)).to(x.dtype)


swiglu = pw.swiglu   # the very function, so the float8 experts know it and scale its rows as they compute them


def ffn(w: dict, x, scratch=torch):
    """A layer's feed-forward on rows x: its dense MLP, or its mixture of experts (kernels/moe.py)."""
    if "experts" in w:
        from ...kernels.moe import moe

        return moe(x, w, mm, swiglu)
    gu = project(x, w["gate_up"], scratch)
    # Preserve FP8's fused SwiGLU + token scaling. The down projection
    # escapes this lease and must own its output.
    if scratch is not torch and isinstance(w["down"], (torch.Tensor, Int8Weight, Fp8BlockWeight)):
        return mm(swiglu(gu, w["inter"], scratch), w["down"])
    return swiglu_mm(gu, w["inter"], w["down"])


def ffn_add_rms(w: dict, x, h, norm_weight, eps: float):
    """Feed-forward with the next input norm; dense MLPs retain their ordinary path."""
    if "experts" in w:
        from ...kernels.moe import moe_add_rms

        return moe_add_rms(x, w, mm, swiglu, h, norm_weight, eps)
    return add_rms(h, ffn(w, x), norm_weight, eps)


def gated_rms(o, z, w, eps: float, out=None):
    return pw.gated_rms(o, z, w, eps, out)


def gated_rms_segments(parts, z, w, eps: float):
    return pw.gated_rms_segments(parts, z, w, eps)


def qk_norm_rope(q, k, cos, sin, wq, wk, eps: float, scratch=torch):
    return pw.norm_rope(q, cos, sin, wq, eps, scratch), pw.norm_rope(k, cos, sin, wk, eps, scratch)


def norm_rope(x, cos, sin, w, eps: float):
    return pw.norm_rope(x, cos, sin, w, eps)


def gate(o, g, scratch=torch):
    return pw.gate(o, g, scratch)


# The last layer when a forward is read only at some rows: every row's keys and values (what the layer's attention
# reads), but queries, attention, output projection and MLP for the read rows only. Nothing else uses the other rows'
# outputs of the last layer.


def split_rows(w, n: int):
    """A weight (`x @ w.T`) as its first n output rows and the rest, sharing its storage."""
    return (w[:n], w[n:]) if isinstance(w, torch.Tensor) else w.split(n)


def project(x, weight, scratch):
    if scratch is torch or not isinstance(weight, (torch.Tensor, Int8Weight, Fp8Weight, Fp8BlockWeight)):
        return mm(x, weight)
    dtype = x.dtype if isinstance(weight, torch.Tensor) else weight.out_dtype
    out = scratch.empty(x.shape[0], weight.shape[0], device=x.device, dtype=dtype)
    if isinstance(weight, Fp8Weight):
        weight.into(x, out, scratch=scratch)
    else:
        mm_into(x, weight, out)
    return out


def attention_qkv(m, w, x, rows, cos, sin, scratch=torch):
    """Project all KV rows and either all queries or just the final reads."""
    if rows is not None:
        return last_qkv(m, w, x, rows, cos, sin, scratch)
    T, hd = x.shape[0], m.head_dim
    nh, nkv = w["heads"]
    p = project(x, w["qkv"], scratch)
    if profile := w.get("_memory_profile"):
        profile.peak("qkv", p)
    qg = p[:, : nh * 2 * hd].view(T, nh, 2 * hd)
    q, gate = qg[..., :hd], qg[..., hd:]
    k = p[:, nh * 2 * hd: nh * 2 * hd + nkv * hd].view(T, nkv, hd)
    v = p[:, nh * 2 * hd + nkv * hd:].view(T, nkv, hd)
    q, k = qk_norm_rope(q, k, cos, sin, m.q_norm.weight, m.k_norm.weight, norm_eps(m.q_norm), scratch)
    return q, gate, k, v


def last_qkv(m, w, x, rows, cos, sin, scratch=torch):
    """Merged attention projection of the last layer: q and gate [n, heads, hd] of `rows` (q normed and rotated),
    k (normed, rotated) and v [T, kv heads, hd] of every row."""
    hd = m.head_dim
    nh, nkv = w["heads"]
    split = w.get("split")
    if split is None or split[0] is not w["qkv"]:
        split = w["split"] = (w["qkv"], *split_rows(w["qkv"], nh * 2 * hd))
    _, wq, wkv = split
    T = x.shape[0]
    kv = project(x, wkv, scratch)
    k = pw.norm_rope(kv[:, : nkv * hd].view(T, nkv, hd), cos, sin, m.k_norm.weight, norm_eps(m.q_norm), scratch)
    v = kv[:, nkv * hd:].view(T, nkv, hd)
    qg = project(x.index_select(0, rows), wq, scratch).view(-1, nh, 2 * hd)
    if profile := w.get("_memory_profile"):
        profile.peak("qkv", qg, kv)
    q = pw.norm_rope(qg[..., :hd], cos.index_select(0, rows), sin.index_select(0, rows), m.q_norm.weight,
                     norm_eps(m.q_norm), scratch)
    return q, qg[..., hd:], k, v


def rows_ranges(r, rows, cfg: dict, exact: bool = True):
    """Tile table of the queries at `rows` from every query's key ranges r [4, T]; with `exact` also their ranges
    [4, n] for the kernel's masking (else None: it masks by metadata)."""
    rr = r.index_select(1, rows)
    R = attn_kernel.block_ranges(rr[0], rr[1], rr[2], rr[3], cfg["BLOCK_M"], cfg["BLOCK_N"], exact=exact,
                                 groups=rows.shape[0])
    return R, (rr.int() if exact else None)

# SPDX-License-Identifier: Apache-2.0
