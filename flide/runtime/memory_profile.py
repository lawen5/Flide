"""Opt-in Qwen3.5 decoder accounting. Keep only Python integers, never tensor references."""
from __future__ import annotations

from ..states import _bytes
from .memory.checkpoint import PrefixCheckpoint


class MemoryProfile:
    def __init__(self):
        self.peaks = dict.fromkeys(("qkv", "gdn_projection", "gdn_states", "kv_context", "moe"), 0)
        self.copies = dict.fromkeys(("kv_restore", "kv_snapshot", "kv_cow", "gdn_restore", "conv_restore",
                                     "gdn_snapshot", "conv_snapshot",
                                     "radix_kv_clone", "radix_mark_clone"), 0)

    def peak(self, name, *tensors):
        self.peaks[name] = max(self.peaks[name], sum(t.nbytes for t in tensors))

    def restore(self, k, v, rows):
        if rows:
            self.copies["kv_restore"] += rows * (k.nbytes // k.shape[0] + v.nbytes // v.shape[0])

    def restore_state(self, states, conv):
        self.copies["gdn_restore"] += _bytes(states)
        self.copies["conv_restore"] += _bytes(conv)

    def snapshot(self, states=None, conv=None, kv=None):
        self.copies["gdn_snapshot"] += _bytes(states)
        self.copies["conv_snapshot"] += _bytes(conv)
        self.copies["kv_snapshot"] += _bytes(kv)

    def stats(self):
        return {"temporary_peak_bytes": self.peaks.copy(), "copy_bytes": self.copies.copy()}


def _payloads(cache):
    if cache is None:
        return
    if hasattr(cache, "root"):  # RadixKVArena, including internal nodes
        stack = list(cache.root.children.values())
        while stack:
            node = stack.pop()
            stack.extend(node.children.values())
            yield node.mark_states, node.kv_payload
    else:
        for entry in list(cache.entries.values()):
            yield entry.states, entry.kv


def _weights(layer, fused, seen):
    """Charge storage once across merged parameters, their views and packed quantized weights."""
    import torch

    def size(x):
        if isinstance(x, torch.Tensor):
            if x.is_meta:
                return 0
            storage = x.untyped_storage()
            key = (x.device, storage.data_ptr())
            if key in seen:
                return 0
            seen.add(key)
            return storage.nbytes()
        if isinstance(x, dict):
            return sum(size(v) for v in x.values())
        if isinstance(x, (list, tuple)):
            return sum(size(v) for v in x)
        if type(x).__module__.startswith(("flide.kernels.", "flide.backbones.parallel")) and hasattr(x, "__dict__"):
            return size(vars(x))
        return 0

    return size(list(layer.parameters())) + size(list(layer.buffers())) + size(fused)


def decoder_memory(engine, bb):
    """Resident layer storage and logical cache tensor bytes at sample time."""
    seen = set()
    layers = [dict(index=i, kind=kind, weight_bytes=_weights(layer, w, seen),
                   kv_bytes=0, gdn_bytes=0, conv_bytes=0)
              for i, (kind, layer, w) in enumerate(zip(bb.layer_types, bb.layers, bb._w))]
    for states, kv in _payloads(getattr(engine, "sessions", None)):
        if isinstance(kv, dict):
            for i, pair in kv.items():
                if isinstance(i, int):
                    layers[i]["kv_bytes"] += _bytes(pair)
        for mark in states.values():
            if isinstance(mark, PrefixCheckpoint):
                for i, (k, v) in mark.pool.kv.items():
                    layers[i]["kv_bytes"] += mark.position * (k[0, 0].nbytes + v[0, 0].nbytes)
                for i, (gdn, conv) in mark.pool.layer_bytes.items():
                    layers[i]["gdn_bytes"] += gdn
                    layers[i]["conv_bytes"] += conv
                continue
            for key, field in (("S", "gdn_bytes"), ("conv", "conv_bytes")):
                for i, tensors in mark.get(key, {}).items():
                    layers[i][field] += _bytes(tensors)
    totals = {key: sum(layer[key] for layer in layers)
              for key in ("weight_bytes", "kv_bytes", "gdn_bytes", "conv_bytes")}
    return {"layers": layers, "totals": totals}
