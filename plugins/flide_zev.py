"""Zev forks each question after the state and each option after its instruction. The final decision
reads the group with full attention and an independent recurrent history. Its multi-head pointer
combines per-head dot products with a residual MLP. Zev limits the total tokens across
all questions. See flide.runtime.option_tree.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from _pointer import (READ, _PointerFormat, _check_criteria, _decision_alphabet, _distance_score, _meta,
                      _options, _saved_tokenizer, render)
from flide.api.schema import NoulQuestion
from flide.formats import register
from flide.formats.base import Plan, Read


def _pointer_scores(matches, heads, layers, temperature):
    from torch.nn import functional as F
    from flide import settings

    def linear(x, layer):
        if x.is_cuda and settings.batch_invariant:
            from flide.kernels.invariant import mm
            return mm(x, layer[0]) + layer[1]
        return F.linear(x, *layer)

    width = matches.shape[-1] // heads
    scores = matches.unflatten(-1, (heads, width)).sum(-1) / math.sqrt(width)
    first, second, out = layers
    h = F.gelu(linear(torch.cat((matches, scores), -1), first))
    residual = linear(h + F.gelu(linear(h, second)), out).squeeze(-1)
    return (scores.sum(-1) / math.sqrt(heads) + residual) / temperature


class _ZevPointer:
    def __init__(self, projection, model, device):
        self.projection = projection
        self.layers = [(w.to(device), b.to(device)) for w, b in model.layers]
        self.heads, self.temperature = model.heads, model.temperature

    def __call__(self, hidden):
        return self.projection(hidden)

    def use_grouped_projection(self, capacity):
        from flide import settings

        # A graph chooses once per read bucket. Keep the merged GEMM for
        # small reads and the fixed reduction order for invariant batches.
        return capacity >= 64 and self.projection.weight.is_cuda and not settings.batch_invariant

    def score_options(self, hidden, decisions, tasks=None):
        if tasks is None or not hidden.is_contiguous():
            q, k = self(hidden).chunk(2, dim=-1)
        else:
            from flide.kernels.pointer import project

            # Q only at decision rows, K everywhere else. The packer keeps
            # the leading placeholder per group and Zev.logits drops it.
            q = k = project(hidden, self.projection.weight, self.projection.bias, tasks)
        matches = q.index_select(0, decisions) * k
        return _pointer_scores(matches, self.heads, self.layers, self.temperature)[:, None]


@register("zev", format_ids=("zev",))
class Zev(_PointerFormat):
    """Text-only causal option forks and a calibrated multi-head pointer readout."""

    backbones = ("qwen3_5", "qwen3_5_text")
    backbone_options = {"vision": False, "causal_options": True}
    max_choice_options = max_score_levels = 256
    _alphabet = staticmethod(_decision_alphabet)
    attention = "causal_options"
    _score = staticmethod(_distance_score)
    max_tokens = 65536

    @classmethod
    def detect(cls, model_dir, config, decision_config):
        meta = _meta(model_dir)
        return (meta is not None and meta.get("decision_mode") == "pointer"
                and meta.get("attention_mode") == cls.attention)

    @classmethod
    def run_dir(cls, model_dir):
        if any((Path(model_dir) / d / "adapter_config.json").exists() for d in ("", "lora")):
            raise ValueError("Zev inference requires a standalone checkpoint with embedded decision tokens")
        return model_dir

    def __init__(self, model_dir, tokenizer=None, temperature=None, max_request_tokens: int | None = None):
        if max_request_tokens is not None:
            if type(max_request_tokens) is not int or max_request_tokens < 1:
                raise ValueError("max_request_tokens must be a positive integer")
            self.max_tokens = max_request_tokens
        self.max_request_tokens = self.max_tokens
        if tokenizer is None:
            tokenizer = _saved_tokenizer(model_dir)
        super().__init__(model_dir, tokenizer, temperature)
        m = self.meta
        if (m.get("decision_mode") != "pointer" or m.get("attention_mode") != self.attention
                or m.get("chunk_interaction_layers") or m.get("multimodal")):
            raise ValueError("Zev requires causal_options with a text pointer and no chunk interaction")
        self.global_decision = bool(m.get("global_decision"))
        self.heads = int(m.get("pointer_heads", 1))
        if self.heads < 2 or self.dim % self.heads:
            raise ValueError("Zev pointer_heads must be > 1 and divide head_dim")
        self.width = self.dim // self.heads
        h = m["head"]
        hidden = h["residual.first.weight"].shape[0]
        self.layers = []
        for name, n, out in (("first", self.dim + self.heads, hidden),
                             ("second", hidden, hidden), ("out", hidden, 1)):
            w, b = (h[f"residual.{name}.{k}"].float() for k in ("weight", "bias"))
            if w.shape != (out, n) or b.shape != (out,):
                raise ValueError(f"invalid Zev residual.{name} shape")
            self.layers.append((w, b))

    def load_heads(self, backbone):
        projection = super().load_heads(backbone)[READ]
        return {READ: _ZevPointer(projection, self, backbone.device)}

    def logits(self, rows):
        x = torch.as_tensor(rows, dtype=torch.float32)
        if x.shape[-1] == 1:
            return x[1:, 0]  # Already scored and temperature-scaled on the device.
        matches = x[1:, self.dim:] * x[0, :self.dim]
        return _pointer_scores(matches, self.heads, self.layers, self.temperature)

    def _group_key(self, name, q):
        # Structured retrieval candidates with the same task share one decision.
        if self.global_decision and isinstance(q, NoulQuestion) and isinstance(q.instructions, dict):
            fields = q.instructions
            field = "candidate_passage" if "candidate_passage" in fields else "candidate"
            if isinstance(fields.get(field), str) and fields[field].strip():
                task = {k: v for k, v in fields.items() if k not in (field, "candidate_title", "candidate_heading")}
                criteria = q.criteria.model_dump(exclude_unset=True) if q.criteria is not None else None
                return ("retrieval", json.dumps([task, criteria], sort_keys=True, ensure_ascii=False))
        return ("single", name)

    def plan(self, request, **options):
        if getattr(request, "images", None) or getattr(request, "media", None):
            raise ValueError("Zev reads text only")
        _check_criteria(request)
        prefix = [self.state_id] + self._tokens(render(request.state, keep_empty=True))
        groups = {}
        for name, q in request.questions.items():
            groups.setdefault(self._group_key(name, q), []).append(name)

        suffixes, reads, segments, fields = [], [], [], {}
        for names in groups.values():
            branch, lengths, ends = [], [], []
            for name in names:
                q = request.questions[name]
                kind, texts = _options(q, keep_empty=True)
                instruction = [self.question_id] + self._tokens(render(q.instructions, keep_empty=True))
                branch.extend(instruction)
                spans = [[self.open_id] + self._tokens(t) + [self.close_id] for t in texts]
                # Match evaluation's stable length sort, then read in API order.
                order = sorted(range(len(spans)), key=lambda i: -len(spans[i]))
                lengths.append((len(instruction), *(len(spans[i]) for i in order)))
                positions = [0] * len(spans)
                for i in order:
                    branch.extend(spans[i])
                    positions[i] = len(branch) - 1
                fields[name] = (kind, len(texts), len(suffixes), len(ends))
                ends.extend(positions)
            branch.append(self.decide_id)
            suffixes.append(branch)
            reads.append((Read(READ, positions=(-1, *(e - len(branch) for e in ends))),))
            segments.append(tuple(lengths))
        plan = Plan(prefix, suffixes, reads, fields, attention=self.attention, segments=segments)
        if plan.tokens > self.max_tokens:
            raise ValueError(f"request is {plan.tokens} tokens, over the {self.max_tokens}-token limit")
        return plan

    def _question_logits(self, request, plan, outputs):
        # Project the shared decision once, but normalize each candidate independently.
        logits = [self.logits(branch[0]) for branch in outputs]
        for name in request.questions:
            kind, count, group, start = plan.data[name]
            yield name, kind, logits[group][start:start + count]


# SPDX-License-Identifier: Apache-2.0
