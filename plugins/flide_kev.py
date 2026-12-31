"""Kev family (jaredpalmer/kev-0.8b, kev-4b, kev-9b, kev-27b), JevAny (SimpleJev/JevAny-Qwen3.5-4B-LoRA and
JevAny-Qwen3.8-27B-LoRA) and Drex (nace-ai/drex-v1.5 on Qwen3.5-9B, drex-v2.0 on Qwen3.6-35B-A3B) on Qwen3.5: a pointer readout over the state and a branch per
question, as kev.serve, jevany.serve and Drex's inference.py read them.

A request has no chat template. The prefix is <|fim_prefix|> and the state; each question is a branch of its own,
<|fim_middle|> and its instructions, every option between <|box_start|> and <|box_end|>, then <|fim_suffix|>, with
positions running on from the state. Text is flattened as the releases do (objects as "key: value" lines, arrays as
"- item" lines, a choice option as "name: description", a noul as the options "no" and "yes" with the criteria's
descriptions), and every `<|name|>` in it becomes `<¦name¦>`, so no text makes a delimiter. A branch is read at its
last token (the query) and at each <|box_end|> (the options) through the checkpoint's pointer head (head.pt): q and k
projections, an option's logit k.q / sqrt(256), plus JevAny's residual MLP over k * q, divided by the checkpoint's
temperature; the answer is their softmax. Kev's adapters run unmerged on their base checkpoint and JevAny's merge into
it as the weights are read, as jevany.serve merges them. Kev tokenizes with its base checkpoint's tokenizer at the
revision head.pt names, JevAny with the one it saved, as their releases load them.

Kev takes states of up to 65,536 tokens (the first delimiter included) and question rows, the state and one branch, of
up to 73,728, and text only. JevAny takes 8,192 tokens for the state, for a row and for the whole request, 64
questions, nouls whose criteria name only false and true, and scores of two levels or more. A JevAny request may carry
up to 32 images (data URLs or base64) with one question: then the whole request is one text, each image's placeholder
between <|vision_start|> and <|vision_end|> ahead of it, through the checkpoint's processor, the images sharing a
budget of 512 x 512 pixels as the release sizes them (each at least 128 x 128), and special tokens left in the text
get the brackets ‹ and ［.

Drex is Kev's readout on merged weights, read through Nace's fork of Kev's code: the checkpoint's own tokenizer, states
and rows of up to 16,384 tokens each (`context` raises both, to at most 131,072, as KEV_CONTEXT does), refused past
them, and a score's confidence 1 - E|level - mode| / (L - 1). Its head.pt carries `state_bidir`, which Kev's does not;
the release refuses it true on a hybrid backbone, and so does Flide.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import transformers

from _pointer import (LEGACY, READ, _PointerFormat, _check_criteria, _decision_alphabet, _distance_score,
                      _meta, _options, render)
from flide.api.answers import make_score
from flide.api.schema import SystemOneRequest
from flide.formats import register
from flide.formats.base import Plan, Read
from flide.formats.next_token import NextToken


@register("kev")
class Kev(_PointerFormat):
    """Kev's pointer readout on Qwen3.5, Qwen2 and Qwen3 bases (the module docstring gives the prompt and limits)."""

    backbones = ("qwen3_5", "qwen3_5_text", "qwen2", "qwen3")   # qwen3_5_text: kev-27b's full weights
    max_choice_options = 255
    max_score_levels = 255
    max_state = 65536
    max_row = 65536 + 8192
    max_tokens: int | None = None
    max_questions: int | None = None
    images = False

    def __init__(self, model_dir: str, tokenizer=None, temperature: float | None = None):
        super().__init__(model_dir, tokenizer, temperature)
        self.scale = 1 / math.sqrt(self.dim)
        head = self.meta["head"]
        self.residual = None
        if "residual.0.weight" in head:
            self.residual = tuple(head[k].float() for k in ("residual.0.weight", "residual.0.bias", "residual.2.weight",
                                                             "residual.2.bias"))

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        """A head.pt that names its base checkpoint, as Kev's training writes it (Sieve's pointer heads, whose release
        modifies Kev's layout, do not), with none of the keys that JevAny, Drex and other pointer families add."""
        meta = _meta(model_dir)
        return (meta is not None and bool(meta.get("base")) and "decision_mode" not in meta and "head_type" not in meta
                and "state_bidir" not in meta)

    @staticmethod
    def _alphabet(tok) -> list[str]:
        """The five delimiters: state, question, option open, option close, decide."""
        return LEGACY

    def _check(self, request: SystemOneRequest) -> None:
        """Refuses what the release refuses before rendering (images, for a text-only family)."""
        if getattr(request, "images", None) and not self.images:
            raise ValueError(f"images: the {self.name} family reads text only")

    def plan(self, request: SystemOneRequest, **_) -> Plan:
        """The state as the prefix and a branch per question, read at its last token and at each option's close."""
        self._check(request)
        state = self._tokens(render(request.state))
        if len(state) + 1 > self.max_state:
            raise ValueError(f"state is {len(state) + 1} tokens, over the {self.max_state}-token limit")
        prefix = [self.state_id] + state
        suffixes, reads, fields = [], [], []
        for name, q in request.questions.items():
            kind, texts = _options(q)
            branch = [self.question_id] + self._tokens(render(q.instructions))
            ends = []
            for t in texts:
                branch += [self.open_id] + self._tokens(t) + [self.close_id]
                ends.append(len(branch) - 1)
            branch.append(self.decide_id)
            if len(prefix) + len(branch) > self.max_row:
                raise ValueError(f"question {name!r}: its row is {len(prefix) + len(branch)} tokens, over the "
                                 f"{self.max_row}-token limit")
            suffixes.append(branch)
            reads.append((Read(READ, positions=(-1, *(e - len(branch) for e in ends))),))
            fields.append((name, kind, len(texts)))
        total = len(prefix) + sum(map(len, suffixes))
        if self.max_tokens is not None and total > self.max_tokens:
            raise ValueError(f"request is {total} tokens, over the {self.max_tokens}-token limit")
        return Plan(prefix, suffixes, reads, fields)

    def logits(self, rows):
        """Option logits of one question from its head rows: the query's, then each option's."""
        x = torch.tensor(rows, dtype=torch.float32)
        q, k = x[0, : self.dim], x[1:, self.dim:]
        z = (k @ q) * self.scale
        if self.residual is not None:
            w1, b1, w2, b2 = self.residual
            z = z + (torch.nn.functional.gelu((k * q) @ w1.T + b1) @ w2.T + b2).squeeze(-1)
        return z if self.temperature == 1.0 else z / self.temperature

    def _question_logits(self, request, plan, outputs):
        for (name, kind, _), branch in zip(plan.data, outputs, strict=True):
            yield name, kind, self.logits(branch[0])

    def _score(self, levels: list, probs: list[float]):
        """A score answer, with the API's confidence."""
        return make_score(levels, probs)


@register("drex")
class Drex(Kev):
    """Drex v1.5 and v2.0: Kev's readout on merged weights, with its own limits, tokenizer and score confidence."""

    backbones = ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text")
    max_state = 16384
    max_row = 16384
    max_context = 131072

    def __init__(self, model_dir: str, tokenizer=None, temperature: float | None = None, context: int = 16384):
        """`context`: the state and row limit, as the release's KEV_CONTEXT (16,384 by default, at most 131,072)."""
        context = int(context)
        if not 1 <= context <= self.max_context:
            raise ValueError(f"context must be between 1 and {self.max_context}")
        self.max_state = self.max_row = context
        if tokenizer is None:   # as its kev.model.load_tokenizer reads it: AutoTokenizer, whatever class the config names

            tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        super().__init__(model_dir, tokenizer=tokenizer, temperature=temperature)
        if self.meta.get("state_bidir"):
            raise ValueError("state_bidir needs attention masks; hybrid backbones ignore them")

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        """A head.pt that names `state_bidir`, which only Drex's carries."""
        meta = _meta(model_dir)
        return (meta is not None and "state_bidir" in meta and "decision_mode" not in meta
                and "head_type" not in meta)

    _score = staticmethod(_distance_score)


@register("jevany")
class JevAny(Kev):
    """JevAny: Kev's readout with a residual MLP, LoRA merged as the weights are read, its own limits and images."""

    backbones = ("qwen3_5",)
    merge_lora = True
    max_choice_options = 256
    max_state = 8192
    max_row = 8192
    max_tokens = 8192
    max_questions = 64
    images = True
    max_images = 32
    pixel_budget = 512 * 512

    @property
    def processor(self):
        """The checkpoint's processor with this family's tokenizer (images only)."""
        p = getattr(self, "_processor", None)
        if p is None:
            try:
                p = transformers.AutoProcessor.from_pretrained(self.model_dir, local_files_only=True)
            except ImportError as e:
                if "orchvision" not in str(e):
                    raise
                raise ImportError("images need torchvision: pip install torchvision") from e
            p.tokenizer = self.tokenizer
            self._processor = p
        return p

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        """A head.pt whose decision_mode is "pointer"."""
        meta = _meta(model_dir)
        return (meta is not None and meta.get("decision_mode") == "pointer"
                and meta.get("attention_mode") != "causal_options")

    def __init__(self, model_dir, tokenizer=None, temperature=None):
        super().__init__(model_dir, tokenizer, temperature)
        if self.meta.get("attention_mode") == "causal_options" or self.meta.get("pointer_heads", 1) > 1:
            raise ValueError("this checkpoint needs isolated options and a multi-head pointer, use format zev")

    _alphabet = staticmethod(_decision_alphabet)

    def _check(self, request: SystemOneRequest) -> None:
        """The release's refusals: question count, noul criteria, score levels, image count, one question with images."""
        super()._check(request)
        if len(request.questions) > self.max_questions:
            raise ValueError(f"{len(request.questions)} questions, maximum is {self.max_questions}")
        _check_criteria(request)
        refs = getattr(request, "images", None) or []
        if len(refs) > self.max_images:
            raise ValueError(f"images: {len(refs)}, maximum is {self.max_images}")
        if refs and len(request.questions) != 1:
            raise ValueError("images: a request with images holds one question")

    def plan(self, request: SystemOneRequest, **options) -> Plan:
        """Kev's plan for text; with images the whole request as one text through the checkpoint's processor."""
        refs = getattr(request, "images", None) or []
        if not refs:
            return super().plan(request, **options)
        self._check(request)
        p = self.processor
        escapes = [t for t in self.tokenizer.all_special_tokens if t.startswith(("<", "["))]

        def text(v: str) -> str:
            """`v` made safe, and the special tokens left in it bracketed so the processor reads them as text."""
            v = self._safe(v)
            for t in escapes:
                v = v.replace(t, t.replace("<", "‹").replace("[", "［"))
            return v

        state = render(request.state)
        if len(self._tokens(state)) + 1 > self.max_state:
            raise ValueError(f"state is {len(self._tokens(state)) + 1} tokens, over the {self.max_state}-token limit")
        ((name, q),) = request.questions.items()
        kind, texts = _options(q)
        d = self.delimiters
        parts = [d[0], text(state), d[1], text(render(q.instructions))]
        for t in texts:
            parts += [d[2], text(t), d[3]]
        parts.append(d[4])
        lead = (p.vision_start_token + p.image_token + p.vision_end_token) * len(refs)
        size = {"shortest_edge": 32 * 32, "longest_edge": max(128 * 128, self.pixel_budget // len(refs))}
        out = p(text=[lead + "".join(parts)], images=[NextToken._open(r) for r in refs], size=size, return_tensors="pt")
        ids = out["input_ids"][0].tolist()
        if ids.count(self.question_id) != 1 or ids.count(self.decide_id) != 1 or ids[-1] != self.decide_id:
            raise ValueError("images: the delimiters do not match the question")
        start = ids.index(self.question_id)
        ends = [i for i in range(start, len(ids)) if ids[i] == self.close_id]
        if len(ends) != len(texts):
            raise ValueError("images: the delimiters do not match the options")
        if len(ids) > min(self.max_row, self.max_tokens):
            raise ValueError(f"request is {len(ids)} tokens, over the {min(self.max_row, self.max_tokens)}-token limit")
        vision = {"pixel_values": out["pixel_values"], "image_grid_thw": out["image_grid_thw"],
                  "mm_token_type_ids": (out["input_ids"][:, :start] == p.image_token_id).long()}
        reads = [(Read(READ, positions=(-1, *(e - len(ids) for e in ends))),)]
        return Plan(ids[:start], [ids[start:]], reads, [(name, kind, len(texts))], vision=vision)


# SPDX-License-Identifier: Apache-2.0
