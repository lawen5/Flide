"""Checkpoint loading, prompt rendering and answer handling shared by pointer models."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import torch
import transformers

from flide.api.answers import _round, make_choice, make_noul, make_score
from flide.api.schema import ChoiceQuestion, NoulQuestion, SystemOneRequest, SystemOneResponse, Usage
from flide.formats.base import Format, Plan
from flide.formats.next_token import TokenRows

HEAD = "head.pt"
READ = "pointer"
LEGACY = ["<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"]
V1 = ["<|jev_state|>", "<|jev_question|>", "<|jev_option|>", "<|jev_end_option|>", "<|jev_decide|>"]
_SPECIAL = re.compile(r"<\|([A-Za-z0-9_]+)\|>")


def _meta(model_dir: str) -> dict | None:
    """The checkpoint's head.pt (the pointer head and its settings), or None when the directory has no pointer head."""
    path = Path(model_dir) / HEAD
    if not path.is_file():
        return None

    try:
        meta = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        return None
    head = meta.get("head") if isinstance(meta, dict) else None
    if not isinstance(head, dict) or not {"q.weight", "k.weight"} <= set(head):
        return None
    meta.setdefault("head_dim", head["q.weight"].shape[0])   # kev-0.5b's does not name it
    return meta


def _saved_tokenizer(model_dir: str):
    """The checkpoint's own tokenizer, of the class its tokenizer_config.json names, as it loads from its own directory
    (the directory an adapter runs from also holds its base's config.json, which would choose the base's class)."""
    cfg = json.loads((Path(model_dir) / "tokenizer_config.json").read_text())
    cls = getattr(transformers, cfg.get("tokenizer_class") or "", None) or transformers.AutoTokenizer
    return cls.from_pretrained(model_dir, local_files_only=True)


def render(v: Any, indent: int = 0, *, keep_empty=False) -> str:
    """A request value as the releases flatten it: objects as "key: value" lines, arrays as "- item" lines, nested
    values indented two spaces a level, None as nothing."""
    pad = "  " * indent
    if v is None:
        return ""
    if isinstance(v, (str, int, float, bool)):
        return str(v)
    if keep_empty and not v:
        return pad + json.dumps(v)
    if isinstance(v, list):
        return "\n".join(f"{pad}- {render(x, indent + 1, keep_empty=keep_empty).lstrip()}" for x in v)
    return "\n".join(f"{pad}{k}:\n{render(x, indent + 1, keep_empty=keep_empty)}"
                     if isinstance(x, (dict, list)) else f"{pad}{k}: {render(x)}"
                     for k, x in v.items())


def option_text(name: str, desc: Any, *, keep_empty=False) -> str:
    """An option between its delimiters: its name, then ": " and its description when it has one."""
    return name if desc is None or desc == "" else f"{name}: {render(desc, keep_empty=keep_empty)}"


def _options(q, *, keep_empty=False) -> tuple[str, list[str]]:
    """A question's kind and the text of each of its options in order (a noul is the options "no" then "yes")."""
    if isinstance(q, NoulQuestion):
        c = q.criteria
        return "noul", [option_text("no", None if c is None else c.false, keep_empty=keep_empty),
                        option_text("yes", None if c is None else c.true, keep_empty=keep_empty)]
    if isinstance(q, ChoiceQuestion):
        return "choice", [option_text(k, v, keep_empty=keep_empty) for k, v in q.criteria.items()]
    return "score", [render(x, keep_empty=keep_empty) for x in q.criteria]


class _PointerFormat(Format):
    """Shared checkpoint, tokenization and answer handling for pointer models."""

    def __init__(self, model_dir: str, tokenizer=None, temperature: float | None = None):
        """Reads head.pt and the tokenizer the release reads; `temperature` overrides the checkpoint's."""
        self.model_dir = model_dir
        self.meta = _meta(model_dir)
        if self.meta is None:
            raise ValueError(f"{model_dir}: no pointer head ({HEAD})")
        if tokenizer is None:   # the release reads its base checkpoint's tokenizer unless head.pt says it saved its own
            if self.meta.get("tokenizer_saved") or not self.meta.get("base"):
                tokenizer = _saved_tokenizer(model_dir)
            else:
                tokenizer = transformers.AutoTokenizer.from_pretrained(self.meta["base"],
                                                                       revision=self.meta.get("base_revision"))
        self.tokenizer = tokenizer
        self.delimiters = self._alphabet(self.tokenizer)
        ids = [self.tokenizer.convert_tokens_to_ids(t) for t in self.delimiters]
        if any(i is None or i == self.tokenizer.unk_token_id for i in ids):
            raise ValueError(f"{model_dir}: the tokenizer lacks the delimiters {self.delimiters}")
        self.state_id, self.question_id, self.open_id, self.close_id, self.decide_id = ids
        self.dim = int(self.meta["head_dim"])
        t = self.meta.get("temperature", 1.0) if temperature is None else temperature
        self.temperature = float(t)
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")

    def load_heads(self, backbone) -> dict[str, Any]:
        """The pointer head's q and k projections as one matrix, so a read row holds q then k."""
        h = self.meta["head"]
        w = torch.cat([h["q.weight"], h["k.weight"]]).to(backbone.device)
        b = torch.cat([h["q.bias"], h["k.bias"]]).to(backbone.device)
        return {READ: TokenRows(w, list(range(w.shape[0])), bias=b)}

    def _safe(self, text: str) -> str:
        """`text` with every <|name|> and every delimiter broken up as <¦name¦>, so no text makes a delimiter."""
        text = _SPECIAL.sub(r"<¦\1¦>", text)
        for d in self.delimiters:
            text = text.replace(d, d.replace("<", "<¦", 1).replace(">", "¦>", 1))
        return text

    def _tokens(self, text: str) -> list[int]:
        """Token ids of `text` once made safe, without special tokens."""
        return self.tokenizer(self._safe(text), add_special_tokens=False).input_ids

    def finish(self, request: SystemOneRequest, plan: Plan, outputs, **_):
        """Each question's softmax over its option logits, as a noul, choice or score answer."""
        answers = {}
        for name, kind, logits in self._question_logits(request, plan, outputs):
            probs = torch.softmax(logits, -1).tolist()
            q = request.questions[name]
            if kind == "noul":
                answers[name] = make_noul(probs[1])
            elif kind == "choice":
                answers[name] = make_choice([str(k) for k in q.criteria], probs)
            else:
                answers[name] = self._score(list(q.criteria), probs)
        usage = Usage(input_tokens=plan.tokens, output_tokens=len(plan.data))
        return SystemOneResponse(model="", answers=answers, usage=usage), {"format": self.name, "tokens": plan.tokens}


def _decision_alphabet(tok) -> list[str]:
    """The delimiters the saved tokenizer names: its own five, or the legacy or v1 set."""
    kw = getattr(tok, "init_kwargs", {})
    explicit = kw.get("jevany_decision_tokens")
    if explicit is not None:
        if not isinstance(explicit, list) or len(explicit) != 5 or len(set(explicit)) != 5:
            raise ValueError("jevany_decision_tokens must be five distinct strings")
        return explicit
    schema = kw.get("jevany_token_schema", "legacy")
    if schema not in ("legacy", "v1"):
        raise ValueError(f"unknown JevAny tokenizer schema {schema!r}")
    return LEGACY if schema == "legacy" else V1


def _check_criteria(request: SystemOneRequest) -> None:
    for name, q in request.questions.items():
        if isinstance(q, NoulQuestion) and q.criteria is not None and q.criteria.model_extra:
            raise ValueError(f"question {name!r}: noul criteria only accepts false and true")
        if q.type == "score" and len(q.criteria) < 2:
            raise ValueError(f"question {name!r}: a score needs two levels or more")


def _distance_score(levels: list, probs: list[float]):
    """Score confidence is 1 - E|level - mode| / (L - 1)."""
    a = make_score(levels, probs)
    L = len(probs)
    mode = max(range(L), key=probs.__getitem__)
    conf = 1.0 if L == 1 else 1.0 - sum(p * abs(i - mode) for i, p in enumerate(probs)) / (L - 1)
    return a.model_copy(update={"confidence": _round(conf)})


# SPDX-License-Identifier: Apache-2.0
