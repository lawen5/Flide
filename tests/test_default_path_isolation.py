"""Default-path zero-touch isolation: existing 2-span kernels untouched and legacy session cache unchanged when off."""
from __future__ import annotations

import hashlib
from pathlib import Path

from flide.runtime.session import Entry, SessionCache

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_existing_2span_kernels_are_untouched():
    # Pin the fork baseline independently of which remotes CI has fetched.
    # Gluon and GDN match upstream e54c0ca. attention.py includes the optional
    # CuTe coverage mask. Any further hot-path change requires explicit review.
    protected = {
        "attention.py": "c8f81af9bfc206f64e7d09e1ad03be3d655e3da8ccbb23355fc0909af76c29c6",
        "attention_gl.py": "3168149ae80440db5912485c15f7b0bd45e7e580d70f97e51474bf2db9da873b",
        "attention_gl120.py": "48db106159fbda77ea8d8662c0117bc4d44ad0c0a2942ffaa57bdd4533e238ab",
        "gdn.py": "813055b0c6f1fa31fc881f5c4dcfbb593e7b97d0b63776081f291922eb9d4862",
        "gdn_sm90.py": "d93c944cdf6fd070be594fede3c41b75e11d95146727e36acb3c31cf6a8dd521",
    }
    for name, expected in protected.items():
        source = (REPO_ROOT / "flide/kernels" / name).read_bytes()
        assert hashlib.sha256(source).hexdigest() == expected, name


def test_legacy_session_cache_behavior_unchanged():
    # Smoke-check legacy SessionCache semantics stay intact when --prefix-tree is off.
    c = SessionCache(budget_bytes=10 ** 9, min_tokens=256, stride=256, margin=32)
    toks = list(range(10, 10 + 1024))
    e = Entry(toks[:768], {768: {"S": [1.0]}}, {})
    c.insert(e)
    hit, pos = c.match(toks)
    assert hit is e and pos == 768
    assert c.stats()["hits"] == 1

# SPDX-License-Identifier: Apache-2.0
