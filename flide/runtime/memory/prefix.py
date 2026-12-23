"""A prefix index supplies victim order. Only the manager changes physical ownership."""
from __future__ import annotations

from collections.abc import Iterable, KeysView
from typing import Protocol


class PrefixPolicy(Protocol):
    """Called under the manager lock. Candidate enumeration must be side-effect free."""

    def validate(self, key) -> None: ...
    def touch(self, key) -> None: ...
    def candidates(self, bindings: KeysView) -> Iterable: ...


class StandalonePolicy:
    """P1 compatibility without a tree. Reuse binding order without a second cache."""

    def __init__(self, bindings):
        self._bindings = bindings

    def validate(self, key):
        hash(key)

    def touch(self, key):
        self._bindings[key] = self._bindings.pop(key)

    def candidates(self, bindings):
        return iter(bindings)
