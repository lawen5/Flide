"""A prefix index supplies victim order. Only the manager changes physical ownership."""
from __future__ import annotations

from collections.abc import Iterable, KeysView
from typing import Protocol


class ManagedPrefix:
    """Cache-owned binding. Its index controls eviction and may read through a producer fence.

    Hooks run under the allocator lock, before changing the cache reference count.
    """

    def validate_binding(self, manager, lease, ids):
        raise NotImplementedError

    def update_cache_refs(self, *, removing):
        raise NotImplementedError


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
