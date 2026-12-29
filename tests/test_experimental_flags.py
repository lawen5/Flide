"""Experimental CLI flags, defaults, --batch-invariant safety enforcement, and /v1/models metadata."""
from __future__ import annotations

import argparse
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from flide import settings
from flide.api import serve, server


def _parse(*opts: str):
    parser = argparse.ArgumentParser()
    serve.add_parser(parser.add_subparsers())
    return parser.parse_args(["serve", "--model", "unused", *opts])


@pytest.mark.parametrize("command,required", [
    ("run", ["--rows", "rows.jsonl", "--out", "out"]),
    ("verify", ["--requests", "rows.jsonl"]),
])
def test_offline_budget_and_prefix_flags_are_independent(command, required):
    from flide import verify
    from flide.runtime import offline

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    offline.add_parser(sub)
    verify.add_parser(sub)
    for flags, enabled in (([], False), (["--prefix-tree"], True)):
        args = parser.parse_args([command, "--model", "unused", *required, "--session-cache-gb", "2", *flags])
        assert args.experimental_prefix_tree is enabled and args.session_cache_gb == 2


def test_experimental_flags_default_off_and_auto():
    args = _parse()
    assert args.experimental_prefix_tree is False
    assert args.session_mark_dtype == "auto"

    args_on = _parse("--prefix-tree")
    assert args_on.experimental_prefix_tree is True
    assert args_on.session_mark_dtype == "auto"

    args_bf16 = _parse("--prefix-tree", "--session-mark-dtype", "bf16")
    assert args_bf16.experimental_prefix_tree is True
    assert args_bf16.session_mark_dtype == "bf16"

    with pytest.raises(SystemExit) as exc:
        _parse("--prefix-tree", "--session-mark-dtype", "fp8")
    assert exc.value.code == 2


def test_batch_invariant_refuses_bf16_marks_and_allows_fp32():
    assert settings.validate_prefix_tree_options(True, "fp32", True) == "fp32"
    assert settings.validate_prefix_tree_options(True, "bf16", False) == "bf16"
    with pytest.raises(ValueError, match="--session-mark-dtype bf16"):
        settings.validate_prefix_tree_options(True, "bf16", True)
    with pytest.raises(ValueError, match="requires --prefix-tree"):
        settings.validate_prefix_tree_options(False, "bf16", False)


def test_v1_models_reports_experimental_metadata_only_when_enabled():
    class _FakeFormat:
        name = "onejev"
        aliases = ("onejev-1.6",)
        meta_key = "meta"

    class _FakeEngine:
        def __init__(self, exp: bool, mark_dtype: str = "fp32"):
            self.format = _FakeFormat()
            self.sessions = None
            self._exp = exp
            self._mark = mark_dtype

        def experimental_features(self):
            return {"prefix_tree": True, "session_mark_dtype": self._mark} if self._exp else {}

    # Default OFF: "experimental" key is omitted completely (byte-identical default /v1/models JSON).
    app_off = server.create_app(_FakeEngine(False), model_name="test-model")
    resp_off = TestClient(app_off).get("/v1/models")
    assert resp_off.status_code == 200
    assert "experimental" not in resp_off.json()["models"][0]

    # Experimental ON: /v1/models and /stats report active flags clearly.
    app_on = server.create_app(_FakeEngine(True, "fp32"), model_name="test-model")
    client_on = TestClient(app_on)
    resp_on = client_on.get("/v1/models")
    assert resp_on.status_code == 200
    assert resp_on.json()["models"][0]["experimental"] == {"prefix_tree": True, "session_mark_dtype": "fp32"}
    stats_on = client_on.get("/stats")
    assert stats_on.status_code == 200
    assert stats_on.json()["experimental"] == {"prefix_tree": True, "session_mark_dtype": "fp32"}


def test_serve_dispatches_radix_batcher_only_when_flag_on(monkeypatch):
    import uvicorn
    from flide import formats
    from flide.runtime import engine, online

    class _Family:
        name = "fake"

        def __init__(self):
            pass

    monkeypatch.setattr(engine, "resolve_model", lambda m: m)
    monkeypatch.setattr(engine, "model_config", lambda m: None)
    monkeypatch.setattr(formats, "detect", lambda *a: _Family)
    m_eng = MagicMock()
    m_batch = MagicMock()
    m_radix = MagicMock()
    monkeypatch.setattr(engine, "Engine", m_eng)
    monkeypatch.setattr(online, "Batcher", m_batch)
    monkeypatch.setattr(online, "RadixBatcher", m_radix)
    monkeypatch.setattr(server, "create_app", MagicMock())
    monkeypatch.setattr(uvicorn, "run", MagicMock())
    monkeypatch.setattr(serve, "freeze_heap", MagicMock())

    # Default OFF uses plain Batcher and never instantiates RadixBatcher.
    serve.run(_parse())
    assert m_batch.call_count == 1
    assert m_radix.call_count == 0
    assert m_eng.call_args.kwargs["experimental_prefix_tree"] is False

    assert m_eng.call_args.kwargs["session_cache_gb"] == 0
    serve.run(_parse("--session-cache-gb", "2"))
    assert not m_eng.call_args.kwargs["experimental_prefix_tree"]
    assert m_eng.call_args.kwargs["session_cache_gb"] == 2

    # Flag ON uses RadixBatcher and auto-enables session_cache_gb='auto'.
    serve.run(_parse("--prefix-tree"))
    assert m_radix.call_count == 1
    assert m_eng.call_args.kwargs["experimental_prefix_tree"] is True
    assert m_eng.call_args.kwargs["session_cache_gb"] == "auto"
    assert "state_pool_slots" not in m_eng.call_args.kwargs
    serve.run(_parse("--prefix-tree", "--session-cache-gb", "2"))
    assert m_eng.call_args.kwargs["session_cache_gb"] == 2

# SPDX-License-Identifier: Apache-2.0

def test_mark_dtype_model_default_and_override(caplog):
    from types import SimpleNamespace

    text = SimpleNamespace(mamba_ssm_dtype="bfloat16")
    assert settings.resolve_mark_dtype(SimpleNamespace(), "auto") == "fp32"
    assert settings.resolve_mark_dtype(SimpleNamespace(text_config=text), "auto") == "bf16"
    assert settings.resolve_mark_dtype(text, "fp32") == "fp32"
    assert "Overriding model" in caplog.text
    text.mamba_ssm_dtype = "float32"
    assert settings.resolve_mark_dtype(text, "auto") == "fp32"
    assert settings.resolve_mark_dtype(text, "bf16") == "bf16"


def test_prefix_tree_replaces_state_pool_slots():
    args = _parse("--prefix-tree", "--session-mark-dtype", "bf16")
    assert args.experimental_prefix_tree and not hasattr(args, "state_pool_slots")
    with pytest.raises(SystemExit):
        _parse("--state-pool-slots", "auto")
    from flide.runtime.engine import Engine
    with pytest.raises(TypeError, match="experimental_prefix_tree"):
        Engine("unused", device="cpu", state_pool_slots="auto")
