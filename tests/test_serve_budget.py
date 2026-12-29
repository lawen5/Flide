"""`flide serve --budget` reaches the engine; the online rounds keep their own size (one flat replay with the CUDA
graphs, the engine's budget without them)."""
import argparse
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.api import serve


class _Family:
    name = "fake"

    def __init__(self):
        pass


class ServeBudgetTests(unittest.TestCase):
    def parse(self, *options):
        parser = argparse.ArgumentParser()
        serve.add_parser(parser.add_subparsers())
        return parser.parse_args(["serve", "--model", "m", *options])

    def test_budget_reaches_the_engine(self):
        for explicit in (None, 16384, 65536, 204800):
            with self.subTest(explicit=explicit), contextlib.ExitStack() as stack:
                options = [] if explicit is None else ["--budget", str(explicit)]
                args = self.parse(*options)
                expected = explicit   # None: the engine picks it by the card's memory
                stack.enter_context(patch("flide.runtime.engine.resolve_model", return_value="m"))
                stack.enter_context(patch("flide.runtime.engine.model_config"))
                stack.enter_context(patch("flide.formats.detect", return_value=_Family))
                engine = stack.enter_context(patch("flide.runtime.engine.Engine"))
                batcher = stack.enter_context(patch("flide.runtime.online.Batcher"))
                stack.enter_context(patch("flide.api.server.create_app"))
                stack.enter_context(patch("flide.api.serve.freeze_heap"))
                http_server = stack.enter_context(patch("uvicorn.run"))
                serve.run(args)
                self.assertEqual(engine.call_args.kwargs["budget"], expected)
                self.assertEqual(batcher.call_args.args[0], engine.return_value)
                self.assertNotIn("max_round_tokens", batcher.call_args.kwargs)
                http_server.assert_called_once()

    def test_external_kv_requires_one_rank(self):
        with self.assertRaisesRegex(SystemExit, "--vllm-kv requires --tp 1"):
            serve.run(self.parse("--vllm-kv", "external", "--tp", "2"))

    def test_serve_captures_online_graphs_before_pool_planning(self):
        for kind, flags, full in (
            ("qwen3_5", [], True), ("qwen3_5", ["--no-cuda-graphs"], False),
            ("qwen3_5", ["--session-cache-gb", "1"], True),
            ("qwen3_5", ["--session-cache-gb", "auto"], True),
            ("qwen3_5", ["--prefix-tree"], False), ("qwen2", ["--prefix-tree"], True),
            ("gemma4", ["--prefix-tree"], True), ("qwen2", ["--prefix-tree", "--tp", "2"], False),
        ):
            with self.subTest(kind=kind, flags=flags), contextlib.ExitStack() as stack:
                args = self.parse("--device", "cuda:0", *flags)
                stack.enter_context(patch("flide.runtime.engine.resolve_model", return_value="m"))
                config = stack.enter_context(patch("flide.runtime.engine.model_config"))
                config.return_value.model_type = kind
                stack.enter_context(patch("flide.formats.detect", return_value=_Family))
                engine = stack.enter_context(patch("flide.runtime.engine.Engine"))
                stack.enter_context(patch("flide.runtime.online.Batcher"))
                stack.enter_context(patch("flide.runtime.online.RadixBatcher"))
                stack.enter_context(patch("flide.api.server.create_app"))
                stack.enter_context(patch("flide.api.serve.freeze_heap"))
                stack.enter_context(patch("uvicorn.run"))
                serve.run(args)
                self.assertEqual(engine.call_args.kwargs.get("capture") is True, full)

    def test_nonpositive_budgets_are_rejected(self):
        for value in ("0", "-1"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.parse("--budget", value)
                self.assertEqual(error.exception.code, 2)

    def test_conflicting_budgets(self):
        args = self.parse("--budget", "1024", "--max-batch-tokens", "2048")
        with patch("flide.runtime.engine.resolve_model", return_value="m"), \
                patch("flide.runtime.engine.model_config"), patch("flide.formats.detect", return_value=_Family):
            with self.assertRaisesRegex(SystemExit, "must agree"):
                serve.run(args)

    def test_one_budget_reaches_both_engine_and_batcher(self):
        for explicit in (16384, 65536, 204800):
            with self.subTest(explicit=explicit), contextlib.ExitStack() as stack:
                options = ["--max-batch-tokens", str(explicit)]
                args = self.parse(*options)
                expected = explicit
                stack.enter_context(patch("flide.runtime.engine.resolve_model", return_value="m"))
                stack.enter_context(patch("flide.runtime.engine.model_config"))
                stack.enter_context(patch("flide.formats.detect", return_value=_Family))
                engine = stack.enter_context(patch("flide.runtime.engine.Engine"))
                batcher = stack.enter_context(patch("flide.runtime.online.Batcher"))
                stack.enter_context(patch("flide.api.server.create_app"))
                stack.enter_context(patch("flide.api.serve.freeze_heap"))
                http_server = stack.enter_context(patch("uvicorn.run"))
                serve.run(args)
                self.assertEqual(engine.call_args.kwargs["budget"], expected)
                self.assertEqual(batcher.call_args.args[0], engine.return_value)
                self.assertEqual(batcher.call_args.kwargs["max_round_tokens"], expected)
                http_server.assert_called_once()

    def test_nonpositive_batch_budgets_are_rejected(self):
        for value in ("0", "-1"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.parse("--max-batch-tokens", value)
                self.assertEqual(error.exception.code, 2)

if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
