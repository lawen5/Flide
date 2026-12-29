"""Process-wide settings, fixed before an engine is built.

`batch_invariant`: matrix products, attention tiles and the final norm that keep each request's numbers the same
whatever else shares its round, so a request gets the same bits at any load (`Engine(batch_invariant=True)`,
`--batch-invariant`; slower).

`max_media_bytes`: the largest image or video a request may carry, once decoded (`--max-media-mb`, 64 by default); read
from FLIDE_MAX_MEDIA_MB, so the planning processes of `serve --frontends` hold the same."""
import logging
import os

batch_invariant = False
experimental_prefix_tree = False
session_mark_dtype = "fp32"
max_media_bytes = int(float(os.environ.get("FLIDE_MAX_MEDIA_MB", "64")) * 2 ** 20)

VALID_MARK_DTYPES = ("auto", "fp32", "bf16")


def resolve_mark_dtype(config, requested):
    """Use the text model's SSM precision unless explicitly overridden."""
    text = getattr(config, "text_config", None) or config
    value = getattr(text, "mamba_ssm_dtype", None)
    preferred = {"bfloat16": "bf16", "bf16": "bf16", "float32": "fp32", "fp32": "fp32"}.get(
        str(value).removeprefix("torch.")
    )
    if requested == "auto":
        return preferred or "fp32"
    if preferred and requested != preferred:
        logging.getLogger(__name__).warning("Overriding model mamba_ssm_dtype=%s with --session-mark-dtype %s",
                                            value, requested)
    return requested


def validate_prefix_tree_options(
    experimental: bool,
    mark_dtype: str,
    invariant: bool,
) -> str:
    """BF16 snapshots require a prefix tree and can change rounding bits."""
    if mark_dtype not in VALID_MARK_DTYPES:
        raise ValueError(f"--session-mark-dtype must be one of {VALID_MARK_DTYPES}, got {mark_dtype!r}")
    if mark_dtype == "bf16" and not experimental:
        raise ValueError("--session-mark-dtype bf16 requires --prefix-tree")
    if invariant and mark_dtype == "bf16":
        raise ValueError(
            "--session-mark-dtype bf16 cannot be combined with --batch-invariant: bf16 state compression "
            "changes rounding bits relative to an isolated full prefill. Use --session-mark-dtype fp32 or "
            "drop --batch-invariant."
        )
    return mark_dtype

# Optional backend; unsupported inputs always keep the generic Triton implementation.
attention_backend = os.environ.get("FLIDE_ATTENTION_BACKEND", "triton")

# Automatic CuTe pointwise FP8 fusion; fixed before loading and graph capture.
fp8_fusion = os.environ.get("FLIDE_FP8_FUSION", "auto")
if fp8_fusion not in ("auto", "off", "swiglu"):
    raise ValueError("FLIDE_FP8_FUSION must be auto, off or swiglu")

# SPDX-License-Identifier: Apache-2.0
