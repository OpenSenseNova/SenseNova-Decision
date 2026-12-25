"""Pure-Python constants and bucket helpers for the optional fast runtime."""

from __future__ import annotations

from bisect import bisect_left
import operator
import os
from typing import Any, Mapping, Sequence

DEFAULT_GRAPH_BUCKETS: tuple[int, ...] = (192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096)
WARMUP_GRAPH_BUCKETS: tuple[int, ...] = (256, 512, 1024, 2048, 4096)
CUDA_GRAPH_MODES: tuple[str, ...] = ("off", "lazy", "auto")
MAX_FUSED_SWIGLU_TOKENS: int = 32768

PROTECTED_AUX_HEAD_NAMES: tuple[str, ...] = (
    "bbox_head",
    "bbox_confidence_head",
    "temporal_head",
    "temporal_confidence_head",
)

HIGH_SMEM_MIN_BYTES: int = 200 * 1024


def resolve_cuda_graph_mode(
    mode: str | None = "lazy",
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve ``cuda_graph`` mode (``'off'``, ``'lazy'``, ``'auto'``), honoring ``SENSENOVA_CUDA_GRAPH``."""
    environ = os.environ if env is None else env
    raw_override = environ.get("SENSENOVA_CUDA_GRAPH", "").strip()
    selected = raw_override if raw_override else ("lazy" if mode is None else str(mode).strip())
    lowered = selected.lower()
    if lowered not in CUDA_GRAPH_MODES:
        raise ValueError(
            f"Invalid cuda_graph mode {selected!r}; expected one of: {', '.join(CUDA_GRAPH_MODES)}"
        )
    return lowered


def has_expandable_segments(env: Mapping[str, str] | None = None) -> bool:
    """Detect ``expandable_segments:True`` in PyTorch CUDA allocator environment variables."""
    environ = os.environ if env is None else env
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        conf = environ.get(key, "").lower().replace(" ", "")
        if "expandable_segments:true" in conf:
            return True
    return False


def _strict_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, got bool")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}") from exc


def select_bucket(seq_len: int, buckets: Sequence[int] = DEFAULT_GRAPH_BUCKETS) -> int | None:
    """Return the smallest configured bucket ``B >= seq_len``, or ``None`` when ``seq_len`` exceeds all buckets."""
    seq_i = _strict_int(seq_len, "seq_len")
    if seq_i <= 0:
        raise ValueError(f"seq_len must be >= 1, got {seq_i}")
    ordered = tuple(sorted(_strict_int(b, "bucket") for b in buckets))
    if not ordered:
        return None
    idx = bisect_left(ordered, seq_i)
    return ordered[idx] if idx < len(ordered) else None


def build_bucket_mask_and_readout(
    seq_len: int,
    bucket_len: int,
    readout_positions: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Validate sequence/readout bounds and compute right-padded mask plus 4-slot readout indices."""
    seq_i = _strict_int(seq_len, "seq_len")
    bucket_i = _strict_int(bucket_len, "bucket_len")
    if seq_i <= 0:
        raise ValueError(f"seq_len must be >= 1, got {seq_i}")
    if bucket_i < seq_i:
        raise ValueError(f"bucket_len ({bucket_i}) must be >= seq_len ({seq_i})")

    if readout_positions is None or len(readout_positions) == 0:
        slots = [seq_i - 1, seq_i - 1, seq_i - 1, seq_i - 1]
        out_count = 1
    else:
        raw = [_strict_int(p, "readout_position") for p in readout_positions]
        for pos in raw:
            if pos < 0 or pos >= seq_i:
                raise ValueError(
                    f"Readout position {pos} out of valid sequence range [0, {seq_i - 1}]"
                )
        out_count = len(raw)
        if out_count == 1:
            slots = [raw[0]] * 4
        elif out_count == 2:
            slots = [raw[0], raw[1], raw[1], raw[1]]
        elif out_count == 4:
            slots = list(raw)
        else:
            raise ValueError(f"Unsupported readout_positions length {out_count}; expected 1, 2, or 4")

    return {
        "seq_len": seq_i,
        "bucket_len": bucket_i,
        "pad_len": bucket_i - seq_i,
        "valid_mask": [i < seq_i for i in range(bucket_i)],
        "readout_slots": slots,
        "out_count": out_count,
    }
