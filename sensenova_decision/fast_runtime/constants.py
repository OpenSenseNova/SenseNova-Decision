"""Pure-Python constants and bucket helpers for the optional fast runtime."""

from __future__ import annotations

from bisect import bisect_left
import operator
import os
from typing import Any, Mapping, Sequence
import weakref

from .. import InputValidationError, UnrecoverableDeviceError, is_unrecoverable_device_error

DEFAULT_GRAPH_BUCKETS: tuple[int, ...] = (192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096)
WARMUP_GRAPH_BUCKETS: tuple[int, ...] = (256, 512, 1024, 2048, 4096)
DEFAULT_BLOCK_BIDIR_PREFIX_BUCKETS: tuple[int, ...] = (
    128,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
)
DEFAULT_BLOCK_BIDIR_QUESTION_BUCKETS: tuple[int, ...] = (4, 8, 16, 32)
DEFAULT_BLOCK_BIDIR_SUFFIX_BUCKETS: tuple[int, ...] = (
    16,
    32,
    48,
    64,
    72,
    80,
    96,
    128,
    192,
    256,
    384,
    512,
)
# Conservative 3D graph pool caps to avoid private graph pool OOM on 32 GiB GPUs
# under heterogeneous multi-question workloads (where eager execution is also faster
# on long states due to zero 3D bucket padding).
DEFAULT_BLOCK_BIDIR_MAX_CACHED_GRAPHS: int = 2
DEFAULT_BLOCK_BIDIR_MAX_GRAPH_TOTAL_TOKENS: int = 4096
DEFAULT_BLOCK_BIDIR_MIN_FREE_VRAM_BYTES: int = 4 * 1024 * 1024 * 1024
DEFAULT_BLOCK_BIDIR_MAX_EAGER_SUFFIX_TOKENS: int = 16384
DEFAULT_BLOCK_BIDIR_MAX_EAGER_MASK_BYTES: int = 64 * 1024 * 1024
DEFAULT_BLOCK_BIDIR_MAX_EAGER_KV_BYTES: int = 1024 * 1024 * 1024
DEFAULT_BLOCK_BIDIR_MAX_EAGER_PAD_RATIO: float = 4.0
CUDA_GRAPH_MODES: tuple[str, ...] = ("off", "lazy", "auto")
BLOCK_BIDIRECTIONAL_MODES: tuple[str, ...] = ("off", "auto", "on")
QUANTIZATION_MODES: tuple[str, ...] = ("none", "auto", "nvfp4_fp8down", "nvfp4", "fp8")
DEFAULT_QUANTIZATION_MODE: str = "none"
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


def resolve_block_bidirectional_mode(
    mode: str | None = "auto",
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve ``block_bidirectional`` mode (``'off'``, ``'auto'``, ``'on'``), honoring ``SENSENOVA_BLOCK_BIDIRECTIONAL``."""
    environ = os.environ if env is None else env
    raw_override = environ.get("SENSENOVA_BLOCK_BIDIRECTIONAL")
    if raw_override is not None and raw_override.strip():
        selected: Any = raw_override.strip()
    elif mode is None:
        selected = "auto"
    elif isinstance(mode, bool) or not isinstance(mode, str):
        raise InputValidationError(
            f"Invalid block_bidirectional mode {mode!r}; expected one of: {', '.join(BLOCK_BIDIRECTIONAL_MODES)}"
        )
    else:
        selected = mode.strip()
    lowered = selected.lower()
    if lowered not in BLOCK_BIDIRECTIONAL_MODES:
        raise InputValidationError(
            f"Invalid block_bidirectional mode {selected!r}; expected one of: {', '.join(BLOCK_BIDIRECTIONAL_MODES)}"
        )
    return lowered


def resolve_block_bidirectional_cuda_graph_mode(
    mode: str | None = "off",
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve opt-in 3D CUDA Graph mode for multi-question block-bidirectional execution.

    Defaults to ``'off'`` (eager) for 32 GiB GPU memory safety and zero 3D bucket padding.
    Honors ``SENSENOVA_BLOCK_BIDIR_CUDA_GRAPH`` when explicitly set.
    """
    environ = os.environ if env is None else env
    raw_override = environ.get("SENSENOVA_BLOCK_BIDIR_CUDA_GRAPH")
    if raw_override is not None and raw_override.strip():
        selected: Any = raw_override.strip()
    elif mode is None:
        selected = "off"
    elif isinstance(mode, bool) or not isinstance(mode, str):
        raise InputValidationError(
            f"Invalid block_bidirectional cuda_graph mode {mode!r}; expected one of: {', '.join(CUDA_GRAPH_MODES)}"
        )
    else:
        selected = mode.strip()
    lowered = selected.lower()
    if lowered not in CUDA_GRAPH_MODES:
        raise InputValidationError(
            f"Invalid block_bidirectional cuda_graph mode {selected!r}; expected one of: {', '.join(CUDA_GRAPH_MODES)}"
        )
    return lowered


def resolve_quantization_mode(
    mode: str | None = DEFAULT_QUANTIZATION_MODE,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve optional quantization mode, honoring ``SENSENOVA_QUANTIZATION``."""
    environ = os.environ if env is None else env
    raw_override = environ.get("SENSENOVA_QUANTIZATION", "").strip()
    selected = (
        raw_override
        if raw_override
        else (DEFAULT_QUANTIZATION_MODE if mode is None else str(mode).strip())
    )
    lowered = selected.lower()
    if lowered not in QUANTIZATION_MODES:
        raise ValueError(
            f"Invalid quantization mode {selected!r}; expected one of: {', '.join(QUANTIZATION_MODES)}"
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


def parse_strict_bool(value: Any, field_name: str, *, default: bool = False) -> bool:
    """Validate an optional strict boolean value, rejecting strings and integers."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raise InputValidationError(f"{field_name} must be a boolean, got {value!r}")


def extract_attention_config_dict(cfg: Any) -> dict[str, Any]:
    """Extract explicitly declared attention config fields from a dict or config object."""
    if cfg is None:
        return {}
    keys = ("is_causal", "block_bidirectional_prefix", "attention_mode")
    if isinstance(cfg, Mapping):
        return {k: cfg[k] for k in keys if k in cfg}
    raw_dict = getattr(cfg, "__dict__", None)
    out: dict[str, Any] = {}
    for key in keys:
        if isinstance(raw_dict, Mapping) and key in raw_dict:
            out[key] = raw_dict[key]
        elif hasattr(cfg, key):
            val = getattr(cfg, key)
            if val is not None:
                out[key] = val
    return out


def resolve_attention_config_flags(
    root_cfg: Mapping[str, Any] | None,
    text_cfg: Mapping[str, Any] | None,
    *,
    prefix: str = "",
) -> dict[str, Any]:
    """Validate and merge root/text_config attention flags, rejecting explicit nulls and conflicts."""
    root_map = root_cfg if isinstance(root_cfg, Mapping) else {}
    text_map = text_cfg if isinstance(text_cfg, Mapping) else {}
    pfx = f"{prefix}." if prefix else ""

    def _read_bool(src: Mapping[str, Any], key: str, label: str) -> tuple[bool, bool]:
        if key not in src:
            return False, False
        val = src[key]
        if not isinstance(val, bool):
            raise InputValidationError(f"{label} must be a boolean, got {val!r}")
        return True, val

    def _read_mode(src: Mapping[str, Any], key: str, label: str) -> tuple[bool, str | None]:
        if key not in src:
            return False, None
        val = src[key]
        if not isinstance(val, str) or not val.strip():
            raise InputValidationError(f"{label} must be a nonempty string, got {val!r}")
        return True, val.strip()

    root_has_causal, root_causal = _read_bool(root_map, "is_causal", f"{pfx}is_causal")
    text_has_causal, text_causal = _read_bool(text_map, "is_causal", f"{pfx}text_config.is_causal")
    root_has_bb, root_bb = _read_bool(
        root_map, "block_bidirectional_prefix", f"{pfx}block_bidirectional_prefix"
    )
    text_has_bb, text_bb = _read_bool(
        text_map, "block_bidirectional_prefix", f"{pfx}text_config.block_bidirectional_prefix"
    )
    root_has_mode, root_mode = _read_mode(root_map, "attention_mode", f"{pfx}attention_mode")
    text_has_mode, text_mode = _read_mode(
        text_map, "attention_mode", f"{pfx}text_config.attention_mode"
    )

    if root_has_causal and text_has_causal and root_causal != text_causal:
        raise ValueError(
            "Conflicting attention configuration: root and text_config disagree on is_causal"
        )
    has_causal = root_has_causal or text_has_causal
    is_causal = text_causal if text_has_causal else (root_causal if root_has_causal else False)

    root_mode_bb = (root_mode.lower() == "block_bidirectional") if root_has_mode and root_mode else None
    text_mode_bb = (text_mode.lower() == "block_bidirectional") if text_has_mode and text_mode else None
    if root_has_bb and root_mode_bb is not None and root_bb != root_mode_bb:
        raise ValueError(
            "Conflicting attention configuration: root block_bidirectional_prefix "
            "disagrees with root attention_mode"
        )
    if text_has_bb and text_mode_bb is not None and text_bb != text_mode_bb:
        raise ValueError(
            "Conflicting attention configuration: text_config.block_bidirectional_prefix "
            "disagrees with text_config.attention_mode"
        )
    root_bb_state = root_bb if root_has_bb else root_mode_bb
    text_bb_state = text_bb if text_has_bb else text_mode_bb
    if root_bb_state is not None and text_bb_state is not None and root_bb_state != text_bb_state:
        raise ValueError(
            "Conflicting attention configuration: root and text_config disagree on "
            "block_bidirectional setting"
        )
    declares_bb = bool(text_bb_state if text_bb_state is not None else root_bb_state)
    if is_causal and declares_bb:
        raise ValueError(
            "Conflicting attention configuration: is_causal=True cannot be combined with "
            "block_bidirectional_prefix or attention_mode='block_bidirectional'"
        )

    return {
        "has_causal": has_causal,
        "root_has_causal": root_has_causal,
        "is_causal": is_causal,
        "declares_bb": declares_bb,
        "declares_block_bidirectional": declares_bb,
        "root_has_bb": root_has_bb,
        "root_bb": root_bb,
        "text_has_bb": text_has_bb,
        "text_bb": text_bb,
        "root_mode": root_mode,
        "text_mode": text_mode,
        "found_any": any(
            (root_has_causal, text_has_causal, root_has_bb, text_has_bb, root_has_mode, text_has_mode)
        ),
    }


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


def select_block_bidir_bucket(
    prefix_len: int,
    num_questions: int,
    suffix_len: int,
    *,
    prefix_buckets: Sequence[int] = DEFAULT_BLOCK_BIDIR_PREFIX_BUCKETS,
    question_buckets: Sequence[int] = DEFAULT_BLOCK_BIDIR_QUESTION_BUCKETS,
    suffix_buckets: Sequence[int] = DEFAULT_BLOCK_BIDIR_SUFFIX_BUCKETS,
) -> tuple[int, int, int] | None:
    """Select the smallest ``(P_bucket, M_bucket, S_bucket)`` covering a shared-state batch."""
    p_b = select_bucket(prefix_len, prefix_buckets)
    m_b = select_bucket(num_questions, question_buckets)
    s_b = select_bucket(suffix_len, suffix_buckets)
    if p_b is None or m_b is None or s_b is None:
        return None
    return (p_b, m_b, s_b)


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


_MODULE_TREE_CHILD_ATTRS: tuple[str, ...] = (
    "model",
    "language_model",
    "visual",
    "layers",
    "blocks",
    "mlp",
    "self_attn",
    "linear_attn",
    "input_layernorm",
    "post_attention_layernorm",
    "norm",
    "gate_proj",
    "up_proj",
    "down_proj",
    "gate_up_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_qkvz",
)


_BUILTIN_CONTAINER_TYPES = (list, tuple, set, frozenset, dict)


def _is_tensor_or_array(obj: Any) -> bool:
    if hasattr(obj, "data_ptr") and callable(getattr(obj, "data_ptr", None)):
        return True
    mod_name = getattr(type(obj), "__module__", "") or ""
    if mod_name == "numpy" or mod_name.startswith("numpy."):
        return hasattr(obj, "ndim")
    if (mod_name == "torch" or mod_name.startswith("torch.")) and not hasattr(obj, "modules"):
        return hasattr(obj, "ndim")
    return False


def _is_single_pass_iterator(obj: Any) -> bool:
    if isinstance(obj, (list, tuple, set, frozenset, dict, Mapping, Sequence)):
        return False
    if hasattr(obj, "modules"):
        return False
    if callable(getattr(obj, "__iter__", None)) and callable(getattr(obj, "__next__", None)):
        try:
            return iter(obj) is obj
        except Exception:
            return True
    return False


def materialize_layers(layers: Any) -> list[Any]:
    """Materialize a ``layers`` collection into a concrete list, rejecting single-pass iterators."""
    if layers is None:
        return []
    if _is_single_pass_iterator(layers):
        raise TypeError(
            "Single-pass iterators/generators are not supported for model layers; "
            "provide a reusable Sequence or Mapping (e.g. nn.ModuleList or list)."
        )
    if isinstance(layers, (str, bytes, bytearray, memoryview)):
        return []
    if hasattr(layers, "modules") and callable(getattr(layers, "values", None)):
        return list(layers.values())
    if isinstance(layers, Mapping):
        vals = list(layers.values())
        if any(_is_traversable_node(v) for v in vals):
            return [v for v in vals if v is not None]
        return [k for k in layers.keys() if _is_traversable_node(k)]
    if hasattr(layers, "__iter__") and not _is_tensor_or_array(layers):
        return list(layers)
    return []


def _is_traversable_node(obj: Any) -> bool:
    if obj is None or isinstance(obj, (bool, int, float, complex, str, bytes, bytearray, memoryview)):
        return False
    if _is_tensor_or_array(obj):
        return False
    return True


def iter_module_tree(root: Any) -> list[Any]:
    """Return all unique modules and wrapper containers reachable from ``root``.

    Traverses both PyTorch ``nn.Module.modules()`` hierarchies and structural
    model attributes (including plain-Python wrappers, ``dict``/``Mapping``
    containers, and ``layers``/``blocks`` collections) without consuming
    single-pass iterators so shared submodules cannot bypass ownership guards.
    """
    if not _is_traversable_node(root):
        return []
    visited: set[int] = set()
    result: list[Any] = []
    queue: list[Any] = []

    def _enqueue(node: Any) -> None:
        if not _is_traversable_node(node) or _is_single_pass_iterator(node):
            return
        nid = id(node)
        if nid not in visited:
            visited.add(nid)
            queue.append(node)

    _enqueue(root)

    idx = 0
    while idx < len(queue):
        curr = queue[idx]
        idx += 1
        if type(curr) not in _BUILTIN_CONTAINER_TYPES:
            result.append(curr)

        if isinstance(curr, Mapping):
            try:
                for k, v in curr.items():
                    _enqueue(k)
                    _enqueue(v)
            except Exception:
                pass
        elif isinstance(curr, (list, tuple, set, frozenset)):
            for item in curr:
                _enqueue(item)

        if type(curr) in _BUILTIN_CONTAINER_TYPES:
            continue

        modules_fn = getattr(curr, "modules", None)
        if callable(modules_fn):
            try:
                for sub in modules_fn():
                    _enqueue(sub)
            except Exception:
                pass

        for attr in _MODULE_TREE_CHILD_ATTRS:
            try:
                child = getattr(curr, attr, None)
            except Exception:
                continue
            if child is None or _is_single_pass_iterator(child):
                continue
            _enqueue(child)
            if (
                attr in ("layers", "blocks")
                and not isinstance(child, (str, bytes, bytearray, memoryview, Mapping, list, tuple, set, frozenset))
                and hasattr(child, "__iter__")
                and not _is_tensor_or_array(child)
            ):
                try:
                    for item in child:
                        _enqueue(item)
                except Exception:
                    pass

    return result


def iter_module_tree_owners(
    root: Any,
    attr_name: str,
    *,
    recurse: bool = True,
) -> list[Any]:
    """Collect deduplicated live owners tagged under ``attr_name`` across ``root``."""
    nodes = iter_module_tree(root) if recurse else ([root] if root is not None else [])
    owners: dict[int, Any] = {}
    for node in nodes:
        raw = getattr(node, attr_name, None)
        if raw is None:
            continue
        if isinstance(raw, (list, tuple, set)):
            for item in list(raw):
                target = item() if isinstance(item, weakref.ReferenceType) else item
                if target is not None:
                    owners[id(target)] = target
        elif isinstance(raw, weakref.WeakSet):
            for item in list(raw):
                if item is not None:
                    owners[id(item)] = item
        else:
            target = raw() if isinstance(raw, weakref.ReferenceType) else raw
            if target is not None:
                owners[id(target)] = target
    return list(owners.values())


def is_graph_runner_active_or_captured(runner: Any) -> bool:
    """Return True when a graph runner is enabled or still holds captured bucket slots."""
    if runner is None:
        return False
    if getattr(runner, "_slots", None):
        return True
    stats = getattr(runner, "stats", None)
    if stats is not None and (
        getattr(stats, "captured_buckets", None) or getattr(stats, "enabled", False)
    ):
        return True
    return False


def is_graph_runner_reserved(runner: Any) -> bool:
    """Return True when a graph runner is active, holds slots, or is unclosed with mode != 'off'."""
    if runner is None or getattr(runner, "_closed", False):
        return False
    if is_graph_runner_active_or_captured(runner):
        return True
    stats = getattr(runner, "stats", None)
    if stats is not None and getattr(stats, "mode", "off") != "off":
        return True
    return False


def is_block_bidir_runner_reserved(runner: Any) -> bool:
    """Return True when a block-bidirectional runner is unclosed and reserved (mode != 'off' or active/captured)."""
    if runner is None or getattr(runner, "_closed", False):
        return False
    if getattr(runner, "_graph_slots", None):
        return True
    stats = getattr(runner, "stats", None)
    if stats is not None and (
        getattr(stats, "cuda_graph_captured_buckets", None)
        or getattr(stats, "enabled", False)
        or getattr(stats, "cuda_graph_enabled", False)
    ):
        return True
    if getattr(runner, "_base_enabled", False) and (
        stats is None or getattr(stats, "reason", None) == "training_mode"
    ):
        return True
    owner_ref = getattr(runner, "_owner_predictor_ref", None)
    if owner_ref is not None:
        owner = owner_ref() if callable(owner_ref) else owner_ref
        if owner is None or getattr(owner, "_closed", False):
            return False
    if stats is not None and getattr(stats, "mode", "off") != "off":
        return True
    return False


def module_has_hooks_or_override(mod: Any) -> bool:
    """Return True when ``mod`` has external forward hooks or an unmanaged instance forward override."""
    if mod is None:
        return False
    if (
        getattr(mod, "_hf_hook", None) is not None
        or bool(getattr(mod, "_forward_hooks", None))
        or bool(getattr(mod, "_forward_pre_hooks", None))
    ):
        return True
    inst_dict = getattr(mod, "__dict__", None)
    if isinstance(inst_dict, Mapping) and "forward" in inst_dict:
        fwd = inst_dict["forward"]
        func = getattr(fwd, "__func__", fwd)
        if not getattr(func, "_sensenova_managed_forward", False):
            return True
    return False


def safe_cuda_empty_cache(device: Any) -> None:
    """Release cached CUDA allocator blocks on ``device`` without masking sticky device faults."""
    if device is None or getattr(device, "type", "") != "cuda":
        return
    try:
        import torch
    except ImportError:
        return
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
    except Exception as exc:
        if is_unrecoverable_device_error(exc):
            if isinstance(exc, UnrecoverableDeviceError):
                raise
            raise UnrecoverableDeviceError(str(exc)) from exc


def tag_module_tree_owner(root: Any, attr_name: str, owner: Any) -> None:
    """Attach a weak reference to ``owner`` across ``root`` and all reachable submodules."""
    try:
        ref: Any = weakref.ref(owner)
    except TypeError:
        return
    for mod in iter_module_tree(root):
        existing = getattr(mod, attr_name, None)
        if existing is None:
            raw_items: list[Any] = []
        elif isinstance(existing, (list, tuple, set)):
            raw_items = list(existing)
        elif isinstance(existing, weakref.WeakSet):
            raw_items = list(existing)
        else:
            raw_items = [existing]

        live_refs: list[Any] = []
        seen_ids: set[int] = set()
        already_present = False
        for item in raw_items:
            if isinstance(item, weakref.ReferenceType):
                target = item()
                if target is None:
                    continue
                entry: Any = item
            else:
                target = item
                if target is None:
                    continue
                try:
                    entry = weakref.ref(target)
                except TypeError:
                    entry = target
            tid = id(target)
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            if target is owner:
                already_present = True
            live_refs.append(entry)

        if not already_present:
            live_refs.append(ref)
        try:
            setattr(mod, attr_name, live_refs)
        except TypeError:
            modules_dict = getattr(mod, "_modules", None)
            if isinstance(modules_dict, dict) and attr_name in modules_dict:
                modules_dict.pop(attr_name, None)
                try:
                    setattr(mod, attr_name, live_refs)
                except (AttributeError, TypeError):
                    continue
        except AttributeError:
            continue


def clear_module_tree_owner(root: Any, attr_name: str, owner: Any) -> None:
    """Remove ``owner`` weak reference from ``root`` and reachable submodules, deleting ``attr_name`` when empty."""
    for mod in iter_module_tree(root):
        existing = getattr(mod, attr_name, None)
        if existing is None:
            continue
        if isinstance(existing, list):
            remaining: list[Any] = []
            for item in existing:
                target = item() if isinstance(item, weakref.ReferenceType) else item
                if target is not None and target is not owner:
                    remaining.append(item)
            if remaining:
                try:
                    setattr(mod, attr_name, remaining)
                except (AttributeError, TypeError):
                    pass
            else:
                try:
                    delattr(mod, attr_name)
                except AttributeError:
                    pass
        else:
            target = existing() if isinstance(existing, weakref.ReferenceType) else existing
            if target is None or target is owner:
                try:
                    delattr(mod, attr_name)
                except AttributeError:
                    pass
