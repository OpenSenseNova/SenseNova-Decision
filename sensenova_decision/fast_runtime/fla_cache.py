"""Device-scoped Flash Linear Attention Triton autotuner cache management (12 entries across 8 kernels)."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import importlib
import importlib.metadata
import importlib.util
import logging
import threading
import types
from typing import Any, Callable
import uuid

from .constants import HIGH_SMEM_MIN_BYTES

try:
    import torch
except ImportError:
    torch = None

try:
    import triton
except ImportError:
    triton = None

logger = logging.getLogger("sensenova_decision")


@dataclass(frozen=True)
class FLAKernelSpec:
    module_path: str
    kernel_attr: str
    expected_tuner_keys: tuple[str, ...]
    cache_key: tuple[Any, ...]
    kwargs: dict[str, Any]
    num_warps: int
    num_stages: int


FLA_8_KERNEL_SPECS: tuple[FLAKernelSpec, ...] = (
    FLAKernelSpec(
        "fla.ops.utils.solve_tril",
        "merge_16x16_to_64x64_inverse_kernel",
        ("H", "BT", "IS_VARLEN"),
        (32, 64, False, "torch.float32", "torch.bfloat16"),
        {"DOT_PRECISION": "ieee"},
        8,
        4,
    ),
    FLAKernelSpec(
        "fla.ops.common.chunk_o",
        "chunk_fwd_kernel_o",
        ("H", "K", "V", "BT", "TRANSPOSE_STATE"),
        (
            32,
            128,
            128,
            64,
            False,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
        ),
        {"BK": 32, "BV": 32},
        2,
        3,
    ),
    FLAKernelSpec(
        "fla.ops.common.chunk_delta_h",
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
        ("H", "K", "V", "BT", "USE_EXP2", "TRANSPOSE_STATE"),
        (
            32,
            128,
            128,
            64,
            False,
            False,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
        ),
        {"BV": 32},
        4,
        4,
    ),
    FLAKernelSpec(
        "fla.ops.utils.cumsum",
        "chunk_local_cumsum_scalar_kernel",
        ("B", "H", "BT", "IS_VARLEN", "REVERSE"),
        (1, 32, 64, False, False, "torch.float32", "torch.float32"),
        {},
        1,
        2,
    ),
    FLAKernelSpec(
        "fla.ops.common.chunk_scaled_dot_kkt",
        "chunk_scaled_dot_kkt_fwd_kernel",
        ("H", "K", "BT", "IS_VARLEN"),
        (
            32,
            128,
            64,
            False,
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
            "torch.float32",
        ),
        {"BK": 128},
        8,
        4,
    ),
    FLAKernelSpec(
        "fla.modules.l2norm",
        "l2norm_fwd_kernel",
        ("D", "NB"),
        (128, 1, "torch.bfloat16", "torch.bfloat16", "torch.float32"),
        {"BT": 8},
        2,
        2,
    ),
    FLAKernelSpec(
        "fla.modules.l2norm",
        "l2norm_fwd_kernel",
        ("D", "NB"),
        (128, 2, "torch.bfloat16", "torch.bfloat16", "torch.float32"),
        {"BT": 8},
        2,
        2,
    ),
    FLAKernelSpec(
        "fla.modules.l2norm",
        "l2norm_fwd_kernel",
        ("D", "NB"),
        (128, 3, "torch.bfloat16", "torch.bfloat16", "torch.float32"),
        {"BT": 8},
        1,
        2,
    ),
    FLAKernelSpec(
        "fla.modules.fused_norm_gate",
        "layer_norm_gated_fwd_kernel",
        ("D", "NB", "IS_RMS_NORM", "STORE_RESIDUAL_OUT", "HAS_RESIDUAL", "HAS_WEIGHT"),
        (
            128,
            1,
            True,
            False,
            False,
            True,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
        ),
        {"BT": 32},
        16,
        2,
    ),
    FLAKernelSpec(
        "fla.modules.fused_norm_gate",
        "layer_norm_gated_fwd_kernel",
        ("D", "NB", "IS_RMS_NORM", "STORE_RESIDUAL_OUT", "HAS_RESIDUAL", "HAS_WEIGHT"),
        (
            128,
            2,
            True,
            False,
            False,
            True,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
        ),
        {"BT": 32},
        4,
        2,
    ),
    FLAKernelSpec(
        "fla.modules.fused_norm_gate",
        "layer_norm_gated_fwd_kernel",
        ("D", "NB", "IS_RMS_NORM", "STORE_RESIDUAL_OUT", "HAS_RESIDUAL", "HAS_WEIGHT"),
        (
            128,
            3,
            True,
            False,
            False,
            True,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
        ),
        {"BT": 32},
        4,
        2,
    ),
    FLAKernelSpec(
        "fla.ops.gated_delta_rule.wy_fast",
        "recompute_w_u_fwd_kernel",
        ("H", "K", "V", "BT", "BK", "BV", "IS_VARLEN"),
        (
            32,
            128,
            128,
            64,
            64,
            64,
            False,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
        ),
        {},
        4,
        4,
    ),
)

_OWNED_FLA_KEYS: dict[tuple[int, tuple[Any, ...]], tuple[Any, Any]] = {}
_ACTIVE_FLA_LEASES: set[str] = set()
_ACTIVE_SEEDED_TIER: tuple[tuple[int, int] | None, bool] | None = None
_FLA_CONFLICT_LOCKED: bool = False
_FLA_LOCK = threading.Lock()

VERIFIED_FLA_VERSION_PREFIXES: tuple[str, ...] = ("0.4.",)
VERIFIED_TRITON_VERSION_PREFIXES: tuple[str, ...] = ("3.2.",)


def _version_matches_prefix(version: str | None, prefixes: tuple[str, ...]) -> bool:
    if not isinstance(version, str) or not version:
        return False
    cleaned = version.strip()
    return any(cleaned.startswith(pref) for pref in prefixes)


def _pkg_version(*dist_names: str, mod_name: str) -> str | None:
    for candidate in (*dist_names, mod_name):
        try:
            return importlib.metadata.version(candidate)
        except importlib.metadata.PackageNotFoundError:
            continue
    try:
        spec = importlib.util.find_spec(mod_name)
    except Exception:
        spec = None
    return "installed" if spec is not None else None


def probe_linear_attention_fast_path(
    *,
    device: Any = None,
    log: bool = False,
) -> dict[str, Any]:
    """Check whether compiled flash-linear-attention and causal-conv1d symbols are loaded."""
    if device is not None:
        dev_type, _ = _resolve_cuda_device_index(device, None)
        if dev_type != "cuda":
            return {
                "fast_path_ready": False,
                "reason": f"device_{dev_type}",
                "chunk_gated_delta_rule": False,
                "causal_conv1d": False,
                "fla_version": None,
                "causal_conv1d_version": None,
            }

    fla_ver = _pkg_version("fla-core", "flash-linear-attention", mod_name="fla")
    conv_ver = _pkg_version("causal-conv1d", mod_name="causal_conv1d")
    info: dict[str, Any] = {
        "fast_path_ready": False,
        "reason": "unprobed",
        "chunk_gated_delta_rule": False,
        "causal_conv1d": False,
        "fla_version": fla_ver,
        "causal_conv1d_version": conv_ver,
    }
    try:
        q35 = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
        has_gdr = getattr(q35, "chunk_gated_delta_rule", None) is not None
        has_conv = getattr(q35, "causal_conv1d_fn", None) is not None
        fast = bool(getattr(q35, "is_fast_path_available", False) and has_gdr and has_conv)
        info["chunk_gated_delta_rule"] = has_gdr
        info["causal_conv1d"] = has_conv
        info["fast_path_ready"] = fast
        if fast:
            info["reason"] = "ready"
        elif not has_gdr and not has_conv:
            info["reason"] = "missing_fla_and_causal_conv1d"
        elif not has_gdr:
            info["reason"] = "missing_fla"
        elif not has_conv:
            info["reason"] = "missing_causal_conv1d"
        else:
            info["reason"] = "fast_path_disabled"
    except Exception as exc:
        info["reason"] = "qwen35_import_failed"
        info["error_type"] = type(exc).__name__
        logger.debug("Linear-attention fast-path probe failed: %s: %s", type(exc).__name__, exc)

    if log:
        cuda_active = False
        if torch is not None:
            try:
                cuda_active = bool(torch.cuda.is_available())
            except Exception as exc:
                info["cuda_probe_error"] = type(exc).__name__
                logger.debug("CUDA availability probe failed during fast-path log check: %s", type(exc).__name__)
        if info["fast_path_ready"]:
            logger.info(
                "Linear-attention compiled kernels available (fla=%s, causal_conv1d=%s).",
                fla_ver or "loaded",
                conv_ver or "loaded",
            )
        elif cuda_active:
            logger.warning(
                "Linear-attention compiled kernels unavailable (reason=%s); "
                "using PyTorch fallback recurrence. Install 'flash-linear-attention>=0.4.2' "
                "and 'causal-conv1d>=1.5' on supported Linux CUDA hosts for faster long-context prefill.",
                info["reason"],
            )
    return info


def _safe_positive_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int) and val > 0:
        return val
    return None


def _parse_capability_pair(raw_cap: Any) -> tuple[int, int] | None:
    if not isinstance(raw_cap, (tuple, list)) or len(raw_cap) != 2:
        return None
    major, minor = raw_cap[0], raw_cap[1]
    if isinstance(major, bool) or isinstance(minor, bool):
        return None
    if not isinstance(major, int) or not isinstance(minor, int):
        return None
    if major <= 0 or minor < 0:
        return None
    return (major, minor)


def _query_triton_max_shared_mem(device_index: int) -> int | None:
    if triton is None:
        return None
    try:
        driver = getattr(getattr(triton, "runtime", None), "driver", None)
        if driver is None and isinstance(triton, types.ModuleType):
            driver = importlib.import_module("triton.runtime.driver")
        active = getattr(driver, "active", None)
        utils = getattr(active, "utils", None)
        get_props = getattr(utils, "get_device_properties", None)
        if not callable(get_props):
            return None
        info = get_props(int(device_index))
        if isinstance(info, dict):
            return _safe_positive_int(info.get("max_shared_mem"))
    except Exception:
        return None
    return None


def _extract_positive_smem(props: Any, device_index: int | None = None) -> int | None:
    saw_attr = False
    for attr in ("shared_memory_per_block_optin", "max_shared_memory_per_block"):
        if hasattr(props, attr):
            raw_smem = getattr(props, attr)
            if raw_smem is not None:
                return _safe_positive_int(raw_smem)
            saw_attr = True
    if not saw_attr and device_index is not None:
        return _query_triton_max_shared_mem(device_index)
    return None


def is_high_smem_capability(
    capability: tuple[int, int] | None,
    max_shared_mem_bytes: int | None = None,
) -> bool:
    """Return True when verified positive per-block shared memory reaches ``>=200 KiB``."""
    if _parse_capability_pair(capability) is None:
        return False
    smem = _safe_positive_int(max_shared_mem_bytes)
    if smem is None:
        return False
    return smem >= HIGH_SMEM_MIN_BYTES


def _unwrap_autotuner(obj: Any, autotuner_cls: Any = None) -> Any:
    curr = obj
    for _ in range(5):
        if curr is None:
            return None
        if autotuner_cls is not None and isinstance(curr, autotuner_cls):
            return curr
        if hasattr(curr, "cache") and hasattr(curr, "configs"):
            return curr
        curr = getattr(curr, "fn", None)
    return None


def _evict_owned_keys_locked() -> int:
    removed = 0
    for (_, key), (tuner, seeded_cfg) in list(_OWNED_FLA_KEYS.items()):
        cache = getattr(tuner, "cache", None)
        if isinstance(cache, dict) and cache.get(key) is seeded_cfg:
            del cache[key]
            removed += 1
    _OWNED_FLA_KEYS.clear()
    return removed


def _resolve_cuda_device_index(device: Any, device_index: int | None) -> tuple[str, int | None]:
    if device is not None:
        if isinstance(device, int):
            return "cuda", int(device)
        dev_type = getattr(device, "type", None)
        if dev_type is None:
            dev_str = str(device).strip().lower()
            if dev_str.startswith("cuda"):
                parts = dev_str.split(":", 1)
                idx = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else None
                return "cuda", idx
            return dev_str.split(":", 1)[0], None
        if dev_type != "cuda":
            return str(dev_type), None
        dev_idx = getattr(device, "index", None)
        return "cuda", (int(dev_idx) if dev_idx is not None else device_index)
    return "cuda", (int(device_index) if device_index is not None else None)


def _safe_cuda_is_available() -> bool:
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _classify_visible_cuda_devices() -> str:
    if not _safe_cuda_is_available():
        return "unknown"
    try:
        count_fn = getattr(torch.cuda, "device_count", None)
        if not callable(count_fn):
            return "unknown"
        count = _safe_positive_int(count_fn())
        if count is None:
            return "unknown"
        tiers: set[tuple[tuple[int, int], bool]] = set()
        for idx in range(count):
            cap = _parse_capability_pair(torch.cuda.get_device_capability(idx))
            if cap is None:
                return "unknown"
            props = torch.cuda.get_device_properties(idx)
            smem = _extract_positive_smem(props, idx)
            if smem is None:
                return "unknown"
            tiers.add((cap, smem >= HIGH_SMEM_MIN_BYTES))
        return "heterogeneous" if len(tiers) > 1 else "homogeneous"
    except Exception:
        return "unknown"


def _unconfigured_fla_result(
    reason: str,
    *,
    skipped: dict[str, str] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "configured": False,
        "reason": reason,
        **extra,
        "selected_specs": 0,
        "seeded_cache_keys": 0,
        "selected_entries": 0,
        "pinned_entries": 0,
        "pinned_kernels": [],
        "skipped": {} if skipped is None else skipped,
    }


def configure_fla_kernels(
    *,
    device: Any = None,
    device_index: int | None = None,
    device_capability: tuple[int, int] | None = None,
    max_shared_mem_bytes: int | None = None,
    module_loader: Callable[[str], Any] | None = None,
    autotuner_cls: Any = None,
    fla_version: str | None = None,
    triton_version: str | None = None,
    lease_id: str | None = None,
) -> dict[str, Any]:
    """Seed verified FLA Triton Autotuner.cache entries on eligible high-SMEM CUDA devices."""
    global _ACTIVE_SEEDED_TIER, _FLA_CONFLICT_LOCKED

    dev_type, resolved_idx = _resolve_cuda_device_index(device, device_index)
    if dev_type != "cuda":
        return _unconfigured_fla_result(f"device_{dev_type}")

    if module_loader is None:
        if not _safe_cuda_is_available():
            return _unconfigured_fla_result("cuda_unavailable")
        eff_fla_ver = (
            fla_version
            if fla_version is not None
            else _pkg_version("fla-core", "flash-linear-attention", mod_name="fla")
        )
        eff_triton_ver = (
            triton_version if triton_version is not None else _pkg_version("triton", mod_name="triton")
        )
        loader = importlib.import_module
        if autotuner_cls is None and triton is not None:
            try:
                from triton.runtime.autotuner import Autotuner as _TritonAutotuner

                autotuner_cls = _TritonAutotuner
            except Exception:
                autotuner_cls = None
    else:
        eff_fla_ver = "0.4.2" if fla_version is None else fla_version
        eff_triton_ver = "3.2.0" if triton_version is None else triton_version
        loader = module_loader

    if not (
        _version_matches_prefix(eff_fla_ver, VERIFIED_FLA_VERSION_PREFIXES)
        and _version_matches_prefix(eff_triton_ver, VERIFIED_TRITON_VERSION_PREFIXES)
    ):
        return _unconfigured_fla_result(
            "unverified_fla_or_triton_version",
            fla_version=eff_fla_ver,
            triton_version=eff_triton_ver,
        )

    cuda_ctx = nullcontext()
    if device_capability is None or max_shared_mem_bytes is None:
        visibility = _classify_visible_cuda_devices()
        if visibility == "heterogeneous":
            with _FLA_LOCK:
                _evict_owned_keys_locked()
                _ACTIVE_FLA_LEASES.clear()
                _ACTIVE_SEEDED_TIER = None
                _FLA_CONFLICT_LOCKED = True
            return _unconfigured_fla_result("heterogeneous_cuda_devices")
        if visibility != "homogeneous" or torch is None:
            return _unconfigured_fla_result("unknown_cuda_device_properties")
        try:
            idx = torch.cuda.current_device() if resolved_idx is None else int(resolved_idx)
            count = _safe_positive_int(torch.cuda.device_count())
            if count is None or idx < 0 or idx >= count:
                raise ValueError(f"CUDA device index {idx} out of range")
            cuda_ctx = torch.cuda.device(idx)
            with cuda_ctx:
                cap = (
                    _parse_capability_pair(device_capability)
                    if device_capability is not None
                    else _parse_capability_pair(torch.cuda.get_device_capability(idx))
                )
                smem_bytes = (
                    _safe_positive_int(max_shared_mem_bytes)
                    if max_shared_mem_bytes is not None
                    else _extract_positive_smem(torch.cuda.get_device_properties(idx), idx)
                )
        except Exception:
            cap = None
            smem_bytes = None
    else:
        cap = _parse_capability_pair(device_capability)
        smem_bytes = _safe_positive_int(max_shared_mem_bytes)

    if cap is None or smem_bytes is None:
        return _unconfigured_fla_result(
            "unknown_cuda_device_properties",
            capability=list(cap) if cap is not None else None,
            max_shared_mem_bytes=smem_bytes,
            high_smem_arch=False,
        )

    high_smem = is_high_smem_capability(cap, smem_bytes)
    current_tier = (tuple(cap) if cap is not None else None, high_smem)
    pinned_kernels: set[str] = set()
    selected_specs = 0
    seeded_cache_keys = 0
    skipped: dict[str, str] = {}

    with _FLA_LOCK:
        if _FLA_CONFLICT_LOCKED or (
            _ACTIVE_SEEDED_TIER is not None and _ACTIVE_SEEDED_TIER != current_tier
        ):
            _evict_owned_keys_locked()
            _ACTIVE_FLA_LEASES.clear()
            _ACTIVE_SEEDED_TIER = None
            _FLA_CONFLICT_LOCKED = True
            return _unconfigured_fla_result(
                "heterogeneous_capability_conflict",
                capability=list(cap) if cap is not None else None,
                max_shared_mem_bytes=smem_bytes,
                high_smem_arch=high_smem,
            )

        if not high_smem:
            for spec in FLA_8_KERNEL_SPECS:
                skipped.setdefault(spec.kernel_attr, "deferred_to_autotune_low_smem")
            return _unconfigured_fla_result(
                "deferred_to_autotune_low_smem",
                skipped=skipped,
                capability=list(cap) if cap is not None else None,
                max_shared_mem_bytes=smem_bytes,
                high_smem_arch=False,
            )

        newly_written: list[tuple[tuple[int, tuple[Any, ...]], Any, tuple[Any, ...], Any]] = []
        active_lease: str | None = None
        try:
            candidate_lease = str(lease_id) if lease_id else uuid.uuid4().hex
            with cuda_ctx:
                for spec in FLA_8_KERNEL_SPECS:
                    try:
                        mod = loader(spec.module_path)
                    except Exception as exc:
                        skipped[spec.kernel_attr] = f"missing_module:{type(exc).__name__}"
                        continue

                    raw_obj = getattr(mod, spec.kernel_attr, None)
                    if raw_obj is None:
                        skipped[spec.kernel_attr] = "missing_kernel"
                        continue

                    tuner = _unwrap_autotuner(raw_obj, autotuner_cls)
                    if tuner is None or not isinstance(getattr(tuner, "cache", None), dict):
                        skipped[spec.kernel_attr] = "not_autotuner"
                        continue

                    configs = getattr(tuner, "configs", None)
                    if not isinstance(configs, (list, tuple)) or not configs:
                        skipped[spec.kernel_attr] = "empty_configs"
                        continue

                    tuner_keys = getattr(tuner, "keys", None)
                    if not isinstance(tuner_keys, (list, tuple)) or not tuner_keys:
                        skipped[spec.kernel_attr] = "unverified_autotune_keys"
                        continue
                    actual_keys = tuple(str(k) for k in tuner_keys)
                    if actual_keys != spec.expected_tuner_keys:
                        skipped[spec.kernel_attr] = "autotune_key_signature_mismatch"
                        continue

                    matches = [
                        c
                        for c in configs
                        if getattr(c, "kwargs", None) == spec.kwargs
                        and (
                            _safe_positive_int(getattr(c, "num_warps", None)),
                            _safe_positive_int(getattr(c, "num_stages", None)),
                            _safe_positive_int(getattr(c, "num_ctas", None)),
                        )
                        == (spec.num_warps, spec.num_stages, 1)
                    ]
                    if not matches:
                        skipped.setdefault(spec.kernel_attr, "config_not_in_autotuner")
                        continue
                    chosen = matches[0]

                    candidate_keys = [tuple(spec.cache_key)]
                    if spec.kernel_attr == "merge_16x16_to_64x64_inverse_kernel":
                        candidate_keys.append(tuple(spec.cache_key[:3]))

                    owned_any_for_spec = False
                    for ckey in candidate_keys:
                        owner_id = (id(tuner), ckey)
                        if owner_id in _OWNED_FLA_KEYS:
                            _, prev_seeded_cfg = _OWNED_FLA_KEYS[owner_id]
                            if ckey not in tuner.cache or tuner.cache.get(ckey) is not prev_seeded_cfg:
                                del _OWNED_FLA_KEYS[owner_id]
                                if ckey in tuner.cache:
                                    continue
                            else:
                                owned_any_for_spec = True
                                seeded_cache_keys += 1
                                continue
                        elif ckey in tuner.cache:
                            continue

                        tuner.cache[ckey] = chosen
                        _OWNED_FLA_KEYS[owner_id] = (tuner, chosen)
                        newly_written.append((owner_id, tuner, ckey, chosen))
                        owned_any_for_spec = True
                        seeded_cache_keys += 1

                    if owned_any_for_spec:
                        pinned_kernels.add(spec.kernel_attr)
                        selected_specs += 1
                    else:
                        skipped.setdefault(spec.kernel_attr, "already_cached_externally")

            if selected_specs > 0:
                _ACTIVE_SEEDED_TIER = current_tier
                active_lease = candidate_lease
                _ACTIVE_FLA_LEASES.add(active_lease)
        except BaseException:
            if active_lease is not None:
                _ACTIVE_FLA_LEASES.discard(active_lease)
            for owner_id, tuner, ckey, chosen in reversed(newly_written):
                try:
                    if isinstance(getattr(tuner, "cache", None), dict) and tuner.cache.get(ckey) is chosen:
                        del tuner.cache[ckey]
                except Exception:
                    pass
                prev = _OWNED_FLA_KEYS.get(owner_id)
                if prev is not None and prev[0] is tuner and prev[1] is chosen:
                    del _OWNED_FLA_KEYS[owner_id]
            if not _ACTIVE_FLA_LEASES:
                _ACTIVE_SEEDED_TIER = None
            raise

        active_lease_count = len(_ACTIVE_FLA_LEASES)

    return {
        "configured": selected_specs > 0,
        "reason": "seeded" if selected_specs > 0 else "no_entries_seeded",
        "fla_version": eff_fla_ver,
        "triton_version": eff_triton_ver,
        "capability": list(cap) if cap is not None else None,
        "max_shared_mem_bytes": smem_bytes,
        "high_smem_arch": high_smem,
        "selected_specs": selected_specs,
        "seeded_cache_keys": seeded_cache_keys,
        "selected_entries": selected_specs,
        "pinned_entries": seeded_cache_keys,
        "pinned_kernels": sorted(pinned_kernels),
        "lease_id": active_lease,
        "active_leases": active_lease_count,
        "skipped": skipped,
    }


def release_fla_lease(lease_id: str | None) -> dict[str, Any]:
    """Release one ``Predictor`` instance's FLA cache lease; evict owned keys when the last lease closes."""
    global _ACTIVE_SEEDED_TIER
    if not lease_id:
        with _FLA_LOCK:
            return {"restored_keys": 0, "active_leases": len(_ACTIVE_FLA_LEASES)}
    with _FLA_LOCK:
        _ACTIVE_FLA_LEASES.discard(str(lease_id))
        if _ACTIVE_FLA_LEASES:
            return {"restored_keys": 0, "active_leases": len(_ACTIVE_FLA_LEASES)}
        removed_keys = _evict_owned_keys_locked()
        _ACTIVE_SEEDED_TIER = None
        return {"restored_keys": removed_keys, "active_leases": 0}


def unconfigure_fla_kernels() -> dict[str, Any]:
    """Remove all cache keys still owned by ``configure_fla_kernels()``, preserving external entries."""
    global _ACTIVE_SEEDED_TIER, _FLA_CONFLICT_LOCKED
    with _FLA_LOCK:
        removed_keys = _evict_owned_keys_locked()
        _ACTIVE_FLA_LEASES.clear()
        _ACTIVE_SEEDED_TIER = None
        _FLA_CONFLICT_LOCKED = False
    return {"restored_keys": removed_keys, "restored_kernels": removed_keys, "active_leases": 0}
