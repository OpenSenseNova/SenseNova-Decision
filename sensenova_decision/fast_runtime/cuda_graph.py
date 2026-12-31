"""Bucketed CUDA Graph capture and thread-safe static-buffer replay for SenseNova-Decision."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import gc
import logging
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from .. import InputValidationError, UnrecoverableDeviceError, is_unrecoverable_device_error
from .constants import (
    DEFAULT_GRAPH_BUCKETS,
    WARMUP_GRAPH_BUCKETS,
    build_bucket_mask_and_readout,
    clear_module_tree_owner,
    extract_attention_config_dict,
    has_expandable_segments,
    is_graph_runner_reserved,
    iter_module_tree_owners,
    resolve_attention_config_flags,
    resolve_cuda_graph_mode,
    module_has_hooks_or_override as _module_has_hooks_or_override,
    safe_cuda_empty_cache as _safe_cuda_empty_cache,
    select_bucket,
    tag_module_tree_owner,
)

try:
    import torch
except ImportError:
    torch = None

logger = logging.getLogger("sensenova_decision")

_SINGLE_GRAPH_ALLOWED_INPUT_KEYS: frozenset[str] = frozenset(
    {
        "input_ids",
        "attention_mask",
        "pixel_values",
        "image_grid_thw",
        "pixel_values_videos",
        "video_grid_thw",
        "mm_token_type_ids",
    }
)


def _detect_lm_is_causal(language_model: Any, qwen_model: Any) -> bool | None:
    root_cfg = getattr(qwen_model, "config", None) if qwen_model is not None else None
    lm_cfg = getattr(language_model, "config", None) if language_model is not None else None
    q_text_cfg = getattr(root_cfg, "text_config", None) if root_cfg is not None else None
    root_map = extract_attention_config_dict(root_cfg)
    text_map = extract_attention_config_dict(lm_cfg if lm_cfg is not None else q_text_cfg)
    if lm_cfg is not None and q_text_cfg is not None and lm_cfg is not q_text_cfg:
        qt_map = extract_attention_config_dict(q_text_cfg)
        if (
            "is_causal" in text_map
            and "is_causal" in qt_map
            and text_map["is_causal"] != qt_map["is_causal"]
        ):
            return None
        for k, v in qt_map.items():
            if k not in text_map:
                text_map[k] = v
    try:
        flags = resolve_attention_config_flags(root_map, text_map)
    except (ValueError, InputValidationError):
        return None
    return bool(flags["is_causal"])


@dataclass
class CUDAGraphStats:
    mode: str = "off"
    configured_mode: str = "off"
    enabled: bool = False
    disabled_reason: str | None = None
    graph_hits: int = 0
    eager_fallbacks: int = 0
    bucket_hits: dict[int, int] = field(default_factory=dict)
    fallback_reasons: dict[str, int] = field(default_factory=dict)
    captured_buckets: list[int] = field(default_factory=list)
    disabled_buckets: list[int] = field(default_factory=list)
    total_capture_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "configured_mode": self.configured_mode,
            "enabled": self.enabled,
            "disabled_reason": self.disabled_reason,
            "graph_hits": self.graph_hits,
            "eager_fallbacks": self.eager_fallbacks,
            "bucket_hits": {str(k): v for k, v in sorted(self.bucket_hits.items())},
            "fallback_reasons": dict(self.fallback_reasons),
            "captured_buckets": sorted(self.captured_buckets),
            "disabled_buckets": sorted(self.disabled_buckets),
            "total_capture_s": round(self.total_capture_s, 4),
        }


class _GraphBucketSlot:
    def __init__(
        self,
        *,
        language_model: Any,
        bucket_len: int,
        hidden_size: int,
        dtype: Any,
        device: Any,
        graph_pool: Any,
        use_cuda_graph: bool,
        is_causal: bool = False,
        graph_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.lm = language_model
        self.bucket_len = int(bucket_len)
        self.hidden_size = int(hidden_size)
        self.dtype = dtype
        self.device = device
        self.graph_pool = graph_pool
        self.use_cuda_graph = bool(use_cuda_graph)
        self.is_causal = bool(is_causal)
        self._graph_factory = graph_factory
        self.corrupted = False

        self.arange_b = torch.arange(self.bucket_len, device=device, dtype=torch.long)
        self.default_pos_4d = self.arange_b.view(1, 1, -1).expand(4, 1, -1).contiguous()
        self.static_pos_4d = self.default_pos_4d.clone()
        self._pos_dirty = False

        self.static_embeds = torch.zeros(
            (1, self.bucket_len, self.hidden_size), dtype=dtype, device=device
        )
        if self.is_causal:
            self.tril_b = torch.tril(
                torch.ones((self.bucket_len, self.bucket_len), dtype=torch.bool, device=device)
            )
            self.diag_b = torch.eye(self.bucket_len, dtype=torch.bool, device=device)
            self.static_full_mask = self.tril_b.view(
                1, 1, self.bucket_len, self.bucket_len
            ).clone()
        else:
            self.tril_b = None
            self.diag_b = None
            self.static_full_mask = torch.ones(
                (1, 1, 1, self.bucket_len), dtype=torch.bool, device=device
            )
        self.static_readout_idx = torch.zeros((4,), dtype=torch.long, device=device)
        self.static_readout_fp32 = torch.zeros(
            (4, self.hidden_size), dtype=torch.float32, device=device
        )

        self.graph: Any = None
        self.capture_s: float = 0.0

        if self.use_cuda_graph:
            self._capture()

    def close(self) -> None:
        self.graph = None
        self.graph_pool = None
        self.lm = None
        self.arange_b = None
        self.default_pos_4d = None
        self.static_pos_4d = None
        self.static_embeds = None
        self.tril_b = None
        self.diag_b = None
        self.static_full_mask = None
        self.static_readout_idx = None
        self.static_readout_fp32 = None

    def _forward_step(self) -> Any:
        out = self.lm(
            input_ids=None,
            inputs_embeds=self.static_embeds,
            position_ids=self.static_pos_4d,
            attention_mask={"full_attention": self.static_full_mask, "linear_attention": None},
            past_key_values=None,
            use_cache=False,
            return_dict=True,
        )
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return hidden[0].index_select(0, self.static_readout_idx).float()

    def _capture(self) -> None:
        grad_ctx = torch.no_grad() if torch is not None else nullcontext()
        with grad_ctx:
            t0 = time.perf_counter()
            self.static_embeds.zero_()
            self.static_pos_4d.copy_(self.default_pos_4d)
            if self.is_causal and self.tril_b is not None:
                self.static_full_mask.copy_(
                    self.tril_b.view(1, 1, self.bucket_len, self.bucket_len)
                )
            else:
                self.static_full_mask.fill_(True)
            self.static_readout_idx.zero_()

            if self._graph_factory is not None:
                g = self._graph_factory()
                g.capture(lambda: self.static_readout_fp32.copy_(self._forward_step()))
                self.graph = g
                self.capture_s = time.perf_counter() - t0
                return

            with torch.cuda.device(self.device):
                caller_stream = torch.cuda.current_stream(self.device)
                side_stream = torch.cuda.Stream(device=self.device)
                try:
                    side_stream.wait_stream(caller_stream)
                    with torch.cuda.stream(side_stream):
                        for _ in range(2):
                            _ = self._forward_step()
                    side_stream.synchronize()

                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph, pool=self.graph_pool, stream=side_stream):
                        self.static_readout_fp32.copy_(self._forward_step())
                    side_stream.synchronize()
                    caller_stream.wait_stream(side_stream)
                    self.capture_s = time.perf_counter() - t0
                except BaseException as orig_exc:
                    fatal_cleanup_exc: BaseException | None = None
                    try:
                        side_stream.synchronize()
                    except Exception as sync_exc:
                        if is_unrecoverable_device_error(sync_exc):
                            fatal_cleanup_exc = (
                                sync_exc
                                if isinstance(sync_exc, UnrecoverableDeviceError)
                                else UnrecoverableDeviceError(str(sync_exc))
                            )
                    self.graph = None
                    gc.collect()
                    try:
                        _safe_cuda_empty_cache(self.device)
                    except UnrecoverableDeviceError as cache_exc:
                        if fatal_cleanup_exc is None:
                            fatal_cleanup_exc = cache_exc
                    if fatal_cleanup_exc is not None and not is_unrecoverable_device_error(orig_exc):
                        raise fatal_cleanup_exc from orig_exc
                    raise

    def _validate_staging_inputs(
        self,
        *,
        inputs_embeds: Any,
        seq_len: int,
        pos_3d: Any,
    ) -> None:
        if self.corrupted:
            raise RuntimeError(f"Graph bucket {self.bucket_len} static buffers are marked corrupted")
        if inputs_embeds is None or not hasattr(inputs_embeds, "shape") or len(inputs_embeds.shape) != 3:
            raise ValueError("inputs_embeds must be a rank-3 tensor (1, seq_len, hidden_size)")
        if (
            int(inputs_embeds.shape[0]) != 1
            or int(inputs_embeds.shape[1]) < seq_len
            or int(inputs_embeds.shape[2]) != self.hidden_size
        ):
            raise ValueError(
                f"Incompatible inputs_embeds shape {tuple(inputs_embeds.shape)} "
                f"for seq_len={seq_len}, hidden_size={self.hidden_size}"
            )
        emb_dev = getattr(inputs_embeds, "device", self.device)
        emb_dt = getattr(inputs_embeds, "dtype", self.dtype)
        is_emb_cpx = getattr(inputs_embeds, "is_complex", None)
        is_emb_fp = getattr(inputs_embeds, "is_floating_point", None)
        if emb_dev != self.device or emb_dt != self.dtype or (callable(is_emb_cpx) and is_emb_cpx()) or (
            callable(is_emb_fp) and not is_emb_fp()
        ):
            raise ValueError(
                f"Incompatible inputs_embeds device/dtype ({emb_dev}, {emb_dt}) "
                f"for bucket slot ({self.device}, {self.dtype})"
            )
        if pos_3d is not None:
            if not hasattr(pos_3d, "shape") or len(pos_3d.shape) != 3:
                raise ValueError("pos_3d must be a rank-3 tensor (3|4, 1, seq_len)")
            planes, batch_dim, pos_len = (
                int(pos_3d.shape[0]),
                int(pos_3d.shape[1]),
                int(pos_3d.shape[2]),
            )
            if planes not in (3, 4) or batch_dim != 1 or pos_len < seq_len:
                raise ValueError(
                    f"Expected pos_3d shape (3|4, 1, >={seq_len}), got {tuple(pos_3d.shape)}"
                )
            pos_dev = getattr(pos_3d, "device", self.device)
            if pos_dev != self.device:
                raise ValueError(f"pos_3d device {pos_dev} does not match slot device {self.device}")
            pos_dt = getattr(pos_3d, "dtype", None)
            is_fp = getattr(pos_3d, "is_floating_point", None)
            is_cpx = getattr(pos_3d, "is_complex", None)
            valid_int_dtypes = tuple(
                dt
                for dt in (
                    getattr(torch, "int8", None),
                    getattr(torch, "int16", None),
                    getattr(torch, "int32", None),
                    getattr(torch, "int64", None),
                    getattr(torch, "uint8", None),
                )
                if dt is not None
            )
            if (
                pos_dt == getattr(torch, "bool", None)
                or (callable(is_fp) and is_fp())
                or (callable(is_cpx) and is_cpx())
                or "complex" in str(pos_dt).lower()
                or (valid_int_dtypes and pos_dt not in valid_int_dtypes)
            ):
                raise ValueError(f"pos_3d must be an integer tensor, got {pos_dt}")

    def prepare(
        self,
        *,
        inputs_embeds: Any,
        seq_len: int,
        readout_positions: Sequence[int] | None = None,
        pos_3d: Any = None,
    ) -> int:
        grad_ctx = torch.no_grad() if torch is not None else nullcontext()
        with grad_ctx:
            spec = build_bucket_mask_and_readout(seq_len, self.bucket_len, readout_positions)
            self._validate_staging_inputs(inputs_embeds=inputs_embeds, seq_len=seq_len, pos_3d=pos_3d)

            try:
                self.static_embeds[:, :seq_len, :].copy_(inputs_embeds[:, :seq_len, :])
                if seq_len < self.bucket_len:
                    self.static_embeds[:, seq_len:, :].zero_()

                if pos_3d is not None:
                    self._pos_dirty = True
                    self.static_pos_4d.zero_()
                    if int(pos_3d.shape[0]) == 3:
                        self.static_pos_4d[0, 0, :seq_len].copy_(self.arange_b[:seq_len])
                        self.static_pos_4d[1:, :, :seq_len].copy_(pos_3d[:, :, :seq_len])
                    else:
                        self.static_pos_4d[:, :, :seq_len].copy_(pos_3d[:, :, :seq_len])
                elif self._pos_dirty:
                    self.static_pos_4d.copy_(self.default_pos_4d)
                    self._pos_dirty = False

                valid = self.arange_b < int(seq_len)
                if self.is_causal and self.tril_b is not None and self.diag_b is not None:
                    valid_r = valid.view(-1, 1)
                    valid_c = valid.view(1, -1)
                    mask_2d = (self.tril_b & valid_r & valid_c) | ((~valid_r) & self.diag_b)
                    self.static_full_mask[0, 0].copy_(mask_2d)
                else:
                    self.static_full_mask[0, 0, 0].copy_(valid)
                self.static_readout_idx.copy_(
                    torch.tensor(spec["readout_slots"], dtype=torch.long, device=self.device)
                )
            except BaseException:
                self.corrupted = True
                raise
            return int(spec["out_count"])

    def replay(self, out_count: int) -> Any:
        grad_ctx = torch.no_grad() if torch is not None else nullcontext()
        with grad_ctx:
            if self.use_cuda_graph and self.graph is not None:
                self.graph.replay()
            else:
                self.static_readout_fp32.copy_(self._forward_step())
            return self.static_readout_fp32[:out_count].clone()


class BucketedCUDAGraphRunner:
    """Discrete-bucket CUDA Graph runner with locked static-buffer replay."""

    @staticmethod
    def _assert_model_available_for_runner(
        qwen_model: Any,
        *,
        owner_predictor: Any,
    ) -> None:
        for pred in iter_module_tree_owners(qwen_model, "_sensenova_predictor_ref"):
            if pred is owner_predictor or getattr(pred, "_closed", False):
                continue
            raise RuntimeError(
                "Model or shared submodule is already owned by an active Predictor. "
                "Close the active Predictor before attaching a standalone BucketedCUDAGraphRunner."
            )
        runners = list(iter_module_tree_owners(qwen_model, "_sensenova_graph_runner_ref"))
        direct = getattr(qwen_model, "_graph_runner", None)
        if direct is not None:
            runners.append(direct)
        for runner in runners:
            if is_graph_runner_reserved(runner):
                raise RuntimeError(
                    "Model or shared submodule already has an unclosed BucketedCUDAGraphRunner. "
                    "Close the existing graph runner before attaching another one."
                )

    def __init__(
        self,
        qwen_model: Any,
        *,
        mode: str = "lazy",
        configured_mode: str | None = None,
        buckets: Sequence[int] = DEFAULT_GRAPH_BUCKETS,
        max_bucket_failures: int = 2,
        env: Mapping[str, str] | None = None,
        allow_cpu_simulation: bool = False,
        graph_factory: Callable[[], Any] | None = None,
        _owner_predictor: Any = None,
    ) -> None:
        resolved_mode = resolve_cuda_graph_mode(mode, env=env)
        if qwen_model is not None:
            self._assert_model_available_for_runner(
                qwen_model,
                owner_predictor=_owner_predictor,
            )
        resolved_configured = (
            resolve_cuda_graph_mode(configured_mode, env={})
            if configured_mode is not None
            else resolved_mode
        )
        self.qwen_model = qwen_model
        self.language_model = getattr(qwen_model, "language_model", qwen_model)
        self.buckets: tuple[int, ...] = tuple(sorted(int(b) for b in buckets))
        self.max_bucket_failures = max(1, int(max_bucket_failures))
        self.allow_cpu_simulation = bool(allow_cpu_simulation)
        self._env = env
        self._graph_factory = graph_factory
        self._closed = False
        self._lock = threading.RLock()
        self._slots: dict[int, _GraphBucketSlot] = {}
        self._bucket_failures: dict[int, int] = {}
        self._disabled_buckets: set[int] = set()
        self._logged_events: set[tuple[int, str]] = set()
        self.graph_pool = None
        self.device = None
        self.dtype = None
        self.hidden_size = 0
        self.is_causal = False
        self.stats = CUDAGraphStats(mode=resolved_mode, configured_mode=resolved_configured)
        self._configure_eligibility_locked(warn_expandable=True)
        if self.qwen_model is not None:
            tag_module_tree_owner(self.qwen_model, "_sensenova_graph_runner_ref", self)

    def _resolve_embed_module(self) -> Any:
        embed_mod = getattr(self.language_model, "embed_tokens", None)
        if (
            embed_mod is None
            and self.qwen_model is not None
            and hasattr(self.qwen_model, "get_input_embeddings")
        ):
            embed_mod = self.qwen_model.get_input_embeddings()
        return embed_mod

    def _is_training_mode(self) -> bool:
        return bool(
            getattr(self.qwen_model, "training", False)
            or getattr(self.language_model, "training", False)
        )

    def _sync_eligibility_if_drifted_locked(self) -> None:
        is_training = self._is_training_mode()
        embed_mod = self._resolve_embed_module()
        device_or_dtype_changed = embed_mod is not None and (
            embed_mod.weight.device != self.device or embed_mod.weight.dtype != self.dtype
        )
        training_changed = (self.stats.enabled and is_training) or (
            not self.stats.enabled
            and self.stats.disabled_reason == "training_mode"
            and not is_training
        )
        if device_or_dtype_changed or training_changed:
            self._configure_eligibility_locked(warn_expandable=False)

    def _configure_eligibility_locked(self, *, warn_expandable: bool = False) -> None:
        for slot in list(self._slots.values()):
            slot.close()
        self._slots.clear()
        self.stats.captured_buckets.clear()
        self._bucket_failures.clear()
        self._disabled_buckets.clear()
        self.stats.disabled_buckets.clear()
        self._logged_events.clear()
        self.graph_pool = None

        if self.stats.mode == "off":
            self.stats.enabled = False
            self.stats.disabled_reason = "mode_off"
            return

        if torch is None:
            self.stats.enabled = False
            self.stats.disabled_reason = "torch_unavailable"
            return

        if self._is_training_mode():
            self.stats.enabled = False
            self.stats.disabled_reason = "training_mode"
            return

        if has_expandable_segments(env=self._env):
            if warn_expandable:
                logger.warning(
                    "PYTORCH_CUDA_ALLOC_CONF contains 'expandable_segments:True', which conflicts "
                    "with CUDA Graph private memory pools; using Eager execution."
                )
            self.stats.enabled = False
            self.stats.disabled_reason = "expandable_segments"
            return

        embed_mod = self._resolve_embed_module()
        if embed_mod is None:
            self.stats.enabled = False
            self.stats.disabled_reason = "missing_embeddings"
            return

        detected_causal = _detect_lm_is_causal(self.language_model, self.qwen_model)
        if detected_causal is None:
            self.stats.enabled = False
            self.stats.disabled_reason = "invalid_is_causal_config"
            return
        self.is_causal = detected_causal

        self.device = embed_mod.weight.device
        self.dtype = embed_mod.weight.dtype
        self.hidden_size = int(embed_mod.weight.shape[1])

        if self.device.type != "cuda" and not self.allow_cpu_simulation:
            self.stats.enabled = False
            self.stats.disabled_reason = f"device_{self.device.type}"
            return

        if self.device.type == "cuda":
            cuda_ok = False
            try:
                cuda_ok = bool(torch.cuda.is_available())
            except Exception:
                cuda_ok = False
            if not cuda_ok:
                self.stats.enabled = False
                self.stats.disabled_reason = "cuda_unavailable"
                return
            with torch.cuda.device(self.device):
                self.graph_pool = torch.cuda.graphs.graph_pool_handle()

        self.stats.enabled = True
        self.stats.disabled_reason = None

    def reset(self) -> None:
        """Invalidate all captured bucket slots and re-evaluate eligibility after weight/device changes."""
        with self._lock:
            if self._closed:
                return
            self._configure_eligibility_locked(warn_expandable=False)
            if self.qwen_model is not None:
                tag_module_tree_owner(self.qwen_model, "_sensenova_graph_runner_ref", self)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self.qwen_model is not None:
                clear_module_tree_owner(self.qwen_model, "_sensenova_graph_runner_ref", self)
            for slot in list(self._slots.values()):
                slot.close()
            self._slots.clear()
            self.stats.captured_buckets.clear()
            self.stats.enabled = False
            self.stats.disabled_reason = "closed"
            self.graph_pool = None
            self.language_model = None
            self.qwen_model = None

    def _record_fallback(self, reason: str) -> None:
        self.stats.eager_fallbacks += 1
        self.stats.fallback_reasons[reason] = self.stats.fallback_reasons.get(reason, 0) + 1

    def _evict_slot(self, bucket_len: int, *, count_failure: bool = True) -> None:
        slot = self._slots.pop(bucket_len, None)
        if slot is not None:
            slot.close()
        if bucket_len in self.stats.captured_buckets:
            self.stats.captured_buckets.remove(bucket_len)
        if count_failure:
            fails = self._bucket_failures.get(bucket_len, 0) + 1
            self._bucket_failures[bucket_len] = fails
            if fails >= self.max_bucket_failures and bucket_len not in self._disabled_buckets:
                self._disabled_buckets.add(bucket_len)
                self.stats.disabled_buckets.append(bucket_len)
        gc.collect()
        _safe_cuda_empty_cache(self.device)

    def _log_bucket_event_once(self, bucket_len: int, reason: str, exc: BaseException) -> None:
        key = (bucket_len, reason)
        logger.debug("CUDA Graph %s on bucket %d: %s: %s", reason, bucket_len, type(exc).__name__, exc)
        if key not in self._logged_events:
            self._logged_events.add(key)
            logger.warning(
                "CUDA Graph %s on bucket %d (%s); falling back to Eager execution.",
                reason,
                bucket_len,
                type(exc).__name__,
            )

    def _get_or_capture_slot(self, bucket_len: int) -> _GraphBucketSlot | None:
        if bucket_len in self._disabled_buckets:
            return None
        slot = self._slots.get(bucket_len)
        if slot is not None:
            if not slot.corrupted:
                return slot
            self._evict_slot(bucket_len, count_failure=True)
            if bucket_len in self._disabled_buckets:
                return None

        use_graph = (self.device.type == "cuda") or (self._graph_factory is not None)
        new_slot: _GraphBucketSlot | None = None
        try:
            new_slot = _GraphBucketSlot(
                language_model=self.language_model,
                bucket_len=bucket_len,
                hidden_size=self.hidden_size,
                dtype=self.dtype,
                device=self.device,
                graph_pool=self.graph_pool,
                use_cuda_graph=use_graph,
                is_causal=self.is_causal,
                graph_factory=self._graph_factory,
            )
        except Exception as exc:
            if new_slot is not None:
                new_slot.close()
            self._evict_slot(bucket_len, count_failure=True)
            if is_unrecoverable_device_error(exc):
                if isinstance(exc, UnrecoverableDeviceError):
                    raise
                raise UnrecoverableDeviceError(str(exc)) from exc
            self._log_bucket_event_once(bucket_len, "capture_failed", exc)
            return None

        self._slots[bucket_len] = new_slot
        if bucket_len not in self.stats.captured_buckets:
            self.stats.captured_buckets.append(bucket_len)
        self.stats.total_capture_s += new_slot.capture_s
        return new_slot

    def _has_bypassed_hooks_or_overrides(self) -> bool:
        lm = self.language_model
        qm = self.qwen_model
        for mod in (
            qm,
            lm,
            getattr(lm, "embed_tokens", None),
            getattr(lm, "norm", None),
            getattr(lm, "rotary_emb", None),
            getattr(qm, "visual", None),
            getattr(qm, "vision_tower", None),
        ):
            if _module_has_hooks_or_override(mod):
                return True
        layers = getattr(lm, "layers", None) if lm is not None else None
        if layers is not None:
            for layer in layers:
                if _module_has_hooks_or_override(layer):
                    return True
                for attr in (
                    "input_layernorm",
                    "post_attention_layernorm",
                    "self_attn",
                    "linear_attn",
                    "mlp",
                ):
                    if _module_has_hooks_or_override(getattr(layer, attr, None)):
                        return True
        return False

    def warmup(self, buckets: Sequence[int] = WARMUP_GRAPH_BUCKETS) -> dict[str, Any]:
        """Pre-capture configured buckets (used in ``auto`` mode before binding HTTP port)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("BucketedCUDAGraphRunner is closed.")
            self._sync_eligibility_if_drifted_locked()
            if not self.stats.enabled or torch is None:
                return self.stats.to_dict()
            if self._has_bypassed_hooks_or_overrides():
                return self.stats.to_dict()
            with torch.inference_mode():
                for b in buckets:
                    ib = int(b)
                    if ib in self.buckets and ib not in self._slots and ib not in self._disabled_buckets:
                        if self._get_or_capture_slot(ib) is None:
                            self._record_fallback(f"warmup_capture_failed:{ib}")
            return self.stats.to_dict()

    def _eager_readout(
        self,
        inputs: Mapping[str, Any],
        readout_positions: Sequence[int] | None,
    ) -> Any:
        self.qwen_model.rope_deltas = None
        hidden = self.qwen_model(**inputs, use_cache=False, return_dict=True).last_hidden_state[0]
        if not readout_positions:
            return hidden[-1:].float()
        idx = torch.tensor(list(readout_positions), dtype=torch.long, device=hidden.device)
        return hidden.index_select(0, idx).float()

    def _prepare_embeds_and_pos(self, inputs: Mapping[str, Any]) -> tuple[Any, Any, int]:
        input_ids = inputs["input_ids"]
        seq_len = int(input_ids.shape[1])
        self.qwen_model.rope_deltas = None
        embed_fn = (
            self.qwen_model.get_input_embeddings()
            if hasattr(self.qwen_model, "get_input_embeddings")
            else self.language_model.embed_tokens
        )
        inputs_embeds = embed_fn(input_ids)
        pixel_values = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")
        if pixel_values is not None and image_grid_thw is not None:
            pv = pixel_values.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            img_out = self.qwen_model.get_image_features(pv, image_grid_thw, return_dict=True)
            img_embeds = torch.cat(list(img_out.pooler_output), dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            img_mask, _ = self.qwen_model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=img_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(img_mask, img_embeds)
            mm_types = inputs.get("mm_token_type_ids")
            if mm_types is None:
                mm_types = input_ids.eq(self.qwen_model.config.image_token_id).int()
            pos_3d = self.qwen_model.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=torch.ones_like(input_ids),
                mm_token_type_ids=mm_types,
            )
        else:
            pos_3d = None
        return inputs_embeds, pos_3d, seq_len

    def forward_readout(
        self,
        inputs: Mapping[str, Any],
        readout_positions: Sequence[int] | None = None,
    ) -> Any:
        """Return ``(N, hidden_size)`` FP32 readout states (``N=1`` classification, ``N=4`` bbox)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("BucketedCUDAGraphRunner is closed.")

            input_ids = inputs["input_ids"]
            batch_size, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])

            if batch_size == 1 and seq_len > 0:
                _ = build_bucket_mask_and_readout(seq_len, max(seq_len, 1), readout_positions)

            self._sync_eligibility_if_drifted_locked()

            if not self.stats.enabled:
                return self._eager_readout(inputs, readout_positions)

            if self._has_bypassed_hooks_or_overrides():
                for slot in list(self._slots.values()):
                    slot.close()
                self._slots.clear()
                self.stats.captured_buckets.clear()
                self._record_fallback("hooked_or_overridden_module")
                return self._eager_readout(inputs, readout_positions)

            if any(k not in _SINGLE_GRAPH_ALLOWED_INPUT_KEYS for k in inputs):
                self._record_fallback("unsupported_input_keys")
                return self._eager_readout(inputs, readout_positions)

            if not torch.is_tensor(input_ids) or input_ids.dtype not in (
                torch.int64,
                torch.int32,
            ):
                self._record_fallback("invalid_input_ids_dtype")
                return self._eager_readout(inputs, readout_positions)

            attn_mask = inputs.get("attention_mask")
            if attn_mask is not None:
                valid_mask = (
                    torch.is_tensor(attn_mask)
                    and attn_mask.shape == input_ids.shape
                    and (
                        bool(attn_mask.all().item())
                        if attn_mask.dtype == torch.bool
                        else (
                            bool(attn_mask.eq(1).all().item())
                            if attn_mask.dtype
                            in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
                            else False
                        )
                    )
                )
                if not valid_mask:
                    self._record_fallback("non_unit_attention_mask")
                    return self._eager_readout(inputs, readout_positions)

            if (inputs.get("pixel_values") is not None) != (
                inputs.get("image_grid_thw") is not None
            ):
                self._record_fallback("unpaired_image_tensors")
                return self._eager_readout(inputs, readout_positions)

            mm_types = inputs.get("mm_token_type_ids")
            if mm_types is not None and (
                not torch.is_tensor(mm_types)
                or mm_types.shape != input_ids.shape
                or mm_types.dtype
                not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
            ):
                self._record_fallback("invalid_mm_token_type_ids")
                return self._eager_readout(inputs, readout_positions)

            if batch_size != 1:
                self._record_fallback("batch_size_gt_1")
                return self._eager_readout(inputs, readout_positions)

            if inputs.get("pixel_values_videos") is not None or inputs.get("video_grid_thw") is not None:
                self._record_fallback("video_input")
                return self._eager_readout(inputs, readout_positions)

            bucket = select_bucket(seq_len, self.buckets)
            if bucket is None:
                self._record_fallback("seq_len_gt_max_bucket")
                return self._eager_readout(inputs, readout_positions)

            if bucket in self._disabled_buckets:
                self._record_fallback("bucket_disabled")
                return self._eager_readout(inputs, readout_positions)

            grad_ctx = torch.no_grad() if torch is not None else nullcontext()
            prepare_failed = False
            inputs_embeds = None
            pos_3d = None
            try:
                with grad_ctx:
                    inputs_embeds, pos_3d, _ = self._prepare_embeds_and_pos(inputs)
            except Exception as exc:
                if is_unrecoverable_device_error(exc):
                    if isinstance(exc, UnrecoverableDeviceError):
                        raise
                    raise UnrecoverableDeviceError(str(exc)) from exc
                self._log_bucket_event_once(bucket, "prepare_embeds_failed", exc)
                prepare_failed = True
            if prepare_failed:
                self._record_fallback("prepare_error")
                return self._eager_readout(inputs, readout_positions)

            slot = self._get_or_capture_slot(bucket)
            if slot is None:
                del inputs_embeds, pos_3d
                reason = "bucket_disabled" if bucket in self._disabled_buckets else "capture_error"
                self._record_fallback(reason)
                return self._eager_readout(inputs, readout_positions)

            staging_failed = False
            out_count = 0
            try:
                out_count = slot.prepare(
                    inputs_embeds=inputs_embeds,
                    seq_len=seq_len,
                    readout_positions=readout_positions,
                    pos_3d=pos_3d,
                )
            except Exception as exc:
                if slot.corrupted:
                    self._evict_slot(bucket, count_failure=True)
                if is_unrecoverable_device_error(exc):
                    if isinstance(exc, UnrecoverableDeviceError):
                        raise
                    raise UnrecoverableDeviceError(str(exc)) from exc
                self._log_bucket_event_once(bucket, "slot_staging_failed", exc)
                staging_failed = True
            if staging_failed:
                del inputs_embeds, pos_3d
                self._record_fallback("prepare_error")
                return self._eager_readout(inputs, readout_positions)

            replay_failed = False
            readout_fp32 = None
            try:
                readout_fp32 = slot.replay(out_count)
            except Exception as exc:
                self._evict_slot(bucket, count_failure=True)
                if is_unrecoverable_device_error(exc):
                    if isinstance(exc, UnrecoverableDeviceError):
                        raise
                    raise UnrecoverableDeviceError(str(exc)) from exc
                self._log_bucket_event_once(bucket, "replay_failed", exc)
                replay_failed = True
            if replay_failed:
                del inputs_embeds, pos_3d
                self._record_fallback("replay_error")
                return self._eager_readout(inputs, readout_positions)

            self._bucket_failures.pop(bucket, None)
            self.stats.graph_hits += 1
            self.stats.bucket_hits[bucket] = self.stats.bucket_hits.get(bucket, 0) + 1
            return readout_fp32
