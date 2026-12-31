"""Shared-state block-bidirectional multi-question inference fast path.

SenseNova-Decision-4B uses a hybrid decoder architecture consisting of 24 causal
Gated DeltaNet (GDN) layers and 8 bidirectional Full-Attention layers.
When a single request asks ``N >= 2`` questions over a shared state prefix:

- The 24 causal GDN layers naturally reuse the shared prefix recurrent/conv state
  without drift.
- The 8 Full-Attention layers compute the shared ``State`` block once (bidirectional
  within ``State``) and let each ``Question`` block attend bidirectionally within
  itself plus unidirectionally to ``State`` (zero cross-question leakage).

Single-question requests (``N == 1``) strictly bypass block-bidirectional execution
and stay on the native 24-causal + 8-full-bidirectional path to avoid accuracy
degradation on single-question text and vision tasks.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field
import gc
import logging
import math
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import weakref

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .. import InputValidationError, UnrecoverableDeviceError, is_unrecoverable_device_error
from .constants import (
    BLOCK_BIDIRECTIONAL_MODES,
    DEFAULT_BLOCK_BIDIR_MAX_CACHED_GRAPHS,
    DEFAULT_BLOCK_BIDIR_MAX_EAGER_KV_BYTES,
    DEFAULT_BLOCK_BIDIR_MAX_EAGER_MASK_BYTES,
    DEFAULT_BLOCK_BIDIR_MAX_EAGER_PAD_RATIO,
    DEFAULT_BLOCK_BIDIR_MAX_EAGER_SUFFIX_TOKENS,
    DEFAULT_BLOCK_BIDIR_MAX_GRAPH_TOTAL_TOKENS,
    DEFAULT_BLOCK_BIDIR_MIN_FREE_VRAM_BYTES,
    DEFAULT_BLOCK_BIDIR_PREFIX_BUCKETS,
    DEFAULT_BLOCK_BIDIR_QUESTION_BUCKETS,
    DEFAULT_BLOCK_BIDIR_SUFFIX_BUCKETS,
    _strict_int,
    clear_module_tree_owner,
    extract_attention_config_dict,
    has_expandable_segments,
    is_block_bidir_runner_reserved,
    iter_module_tree,
    iter_module_tree_owners,
    module_has_hooks_or_override as _module_has_hooks_or_override,
    resolve_attention_config_flags,
    resolve_block_bidirectional_cuda_graph_mode,
    resolve_block_bidirectional_mode,
    safe_cuda_empty_cache as _safe_cuda_empty_cache,
    select_block_bidir_bucket,
    tag_module_tree_owner,
)
from .precision import fp32_lm_head_logits
from .quantization.fusion import clear_fusion_caches

logger = logging.getLogger("sensenova_decision.fast_runtime.block_bidirectional")

_MEDIA_TENSOR_KEYS: tuple[str, ...] = (
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
)

_ALLOWED_INPUT_KEYS: frozenset[str] = frozenset(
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

_TOKEN_ID_DTYPES: tuple[Any, ...] = (
    (torch.int64, torch.int32) if torch is not None else ()
)

_INTEGER_DTYPES: tuple[Any, ...] = (
    (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
    if torch is not None
    else ()
)


def _is_oom_error(exc: BaseException) -> bool:
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    return "out of memory" in str(exc).lower()


def _model_has_bypassed_hooks_or_overrides(backbone: Any, language_model: Any) -> bool:
    for mod in (
        backbone,
        language_model,
        getattr(language_model, "embed_tokens", None),
        getattr(language_model, "norm", None),
        getattr(language_model, "rotary_emb", None),
        getattr(backbone, "visual", None),
        getattr(backbone, "vision_tower", None),
    ):
        if _module_has_hooks_or_override(mod):
            return True
    layers = getattr(language_model, "layers", None)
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


class _BlockBidirectionalIneligibleError(RuntimeError):
    def __init__(self, reason: str, message: str | None = None) -> None:
        super().__init__(message or reason)
        self.reason = reason


@dataclass(frozen=True)
class PackedSharedStateBatch:
    """Packed shared-state multi-question token layout with block-diagonal attention mask."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    full_attn_mask: torch.Tensor
    block_ids: torch.Tensor
    readout_positions: list[int]
    state_len: int
    question_lens: list[int]


def build_block_bidirectional_mask(
    state_len: int,
    question_lens: Sequence[int],
    *,
    state_causal: bool = False,
    question_causal: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build additive block-diagonal mask, per-question RoPE positions, and block labels."""
    if torch is None:
        raise RuntimeError("PyTorch is required for build_block_bidirectional_mask")
    if dtype is None:
        dtype = torch.float32
    s_len = _strict_int(state_len, "state_len")
    if s_len < 0:
        raise ValueError(f"state_len must be >= 0, got {state_len}")
    q_lens = [_strict_int(x, "question_len") for x in question_lens]
    if any(x <= 0 for x in q_lens):
        raise ValueError(f"All question lengths must be > 0, got {q_lens}")

    total_len = s_len + sum(q_lens)
    block_ids = torch.zeros(total_len, dtype=torch.long, device=device)
    pos_ids = torch.zeros(total_len, dtype=torch.long, device=device)
    if s_len > 0:
        pos_ids[:s_len] = torch.arange(s_len, dtype=torch.long, device=device)

    cursor = s_len
    for q_idx, q_len in enumerate(q_lens, start=1):
        block_ids[cursor : cursor + q_len] = q_idx
        pos_ids[cursor : cursor + q_len] = torch.arange(
            s_len, s_len + q_len, dtype=torch.long, device=device
        )
        cursor += q_len

    row_blk = block_ids[:, None]
    col_blk = block_ids[None, :]
    idx = torch.arange(total_len, device=device)

    state_to_state = (row_blk == 0) & (col_blk == 0)
    if state_causal:
        state_to_state = state_to_state & (idx[None, :] <= idx[:, None])

    q_to_state = (row_blk > 0) & (col_blk == 0)

    q_to_same_q = (row_blk > 0) & (row_blk == col_blk)
    if question_causal:
        q_to_same_q = q_to_same_q & (idx[None, :] <= idx[:, None])

    allowed = state_to_state | q_to_state | q_to_same_q
    min_val = torch.finfo(dtype).min
    mask = torch.where(
        allowed,
        torch.zeros((total_len, total_len), dtype=dtype, device=device),
        torch.full((total_len, total_len), min_val, dtype=dtype, device=device),
    )
    return mask.unsqueeze(0).unsqueeze(0), pos_ids.unsqueeze(0), block_ids


def pack_shared_state_questions(
    state_ids: Sequence[int],
    question_id_lists: Sequence[Sequence[int]],
    *,
    state_causal: bool = False,
    question_causal: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str = "cpu",
) -> PackedSharedStateBatch:
    """Pack one shared state token sequence with multiple isolated question suffixes."""
    if torch is None:
        raise RuntimeError("PyTorch is required for pack_shared_state_questions")
    if dtype is None:
        dtype = torch.float32
    s_ids = [_strict_int(t, "state_token_id") for t in state_ids]
    q_lists = [[_strict_int(t, "question_token_id") for t in q] for q in question_id_lists]
    q_lens = [len(q) for q in q_lists]
    flat = list(s_ids)
    readout_positions: list[int] = []
    for q in q_lists:
        flat.extend(q)
        readout_positions.append(len(flat) - 1)

    mask, pos_ids, block_ids = build_block_bidirectional_mask(
        len(s_ids),
        q_lens,
        state_causal=state_causal,
        question_causal=question_causal,
        dtype=dtype,
        device=device,
    )
    return PackedSharedStateBatch(
        input_ids=torch.tensor([flat], dtype=torch.long, device=device),
        position_ids=pos_ids,
        full_attn_mask=mask,
        block_ids=block_ids,
        readout_positions=readout_positions,
        state_len=len(s_ids),
        question_lens=q_lens,
    )


def estimate_shared_state_token_savings(
    state_len: int,
    question_lens: Sequence[int],
) -> dict[str, float]:
    """Compute token reduction ratio from evaluating multiple questions over one shared state."""
    s_len = _strict_int(state_len, "state_len")
    if s_len < 0:
        raise ValueError(f"state_len must be >= 0, got {state_len}")
    q_lens = [_strict_int(x, "question_len") for x in question_lens]
    m = len(q_lens)
    q_sum = sum(q_lens)
    unpacked_tokens = m * s_len + q_sum
    packed_tokens = s_len + q_sum
    return {
        "num_questions": float(m),
        "unpacked_tokens": float(unpacked_tokens),
        "packed_tokens": float(packed_tokens),
        "token_reduction_ratio": float(unpacked_tokens / max(1, packed_tokens)),
        "tokens_saved_pct": float(100.0 * (1.0 - packed_tokens / max(1, unpacked_tokens))),
    }


def longest_common_token_prefix(token_sequences: Sequence[Sequence[int]]) -> int:
    """Return longest common token prefix length while reserving at least one suffix token."""
    if len(token_sequences) < 2:
        return 0
    min_len = min(len(seq) for seq in token_sequences)
    if min_len <= 1:
        return 0
    first = token_sequences[0]
    prefix = 0
    limit = min_len - 1
    while prefix < limit:
        tok = first[prefix]
        if all(seq[prefix] == tok for seq in token_sequences[1:]):
            prefix += 1
        else:
            break
    return prefix


class _LinearLayerStateSlot:
    def __init__(self) -> None:
        self.conv_states: Any = None
        self.recurrent_states: Any = None


class _SharedPrefixLinearCache:
    """Lightweight linear-attention cache capturing shared prefix states and forking across questions."""

    def __init__(self, num_layers: int, *, has_prev: bool = False) -> None:
        self.layers = [_LinearLayerStateSlot() for _ in range(num_layers)]
        self._has_prev = has_prev

    def has_previous_state(self, layer_idx: int) -> bool:
        slot = self.layers[layer_idx]
        return bool(
            self._has_prev
            and slot.conv_states is not None
            and slot.recurrent_states is not None
        )

    def has_captured(self, layer_idx: int) -> bool:
        slot = self.layers[layer_idx]
        return (
            torch.is_tensor(slot.conv_states)
            and torch.is_tensor(slot.recurrent_states)
        )

    def update_conv_state(self, new_conv_state: Any, layer_idx: int) -> None:
        self.layers[layer_idx].conv_states = new_conv_state

    def update_recurrent_state(self, new_recurrent_state: Any, layer_idx: int) -> None:
        self.layers[layer_idx].recurrent_states = new_recurrent_state

    def fork_for_batch(self, layer_idx: int, batch_size: int) -> "_SharedPrefixLinearCache":
        forked = _SharedPrefixLinearCache(len(self.layers), has_prev=True)
        src = self.layers[layer_idx]
        if src.conv_states is not None:
            conv_shape = (batch_size, *src.conv_states.shape[1:])
            forked.layers[layer_idx].conv_states = src.conv_states.expand(*conv_shape).contiguous()
        if src.recurrent_states is not None:
            rec_shape = (batch_size, *src.recurrent_states.shape[1:])
            forked.layers[layer_idx].recurrent_states = (
                src.recurrent_states.expand(*rec_shape).contiguous()
            )
        return forked


def _repeat_kv_heads(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    bsz, n_kv, slen, hdim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, n_kv, n_rep, slen, hdim)
        .reshape(bsz, n_kv * n_rep, slen, hdim)
    )


def _rotate_half(t: torch.Tensor) -> torch.Tensor:
    half = t.shape[-1] // 2
    return torch.cat((-t[..., half:], t[..., :half]), dim=-1)


def _apply_rope_single(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    rot_dim = c.shape[-1]
    t_rot, t_pass = t[..., :rot_dim], t[..., rot_dim:]
    return torch.cat([(t_rot * c) + (_rotate_half(t_rot) * s), t_pass], dim=-1)


def _apply_rope_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _apply_rope_single(q, cos, sin), _apply_rope_single(k, cos, sin)


def _resolve_backbones(root_model: Any) -> tuple[Any, Any]:
    backbone = getattr(root_model, "model", None)
    if backbone is None:
        return None, None
    language_model = getattr(backbone, "language_model", None)
    if language_model is None and hasattr(backbone, "layers"):
        language_model = backbone
    return backbone, language_model


def _inspect_config_block_bidirectional(cfg: Any) -> tuple[bool | None, str | None]:
    if cfg is None:
        return None, None
    raw_bb = getattr(cfg, "block_bidirectional_prefix", None)
    if raw_bb is not None and not isinstance(raw_bb, bool):
        return None, "invalid_block_bidirectional_prefix_type"
    attn_mode = getattr(cfg, "attention_mode", None)
    if attn_mode is not None and not isinstance(attn_mode, str):
        return None, "invalid_attention_mode_type"
    mode_state: bool | None = None
    if isinstance(attn_mode, str) and attn_mode.strip():
        mode_state = attn_mode.strip().lower() == "block_bidirectional"
    if raw_bb is not None and mode_state is not None and raw_bb != mode_state:
        return None, "conflicting_block_bidirectional_config"
    if raw_bb is not None:
        return raw_bb, None
    return mode_state, None


def _config_declares_block_bidirectional(cfg: Any) -> bool:
    state, err = _inspect_config_block_bidirectional(cfg)
    return state is True and err is None


def detect_block_bidirectional_capability(root_model: Any) -> dict[str, Any]:
    """Inspect a decision model for shared-state block-bidirectional architecture compatibility."""
    backbone, language_model = _resolve_backbones(root_model)
    base = {
        "compatible": False,
        "incompatibility_reason": None,
        "checkpoint_is_causal": False,
        "checkpoint_declares_block_bidirectional": False,
        "num_layers": 0,
        "full_attention_layers": 0,
        "linear_attention_layers": 0,
    }
    if backbone is None or language_model is None:
        base["incompatibility_reason"] = "missing_language_model"
        return base

    lm_head = getattr(root_model, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight"):
        base["incompatibility_reason"] = "missing_lm_head"
        return base

    embed_tokens = getattr(language_model, "embed_tokens", None)
    rotary_emb = getattr(language_model, "rotary_emb", None)
    final_norm = getattr(language_model, "norm", None)
    layers = getattr(language_model, "layers", None)
    text_config = getattr(language_model, "config", None)
    root_config = getattr(backbone, "config", None)

    if embed_tokens is None or not hasattr(embed_tokens, "weight"):
        base["incompatibility_reason"] = "missing_embed_tokens"
        return base
    if not callable(rotary_emb):
        base["incompatibility_reason"] = "missing_rotary_emb"
        return base
    if not callable(final_norm):
        base["incompatibility_reason"] = "missing_final_norm"
        return base
    if layers is None or len(layers) == 0:
        base["incompatibility_reason"] = "missing_decoder_layers"
        return base
    if text_config is None:
        base["incompatibility_reason"] = "missing_text_config"
        return base

    raw_num_layers = getattr(text_config, "num_hidden_layers", len(layers))
    if isinstance(raw_num_layers, bool) or not isinstance(raw_num_layers, int) or raw_num_layers <= 0:
        base["incompatibility_reason"] = "invalid_num_layers"
        return base
    num_layers = raw_num_layers

    layer_types = getattr(text_config, "layer_types", None)
    if (
        not isinstance(layer_types, (list, tuple))
        or len(layer_types) != num_layers
        or len(layers) != num_layers
    ):
        base["incompatibility_reason"] = "missing_or_mismatched_layer_types"
        return base

    full_count = 0
    linear_count = 0
    for idx in range(num_layers):
        ltype = layer_types[idx]
        layer = layers[idx]
        if (
            not callable(getattr(layer, "input_layernorm", None))
            or not callable(getattr(layer, "post_attention_layernorm", None))
            or not callable(getattr(layer, "mlp", None))
        ):
            base["incompatibility_reason"] = f"missing_layer_submodules:{idx}"
            return base
        if ltype == "linear_attention":
            if not callable(getattr(layer, "linear_attn", None)):
                base["incompatibility_reason"] = f"missing_linear_attn:{idx}"
                return base
            linear_count += 1
        elif ltype == "full_attention":
            sa = getattr(layer, "self_attn", None)
            if sa is None:
                base["incompatibility_reason"] = f"missing_self_attn:{idx}"
                return base
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "head_dim", "scaling"):
                if getattr(sa, attr, None) is None:
                    base["incompatibility_reason"] = f"missing_self_attn_attr:{idx}:{attr}"
                    return base
            head_dim = _positive_int_attr(sa, "head_dim")
            q_out = _positive_int_attr(sa.q_proj, "out_features")
            k_out = _positive_int_attr(sa.k_proj, "out_features")
            v_out = _positive_int_attr(sa.v_proj, "out_features")
            o_in = _positive_int_attr(sa.o_proj, "in_features")
            o_out = _positive_int_attr(sa.o_proj, "out_features")
            raw_groups = getattr(sa, "num_key_value_groups", 1)
            n_groups = (
                raw_groups
                if (not isinstance(raw_groups, bool) and isinstance(raw_groups, int) and raw_groups > 0)
                else None
            )
            raw_scaling = getattr(sa, "scaling", None)
            scaling_ok = (
                not isinstance(raw_scaling, bool)
                and isinstance(raw_scaling, (int, float))
                and math.isfinite(float(raw_scaling))
                and float(raw_scaling) > 0.0
            )
            if (
                None in (head_dim, q_out, k_out, v_out, o_in, o_out, n_groups)
                or not scaling_ok
                or q_out not in (o_in, 2 * o_in)
                or k_out != v_out
                or o_in % head_dim != 0
                or k_out % head_dim != 0
                or (o_in // head_dim) != (k_out // head_dim) * n_groups
            ):
                base["incompatibility_reason"] = f"unsupported_q_proj_shape:{idx}"
                return base
            full_count += 1
        else:
            base["incompatibility_reason"] = f"unsupported_layer_type:{ltype}"
            return base

    root_map = extract_attention_config_dict(root_config)
    text_map = extract_attention_config_dict(text_config)
    try:
        attn_flags = resolve_attention_config_flags(root_map, text_map)
    except (ValueError, InputValidationError) as exc:
        msg = str(exc)
        if "is_causal" in msg and "disagree" in msg:
            base["incompatibility_reason"] = "conflicting_is_causal_config"
        elif "is_causal" in msg and "cannot be combined" in msg:
            base["incompatibility_reason"] = "conflicting_causal_and_block_bidirectional_config"
            base["checkpoint_is_causal"] = True
            base["checkpoint_declares_block_bidirectional"] = True
        elif "is_causal" in msg:
            base["incompatibility_reason"] = "invalid_is_causal_type"
        elif "disagree" in msg:
            base["incompatibility_reason"] = "conflicting_block_bidirectional_config"
        elif "attention_mode" in msg:
            base["incompatibility_reason"] = "invalid_attention_mode_type"
        else:
            base["incompatibility_reason"] = "invalid_block_bidirectional_prefix_type"
        return base

    is_causal = bool(attn_flags["is_causal"])
    declares_bb = bool(attn_flags["declares_block_bidirectional"])

    return {
        "compatible": True,
        "incompatibility_reason": None,
        "checkpoint_is_causal": is_causal,
        "checkpoint_declares_block_bidirectional": declares_bb,
        "num_layers": num_layers,
        "full_attention_layers": full_count,
        "linear_attention_layers": linear_count,
    }


@dataclass
class BlockBidirectionalStats:
    """Runtime status and telemetry counters for shared-state multi-question execution."""

    mode: str = "auto"
    configured_mode: str = "auto"
    enabled: bool = False
    reason: str = "uninitialized"
    capability_source: str = "model_config"
    checkpoint_is_causal: bool = False
    checkpoint_declares_block_bidirectional: bool = False
    exact_for_unmasked_bidirectional: bool = False
    state_causal: bool = False
    question_causal: bool = False
    fast_path_calls: int = 0
    fast_path_questions: int = 0
    fallback_calls: int = 0
    fallback_reasons: dict[str, int] = field(default_factory=dict)
    cuda_graph_enabled: bool = False
    cuda_graph_mode: str = "off"
    cuda_graph_disabled_reason: str | None = "mode_off"
    cuda_graph_hits: int = 0
    cuda_graph_fallbacks: int = 0
    cuda_graph_captured_buckets: list[list[int]] = field(default_factory=list)
    cuda_graph_capture_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "configured_mode": self.configured_mode,
            "enabled": self.enabled,
            "reason": self.reason,
            "capability_source": self.capability_source,
            "checkpoint_is_causal": self.checkpoint_is_causal,
            "checkpoint_declares_block_bidirectional": self.checkpoint_declares_block_bidirectional,
            "exact_for_unmasked_bidirectional": self.exact_for_unmasked_bidirectional,
            "state_causal": self.state_causal,
            "question_causal": self.question_causal,
            "fast_path_calls": self.fast_path_calls,
            "fast_path_questions": self.fast_path_questions,
            "fallback_calls": self.fallback_calls,
            "fallback_reasons": dict(self.fallback_reasons),
            "cuda_graph_enabled": self.cuda_graph_enabled,
            "cuda_graph_mode": self.cuda_graph_mode,
            "cuda_graph_disabled_reason": self.cuda_graph_disabled_reason,
            "cuda_graph_hits": self.cuda_graph_hits,
            "cuda_graph_fallbacks": self.cuda_graph_fallbacks,
            "cuda_graph_captured_buckets": [list(b) for b in self.cuda_graph_captured_buckets],
            "cuda_graph_capture_s": round(self.cuda_graph_capture_s, 4),
        }


def _tensors_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if a is None or b is None:
        return False
    if not torch.is_tensor(a) or not torch.is_tensor(b):
        return bool(a == b)
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    return bool(torch.equal(a, b))


def _media_signature_compatible(inputs_a: Mapping[str, Any], inputs_b: Mapping[str, Any]) -> bool:
    for key in _MEDIA_TENSOR_KEYS:
        has_a = inputs_a.get(key) is not None
        has_b = inputs_b.get(key) is not None
        if has_a != has_b:
            return False
        if has_a and not _tensors_equal(inputs_a[key], inputs_b[key]):
            return False
    return True


def _positive_int_attr(obj: Any, name: str) -> int | None:
    val = getattr(obj, name, None)
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        return None
    return val


def _can_fuse_gated_delta_net(la: Any) -> bool:
    if (
        getattr(la, "_hf_hook", None) is not None
        or "forward" in getattr(la, "__dict__", ())
        or bool(getattr(la, "_forward_hooks", None))
        or bool(getattr(la, "_forward_pre_hooks", None))
    ):
        return False
    for attr in (
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "conv1d",
        "norm",
        "out_proj",
        "chunk_gated_delta_rule",
    ):
        mod = getattr(la, attr, None)
        if not callable(mod) or getattr(mod, "_hf_hook", None) is not None:
            return False
    head_k_dim = _positive_int_attr(la, "head_k_dim")
    head_v_dim = _positive_int_attr(la, "head_v_dim")
    num_k_heads = _positive_int_attr(la, "num_k_heads")
    num_v_heads = _positive_int_attr(la, "num_v_heads")
    key_dim = _positive_int_attr(la, "key_dim")
    value_dim = _positive_int_attr(la, "value_dim")
    conv_kernel_size = _positive_int_attr(la, "conv_kernel_size")
    if None in (
        head_k_dim,
        head_v_dim,
        num_k_heads,
        num_v_heads,
        key_dim,
        value_dim,
        conv_kernel_size,
    ):
        return False
    if (
        num_v_heads < num_k_heads
        or num_v_heads % num_k_heads != 0
        or key_dim != head_k_dim * num_k_heads
        or value_dim != head_v_dim * num_v_heads
    ):
        return False
    if not torch.is_tensor(getattr(la, "A_log", None)) or not torch.is_tensor(
        getattr(la, "dt_bias", None)
    ):
        return False
    if getattr(la, "activation", None) not in ("silu", "swish"):
        return False
    conv_dim = 2 * key_dim + value_dim
    conv_w = getattr(la.conv1d, "weight", None)
    if not torch.is_tensor(conv_w) or tuple(conv_w.shape) != (conv_dim, 1, conv_kernel_size):
        return False
    if getattr(la.conv1d, "groups", None) != conv_dim:
        return False
    if getattr(la.conv1d, "padding", None) != (conv_kernel_size - 1,):
        return False
    if getattr(la.conv1d, "stride", (1,)) != (1,) or getattr(la.conv1d, "dilation", (1,)) != (1,):
        return False
    return True


def _run_fused_gated_delta_net(
    la: Any,
    norm_all: torch.Tensor,
    norm_pre: torch.Tensor,
    norm_suf: torch.Tensor,
    suf_linear_mask: torch.Tensor | None,
    *,
    has_pre_mask: bool,
    is_last_layer: bool,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    m_bsz, s_len, d_model = norm_suf.shape
    p_len = norm_pre.shape[1]
    apply_suf_mask = suf_linear_mask is not None and m_bsz > 1 and s_len > 1
    if apply_suf_mask:
        norm_suf_in = (norm_suf * suf_linear_mask.unsqueeze(-1)).to(norm_suf.dtype)
    else:
        norm_suf_in = norm_suf
    if has_pre_mask or apply_suf_mask:
        h_in = torch.cat(
            [norm_pre.reshape(p_len, d_model), norm_suf_in.reshape(m_bsz * s_len, d_model)],
            dim=0,
        )
    else:
        h_in = norm_all

    key_dim = int(la.key_dim)
    value_dim = int(la.value_dim)
    conv_dim = 2 * key_dim + value_dim
    head_k_dim = int(la.head_k_dim)
    head_v_dim = int(la.head_v_dim)
    num_k_heads = int(la.num_k_heads)
    num_v_heads = int(la.num_v_heads)
    head_rep = num_v_heads // num_k_heads
    tail_len = int(la.conv_kernel_size) - 1

    mixed_qkv_all = la.in_proj_qkv(h_in)
    if is_last_layer and hasattr(la, "in_proj_qkvz"):
        # Reuse the sibling fused in_proj_qkvz slice cache for zero extra GEMM and clean cache eviction.
        z_all = la.in_proj_z(h_in)[p_len:]
    else:
        z_all = la.in_proj_z(h_in[p_len:] if is_last_layer else h_in)
    b_all = la.in_proj_b(h_in)
    a_all = la.in_proj_a(h_in)
    beta_all = b_all.sigmoid()
    g_all = -la.A_log.float().exp() * F.softplus(a_all.float() + la.dt_bias)

    qkv_pre = mixed_qkv_all[:p_len].view(1, p_len, conv_dim).transpose(1, 2)
    qkv_suf = mixed_qkv_all[p_len:].view(m_bsz, s_len, conv_dim).transpose(1, 2)
    if tail_len > 0:
        if p_len >= tail_len:
            conv_tail = qkv_pre[:, :, -tail_len:]
        else:
            conv_tail = F.pad(qkv_pre, (tail_len - p_len, 0))
        qkv_suf_in = torch.cat([conv_tail.expand(m_bsz, -1, -1), qkv_suf], dim=-1)
    else:
        qkv_suf_in = qkv_suf

    conv_fn = getattr(la, "causal_conv1d_fn", None)
    if conv_fn is not None and qkv_pre.is_cuda:
        conv_w = la.conv1d.weight.squeeze(1)
        conv_b = la.conv1d.bias
        qkv_pre_conv = conv_fn(x=qkv_pre, weight=conv_w, bias=conv_b, activation=la.activation)
        qkv_suf_conv = conv_fn(x=qkv_suf_in, weight=conv_w, bias=conv_b, activation=la.activation)
    else:
        qkv_pre_conv = F.silu(la.conv1d(qkv_pre)[:, :, :p_len])
        qkv_suf_conv = F.silu(la.conv1d(qkv_suf_in)[:, :, : qkv_suf_in.shape[-1]])
    if tail_len > 0:
        qkv_suf_conv = qkv_suf_conv[:, :, -s_len:]

    q_pre, k_pre, v_pre = torch.split(
        qkv_pre_conv.transpose(1, 2), [key_dim, key_dim, value_dim], dim=-1
    )
    q_pre = q_pre.reshape(1, p_len, num_k_heads, head_k_dim)
    k_pre = k_pre.reshape(1, p_len, num_k_heads, head_k_dim)
    v_pre = v_pre.reshape(1, p_len, num_v_heads, head_v_dim)
    if head_rep > 1:
        q_pre = q_pre.repeat_interleave(head_rep, dim=2)
        k_pre = k_pre.repeat_interleave(head_rep, dim=2)

    delta_rule_fn = la.chunk_gated_delta_rule
    if not q_pre.is_cuda and getattr(delta_rule_fn, "__module__", "").startswith("fla."):
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

        delta_rule_fn = torch_chunk_gated_delta_rule

    out_pre, rec_state = delta_rule_fn(
        q_pre,
        k_pre,
        v_pre,
        g=g_all[:p_len].view(1, p_len, num_v_heads),
        beta=beta_all[:p_len].view(1, p_len, num_v_heads),
        initial_state=None,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    rec_state_suf = rec_state.expand(m_bsz, *rec_state.shape[1:]).contiguous()

    q_suf, k_suf, v_suf = torch.split(
        qkv_suf_conv.transpose(1, 2), [key_dim, key_dim, value_dim], dim=-1
    )
    q_suf = q_suf.reshape(m_bsz, s_len, num_k_heads, head_k_dim)
    k_suf = k_suf.reshape(m_bsz, s_len, num_k_heads, head_k_dim)
    v_suf = v_suf.reshape(m_bsz, s_len, num_v_heads, head_v_dim)
    if head_rep > 1:
        q_suf = q_suf.repeat_interleave(head_rep, dim=2)
        k_suf = k_suf.repeat_interleave(head_rep, dim=2)

    out_suf, _ = delta_rule_fn(
        q_suf,
        k_suf,
        v_suf,
        g=g_all[p_len:].view(m_bsz, s_len, num_v_heads),
        beta=beta_all[p_len:].view(m_bsz, s_len, num_v_heads),
        initial_state=rec_state_suf,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
    )

    if is_last_layer:
        y_suf = la.norm(
            out_suf.reshape(-1, head_v_dim),
            z_all.reshape(-1, head_v_dim),
        ).reshape(m_bsz, s_len, value_dim)
        return None, la.out_proj(y_suf)

    y_all = torch.cat(
        [
            out_pre.reshape(p_len * num_v_heads, head_v_dim),
            out_suf.reshape(m_bsz * s_len * num_v_heads, head_v_dim),
        ],
        dim=0,
    )
    y_normed = la.norm(y_all, z_all.reshape(-1, head_v_dim)).reshape(
        p_len + m_bsz * s_len, value_dim
    )
    attn_all = la.out_proj(y_normed)
    return attn_all[:p_len].view(1, p_len, d_model), attn_all[p_len:].view(m_bsz, s_len, d_model)


def _can_fuse_full_attention(sa: Any) -> bool:
    if (
        getattr(sa, "_hf_hook", None) is not None
        or "forward" in getattr(sa, "__dict__", ())
        or bool(getattr(sa, "_forward_hooks", None))
        or bool(getattr(sa, "_forward_pre_hooks", None))
    ):
        return False
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        mod = getattr(sa, attr, None)
        if not callable(mod) or getattr(mod, "_hf_hook", None) is not None:
            return False
    for norm_attr in ("q_norm", "k_norm"):
        norm_mod = getattr(sa, norm_attr, None)
        if norm_mod is not None and (
            not callable(norm_mod) or getattr(norm_mod, "_hf_hook", None) is not None
        ):
            return False
    if _positive_int_attr(sa, "head_dim") is None or getattr(sa, "scaling", None) is None:
        return False
    q_out = _positive_int_attr(sa.q_proj, "out_features")
    o_in = _positive_int_attr(sa.o_proj, "in_features")
    return q_out is not None and o_in is not None and q_out in (o_in, 2 * o_in)


def _run_fused_full_attention(
    sa: Any,
    norm_all: torch.Tensor,
    norm_pre: torch.Tensor,
    norm_suf: torch.Tensor,
    rot_pre: tuple[torch.Tensor, torch.Tensor],
    rot_suf: tuple[torch.Tensor, torch.Tensor],
    suf_joint_mask: torch.Tensor | None,
    *,
    has_pre_mask: bool,
    state_causal: bool,
    is_last_layer: bool,
    pre_attn_mask: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    m_bsz, s_len, d_model = norm_suf.shape
    p_len = norm_pre.shape[1]
    total_tokens = p_len + m_bsz * s_len
    hdim = int(sa.head_dim)
    n_groups = int(getattr(sa, "num_key_value_groups", 1))
    gated = sa.q_proj.out_features == 2 * sa.o_proj.in_features
    q_norm = getattr(sa, "q_norm", None)
    k_norm = getattr(sa, "k_norm", None)

    h_attn = (
        torch.cat(
            [norm_pre.reshape(p_len, d_model), norm_suf.reshape(m_bsz * s_len, d_model)],
            dim=0,
        )
        if has_pre_mask
        else norm_all
    )

    k_all = sa.k_proj(h_attn).view(total_tokens, -1, hdim)
    if k_norm is not None:
        k_all = k_norm(k_all)
    v_all = sa.v_proj(h_attn).view(total_tokens, -1, hdim)
    kp = k_all[:p_len].unsqueeze(0).transpose(1, 2)
    ks = k_all[p_len:].reshape(m_bsz, s_len, -1, hdim).transpose(1, 2)
    vp = v_all[:p_len].unsqueeze(0).transpose(1, 2)
    vs = v_all[p_len:].reshape(m_bsz, s_len, -1, hdim).transpose(1, 2)

    if is_last_layer:
        kp = _apply_rope_single(kp, rot_pre[0], rot_pre[1])
        if hasattr(sa, "qkv_proj"):
            # Reuse the sibling fused qkv_proj slice cache populated by k_proj/v_proj on h_attn
            # so quantized last-layer attention avoids a redundant GEMM and evicts cache cleanly.
            q_suf_flat = sa.q_proj(h_attn)[p_len:]
            if gated:
                qs_raw, gs = torch.chunk(
                    q_suf_flat.view(m_bsz, s_len, -1, hdim * 2), 2, dim=-1
                )
                gs = gs.reshape(m_bsz, s_len, -1)
            else:
                qs_raw = q_suf_flat.view(m_bsz, s_len, -1, hdim)
                gs = None
        elif gated:
            qs_raw, gs = torch.chunk(
                sa.q_proj(norm_suf).view(m_bsz, s_len, -1, hdim * 2), 2, dim=-1
            )
            gs = gs.reshape(m_bsz, s_len, -1)
        else:
            qs_raw = sa.q_proj(norm_suf).view(m_bsz, s_len, -1, hdim)
            gs = None
        qs = (q_norm(qs_raw) if q_norm is not None else qs_raw).transpose(1, 2)
        qs, ks = _apply_rope_pair(qs, ks, rot_suf[0], rot_suf[1])

        k_joint = _repeat_kv_heads(torch.cat([kp.expand(m_bsz, -1, -1, -1), ks], dim=2), n_groups)
        v_joint = _repeat_kv_heads(torch.cat([vp.expand(m_bsz, -1, -1, -1), vs], dim=2), n_groups)
        out_s = F.scaled_dot_product_attention(
            qs,
            k_joint,
            v_joint,
            attn_mask=suf_joint_mask,
            dropout_p=0.0,
            scale=sa.scaling,
            is_causal=False,
        )
        out_s = out_s.transpose(1, 2).reshape(m_bsz, s_len, -1).contiguous()
        if gs is not None:
            out_s = out_s * torch.sigmoid(gs)
        return None, sa.o_proj(out_s)

    if gated:
        q_all_raw, g_all = torch.chunk(
            sa.q_proj(h_attn).view(total_tokens, -1, hdim * 2), 2, dim=-1
        )
        g_all = g_all.reshape(total_tokens, -1)
    else:
        q_all_raw = sa.q_proj(h_attn).view(total_tokens, -1, hdim)
        g_all = None
    if q_norm is not None:
        q_all_raw = q_norm(q_all_raw)
    qp = q_all_raw[:p_len].unsqueeze(0).transpose(1, 2)
    qs = q_all_raw[p_len:].reshape(m_bsz, s_len, -1, hdim).transpose(1, 2)
    qp, kp = _apply_rope_pair(qp, kp, rot_pre[0], rot_pre[1])
    qs, ks = _apply_rope_pair(qs, ks, rot_suf[0], rot_suf[1])

    kp_rep = _repeat_kv_heads(kp, n_groups)
    vp_rep = _repeat_kv_heads(vp, n_groups)
    out_p = F.scaled_dot_product_attention(
        qp,
        kp_rep,
        vp_rep,
        attn_mask=pre_attn_mask,
        dropout_p=0.0,
        scale=sa.scaling,
        is_causal=(state_causal and pre_attn_mask is None),
    )

    k_joint = _repeat_kv_heads(torch.cat([kp.expand(m_bsz, -1, -1, -1), ks], dim=2), n_groups)
    v_joint = _repeat_kv_heads(torch.cat([vp.expand(m_bsz, -1, -1, -1), vs], dim=2), n_groups)
    out_s = F.scaled_dot_product_attention(
        qs,
        k_joint,
        v_joint,
        attn_mask=suf_joint_mask,
        dropout_p=0.0,
        scale=sa.scaling,
        is_causal=False,
    )

    out_all = torch.cat(
        [
            out_p.transpose(1, 2).reshape(p_len, -1),
            out_s.transpose(1, 2).reshape(m_bsz * s_len, -1),
        ],
        dim=0,
    )
    if g_all is not None:
        out_all = out_all * torch.sigmoid(g_all)
    attn_all = sa.o_proj(out_all)
    return attn_all[:p_len].view(1, p_len, d_model), attn_all[p_len:].view(m_bsz, s_len, d_model)


def _run_shared_prefix_decoder_layer(
    layer: Any,
    layer_idx: int,
    layer_type: str,
    h_pre: torch.Tensor,
    h_suf: torch.Tensor,
    rot_pre: tuple[torch.Tensor, torch.Tensor],
    rot_suf: tuple[torch.Tensor, torch.Tensor],
    suf_joint_mask: torch.Tensor | None,
    suf_linear_mask: torch.Tensor | None,
    num_layers: int,
    *,
    state_causal: bool,
    is_last_layer: bool,
    pre_valid_3d: torch.Tensor | None = None,
    pre_attn_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    if _module_has_hooks_or_override(layer):
        raise _BlockBidirectionalIneligibleError("hooked_or_overridden_module")

    m_bsz = h_suf.shape[0]
    p_len = h_pre.shape[1]
    s_len = h_suf.shape[1]
    d_model = h_pre.shape[2]

    res_pre = h_pre
    res_suf = h_suf

    h_cat = torch.cat(
        [h_pre.reshape(p_len, d_model), h_suf.reshape(m_bsz * s_len, d_model)],
        dim=0,
    )
    norm_all = layer.input_layernorm(h_cat)
    norm_pre = norm_all[:p_len].view(1, p_len, d_model)
    norm_suf = norm_all[p_len:].view(m_bsz, s_len, d_model)
    has_pre_mask = pre_valid_3d is not None
    if has_pre_mask:
        norm_pre = norm_pre * pre_valid_3d

    if layer_type == "linear_attention":
        la = layer.linear_attn
        if _can_fuse_gated_delta_net(la):
            attn_pre, attn_suf = _run_fused_gated_delta_net(
                la,
                norm_all,
                norm_pre,
                norm_suf,
                suf_linear_mask,
                has_pre_mask=has_pre_mask,
                is_last_layer=is_last_layer,
            )
        else:
            p_cache = _SharedPrefixLinearCache(num_layers, has_prev=False)
            attn_pre = la(norm_pre, cache_params=p_cache, attention_mask=None)
            if not p_cache.has_captured(layer_idx):
                raise _BlockBidirectionalIneligibleError("linear_attention_cache_not_populated")
            f_cache = p_cache.fork_for_batch(layer_idx, m_bsz)
            attn_suf = la(norm_suf, cache_params=f_cache, attention_mask=suf_linear_mask)
    else:
        sa = layer.self_attn
        if _module_has_hooks_or_override(sa):
            raise _BlockBidirectionalIneligibleError("hooked_or_overridden_module")
        if _can_fuse_full_attention(sa):
            attn_pre, attn_suf = _run_fused_full_attention(
                sa,
                norm_all,
                norm_pre,
                norm_suf,
                rot_pre,
                rot_suf,
                suf_joint_mask,
                has_pre_mask=has_pre_mask,
                state_causal=state_causal,
                is_last_layer=is_last_layer,
                pre_attn_mask=pre_attn_mask,
            )
        else:
            hdim = int(sa.head_dim)
            n_groups = int(getattr(sa, "num_key_value_groups", 1))
            gated = sa.q_proj.out_features == 2 * sa.o_proj.in_features
            q_norm = getattr(sa, "q_norm", None)
            k_norm = getattr(sa, "k_norm", None)

            kp_raw = sa.k_proj(norm_pre).view(1, p_len, -1, hdim)
            kp = (k_norm(kp_raw) if k_norm is not None else kp_raw).transpose(1, 2)
            vp = sa.v_proj(norm_pre).view(1, p_len, -1, hdim).transpose(1, 2)

            if is_last_layer:
                kp = _apply_rope_single(kp, rot_pre[0], rot_pre[1])
                attn_pre = None
            else:
                if gated:
                    qp_raw, gp = torch.chunk(
                        sa.q_proj(norm_pre).view(1, p_len, -1, hdim * 2), 2, dim=-1
                    )
                    gp = gp.reshape(1, p_len, -1)
                else:
                    qp_raw = sa.q_proj(norm_pre).view(1, p_len, -1, hdim)
                    gp = None
                qp = (q_norm(qp_raw) if q_norm is not None else qp_raw).transpose(1, 2)
                qp, kp = _apply_rope_pair(qp, kp, rot_pre[0], rot_pre[1])
                kp_rep = _repeat_kv_heads(kp, n_groups)
                vp_rep = _repeat_kv_heads(vp, n_groups)
                out_p = F.scaled_dot_product_attention(
                    qp,
                    kp_rep,
                    vp_rep,
                    attn_mask=pre_attn_mask,
                    dropout_p=0.0,
                    scale=sa.scaling,
                    is_causal=(state_causal and pre_attn_mask is None),
                )
                out_p = out_p.transpose(1, 2).reshape(1, p_len, -1).contiguous()
                if gp is not None:
                    out_p = out_p * torch.sigmoid(gp)
                attn_pre = sa.o_proj(out_p)

            if gated:
                qs_raw, gs = torch.chunk(
                    sa.q_proj(norm_suf).view(m_bsz, s_len, -1, hdim * 2), 2, dim=-1
                )
                gs = gs.reshape(m_bsz, s_len, -1)
            else:
                qs_raw = sa.q_proj(norm_suf).view(m_bsz, s_len, -1, hdim)
                gs = None
            qs = (q_norm(qs_raw) if q_norm is not None else qs_raw).transpose(1, 2)
            ks_raw = sa.k_proj(norm_suf).view(m_bsz, s_len, -1, hdim)
            ks = (k_norm(ks_raw) if k_norm is not None else ks_raw).transpose(1, 2)
            vs = sa.v_proj(norm_suf).view(m_bsz, s_len, -1, hdim).transpose(1, 2)
            qs, ks = _apply_rope_pair(qs, ks, rot_suf[0], rot_suf[1])

            k_joint = _repeat_kv_heads(torch.cat([kp.expand(m_bsz, -1, -1, -1), ks], dim=2), n_groups)
            v_joint = _repeat_kv_heads(torch.cat([vp.expand(m_bsz, -1, -1, -1), vs], dim=2), n_groups)
            out_s = F.scaled_dot_product_attention(
                qs,
                k_joint,
                v_joint,
                attn_mask=suf_joint_mask,
                dropout_p=0.0,
                scale=sa.scaling,
                is_causal=False,
            )
            out_s = out_s.transpose(1, 2).reshape(m_bsz, s_len, -1).contiguous()
            if gs is not None:
                out_s = out_s * torch.sigmoid(gs)
            attn_suf = sa.o_proj(out_s)

    if is_last_layer:
        h_suf = res_suf + attn_suf
        h_suf = h_suf + layer.mlp(layer.post_attention_layernorm(h_suf))
        return None, h_suf

    h_pre_res = (res_pre + attn_pre).reshape(p_len, d_model)
    h_suf_res = (res_suf + attn_suf).reshape(m_bsz * s_len, d_model)
    combined = torch.cat([h_pre_res, h_suf_res], dim=0)
    out_all = combined + layer.mlp(layer.post_attention_layernorm(combined))
    h_pre_out = out_all[:p_len].view(1, p_len, d_model)
    h_suf_out = out_all[p_len:].view(m_bsz, s_len, d_model)
    if pre_valid_3d is not None:
        h_pre_out = h_pre_out * pre_valid_3d
    return h_pre_out, h_suf_out


class _BlockBidirGraphSlot:
    """Static-buffer CUDA Graph slot for a fixed ``(P_bucket, M_bucket, S_bucket)`` shape."""

    def __init__(
        self,
        *,
        language_model: Any,
        bucket: tuple[int, int, int],
        hidden_size: int,
        num_layers: int,
        state_causal: bool,
        question_causal: bool,
        dtype: torch.dtype,
        device: torch.device,
        graph_pool: Any,
        use_cuda_graph: bool,
        graph_factory: Callable[[], Any] | None = None,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for _BlockBidirGraphSlot")
        self.lm = language_model
        self.p_bucket, self.m_bucket, self.s_bucket = (
            int(bucket[0]),
            int(bucket[1]),
            int(bucket[2]),
        )
        self.bucket = (self.p_bucket, self.m_bucket, self.s_bucket)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.state_causal = bool(state_causal)
        self.question_causal = bool(question_causal)
        self.dtype = dtype
        self.device = device
        self.graph_pool = graph_pool
        self.use_cuda_graph = bool(use_cuda_graph)
        self._graph_factory = graph_factory
        self.corrupted = False
        self.max_readouts = self.m_bucket * 4
        self.use_3d_pos = bool(
            hasattr(self.lm.rotary_emb, "apply_interleaved_mrope")
            or hasattr(self.lm.rotary_emb, "mrope_section")
        )

        self.arange_p = torch.arange(self.p_bucket, device=device, dtype=torch.long)
        self.arange_s = torch.arange(self.s_bucket, device=device, dtype=torch.long)
        self.tril_s = (
            torch.tril(torch.ones((self.s_bucket, self.s_bucket), dtype=torch.bool, device=device))
            if self.question_causal
            else None
        )
        self.static_h_pre = torch.zeros(
            (1, self.p_bucket, self.hidden_size), dtype=dtype, device=device
        )
        self.static_h_suf = torch.zeros(
            (self.m_bucket, self.s_bucket, self.hidden_size), dtype=dtype, device=device
        )
        if self.use_3d_pos:
            self.static_pos_pre = torch.zeros((3, 1, self.p_bucket), dtype=torch.long, device=device)
            self.static_pos_suf = torch.zeros(
                (3, self.m_bucket, self.s_bucket), dtype=torch.long, device=device
            )
        else:
            self.static_pos_pre = torch.zeros((1, self.p_bucket), dtype=torch.long, device=device)
            self.static_pos_suf = torch.zeros(
                (self.m_bucket, self.s_bucket), dtype=torch.long, device=device
            )

        self.static_pre_valid_3d = torch.ones((1, self.p_bucket, 1), dtype=dtype, device=device)
        if self.state_causal:
            self.static_pre_attn_mask = torch.tril(
                torch.ones((self.p_bucket, self.p_bucket), dtype=torch.bool, device=device)
            ).view(1, 1, self.p_bucket, self.p_bucket)
        else:
            self.static_pre_attn_mask = torch.ones(
                (1, 1, 1, self.p_bucket), dtype=torch.bool, device=device
            )

        if self.question_causal:
            self.static_suf_joint_mask = torch.ones(
                (self.m_bucket, 1, self.s_bucket, self.p_bucket + self.s_bucket),
                dtype=torch.bool,
                device=device,
            )
        else:
            self.static_suf_joint_mask = torch.ones(
                (self.m_bucket, 1, 1, self.p_bucket + self.s_bucket),
                dtype=torch.bool,
                device=device,
            )
        self.static_suf_linear_mask = torch.ones(
            (self.m_bucket, self.s_bucket), dtype=torch.bool, device=device
        )
        self.static_readout_b_idx = torch.zeros((self.max_readouts,), dtype=torch.long, device=device)
        self.static_readout_s_idx = torch.zeros((self.max_readouts,), dtype=torch.long, device=device)
        self.static_readout_fp32 = torch.zeros(
            (self.max_readouts, self.hidden_size), dtype=torch.float32, device=device
        )

        self.graph: Any = None
        self.capture_s: float = 0.0

        if self.use_cuda_graph:
            self._capture()

    def close(self) -> None:
        self.graph = None
        self.graph_pool = None
        self.lm = None
        self.arange_p = None
        self.arange_s = None
        self.tril_s = None
        self.static_h_pre = None
        self.static_h_suf = None
        self.static_pos_pre = None
        self.static_pos_suf = None
        self.static_pre_valid_3d = None
        self.static_pre_attn_mask = None
        self.static_suf_joint_mask = None
        self.static_suf_linear_mask = None
        self.static_readout_b_idx = None
        self.static_readout_s_idx = None
        self.static_readout_fp32 = None

    def _init_dummy_capture_state(self) -> None:
        self.static_h_pre.zero_()
        self.static_h_suf.zero_()
        if self.use_3d_pos:
            self.static_pos_pre.copy_(self.arange_p.view(1, 1, -1).expand(3, 1, -1))
            self.static_pos_suf.copy_(
                (self.arange_s + self.p_bucket).view(1, 1, -1).expand(3, self.m_bucket, -1)
            )
        else:
            self.static_pos_pre.copy_(self.arange_p.unsqueeze(0))
            self.static_pos_suf.copy_(
                (self.arange_s + self.p_bucket).unsqueeze(0).expand(self.m_bucket, -1)
            )
        self.static_pre_valid_3d.fill_(1.0)
        if self.state_causal:
            r_idx = self.arange_p[:, None]
            c_idx = self.arange_p[None, :]
            self.static_pre_attn_mask.copy_((c_idx <= r_idx).view(1, 1, self.p_bucket, self.p_bucket))
        else:
            self.static_pre_attn_mask.fill_(True)
        if self.question_causal and self.tril_s is not None:
            self.static_suf_joint_mask[:, :, :, : self.p_bucket].fill_(True)
            self.static_suf_joint_mask[:, :, :, self.p_bucket :].copy_(
                self.tril_s.view(1, 1, self.s_bucket, self.s_bucket)
            )
        else:
            self.static_suf_joint_mask.fill_(True)
        self.static_suf_linear_mask.fill_(True)
        self.static_readout_b_idx.zero_()
        self.static_readout_s_idx.zero_()

    def _forward_step(self) -> torch.Tensor:
        h_pre = self.static_h_pre
        h_suf = self.static_h_suf
        rot_pre = self.lm.rotary_emb(h_pre, self.static_pos_pre)
        rot_suf = self.lm.rotary_emb(h_suf, self.static_pos_suf)
        layer_types = self.lm.config.layer_types
        for layer_idx in range(self.num_layers):
            h_pre, h_suf = _run_shared_prefix_decoder_layer(
                self.lm.layers[layer_idx],
                layer_idx,
                layer_types[layer_idx],
                h_pre,
                h_suf,
                rot_pre,
                rot_suf,
                self.static_suf_joint_mask,
                self.static_suf_linear_mask,
                self.num_layers,
                state_causal=self.state_causal,
                is_last_layer=(layer_idx == self.num_layers - 1),
                pre_valid_3d=self.static_pre_valid_3d,
                pre_attn_mask=self.static_pre_attn_mask,
            )
        gathered = h_suf[self.static_readout_b_idx, self.static_readout_s_idx]
        return self.lm.norm(gathered.unsqueeze(0)).squeeze(0).float()

    def _capture(self) -> None:
        grad_ctx = torch.no_grad() if torch is not None else nullcontext()
        with grad_ctx:
            t0 = time.perf_counter()
            self._init_dummy_capture_state()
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

    def prepare(
        self,
        *,
        h_pre: torch.Tensor,
        h_suf: torch.Tensor,
        pos_pre: torch.Tensor,
        next_pos: int,
        suffix_lens: Sequence[int],
        readout_b_idx: Sequence[int],
        readout_s_idx: Sequence[int],
    ) -> int:
        if self.corrupted:
            raise RuntimeError(f"Graph bucket {self.bucket} static buffers are marked corrupted")
        if not torch.is_tensor(h_pre) or not torch.is_tensor(h_suf) or not torch.is_tensor(pos_pre):
            raise ValueError("h_pre, h_suf, and pos_pre must be tensors")
        if h_pre.ndim != 3 or int(h_pre.shape[0]) != 1 or h_suf.ndim != 3:
            raise ValueError(
                f"Incompatible tensor ranks for graph bucket slot: h_pre={tuple(h_pre.shape)}, h_suf={tuple(h_suf.shape)}"
            )
        p_real = int(h_pre.shape[1])
        m_real = int(h_suf.shape[0])
        s_real = int(h_suf.shape[1])
        next_pos_i = _strict_int(next_pos, "next_pos")
        if next_pos_i < 0:
            raise ValueError(f"next_pos must be >= 0, got {next_pos_i}")
        if next_pos_i + self.s_bucket - 1 > (1 << 63) - 1:
            raise ValueError(
                f"next_pos ({next_pos_i}) + s_bucket ({self.s_bucket}) - 1 exceeds int64 range"
            )
        if (
            pos_pre.dtype not in _INTEGER_DTYPES
            or pos_pre.device != self.device
            or pos_pre.shape not in ((1, p_real), (3, 1, p_real))
        ):
            raise ValueError(
                f"Incompatible pos_pre shape/dtype/device: {tuple(pos_pre.shape)}, {pos_pre.dtype}, {pos_pre.device}"
            )
        if bool(pos_pre.lt(0).any().item()):
            raise ValueError("pos_pre values must be non-negative")
        validated_suffix_lens = [_strict_int(x, "suffix_len") for x in suffix_lens]
        validated_ro_b = [_strict_int(x, "readout_b_idx") for x in readout_b_idx]
        validated_ro_s = [_strict_int(x, "readout_s_idx") for x in readout_s_idx]
        total_readouts = len(validated_ro_b)
        if (
            p_real <= 0
            or p_real > self.p_bucket
            or m_real <= 0
            or m_real > self.m_bucket
            or s_real <= 0
            or s_real > self.s_bucket
            or total_readouts <= 0
            or total_readouts > self.max_readouts
            or len(validated_ro_s) != total_readouts
            or len(validated_suffix_lens) != m_real
        ):
            raise ValueError(
                f"Incompatible batch ({p_real}, {m_real}, {s_real}, ro={total_readouts}) "
                f"for bucket {self.bucket}"
            )
        if any(sl <= 0 or sl > s_real for sl in validated_suffix_lens):
            raise ValueError(f"Invalid suffix_lens {validated_suffix_lens} for width {s_real}")
        if (
            int(h_pre.shape[2]) != self.hidden_size
            or int(h_suf.shape[2]) != self.hidden_size
            or h_pre.device != self.device
            or h_suf.device != self.device
            or h_pre.dtype != self.dtype
            or h_suf.dtype != self.dtype
        ):
            raise ValueError("Incompatible device/dtype/hidden_size for graph bucket slot")
        for b_i, s_i in zip(validated_ro_b, validated_ro_s):
            if b_i < 0 or b_i >= m_real or s_i < 0 or s_i >= validated_suffix_lens[b_i]:
                raise ValueError(
                    f"Readout index ({b_i}, {s_i}) out of bounds for row lengths {validated_suffix_lens}"
                )

        pad_len = self.p_bucket - p_real
        grad_ctx = torch.no_grad() if torch is not None else nullcontext()
        with grad_ctx:
            try:
                if pad_len > 0:
                    self.static_h_pre[:, :pad_len, :].zero_()
                self.static_h_pre[:, pad_len:, :].copy_(h_pre)

                self.static_h_suf.zero_()
                self.static_h_suf[:m_real, :s_real, :].copy_(h_suf)

                self.static_pos_pre.zero_()
                if self.use_3d_pos:
                    if pos_pre.ndim == 2:
                        self.static_pos_pre[:, :, pad_len:].copy_(
                            pos_pre.unsqueeze(0).expand(3, 1, p_real)
                        )
                    else:
                        self.static_pos_pre[:, :, pad_len:].copy_(pos_pre)
                    self.static_pos_suf.copy_(
                        (self.arange_s + next_pos_i)
                        .view(1, 1, self.s_bucket)
                        .expand(3, self.m_bucket, self.s_bucket)
                    )
                else:
                    src_pos = pos_pre[0] if pos_pre.ndim == 3 else pos_pre
                    self.static_pos_pre[:, pad_len:].copy_(src_pos)
                    self.static_pos_suf.copy_(
                        (self.arange_s + next_pos_i)
                        .unsqueeze(0)
                        .expand(self.m_bucket, self.s_bucket)
                    )

                pre_valid_1d = self.arange_p >= pad_len
                self.static_pre_valid_3d.copy_(
                    pre_valid_1d.to(dtype=self.dtype).view(1, self.p_bucket, 1)
                )
                if self.state_causal:
                    r_idx = self.arange_p[:, None]
                    c_idx = self.arange_p[None, :]
                    pre_mask = ((c_idx >= pad_len) & (c_idx <= r_idx)) | (
                        (r_idx < pad_len) & (c_idx == r_idx)
                    )
                    self.static_pre_attn_mask.copy_(
                        pre_mask.view(1, 1, self.p_bucket, self.p_bucket)
                    )
                else:
                    self.static_pre_attn_mask.copy_(pre_valid_1d.view(1, 1, 1, self.p_bucket))

                padded_lens = list(validated_suffix_lens) + [0] * (self.m_bucket - m_real)
                len_t = torch.tensor(padded_lens, dtype=torch.long, device=self.device).unsqueeze(1)
                suf_valid_2d = self.arange_s.unsqueeze(0) < len_t
                self.static_suf_linear_mask.copy_(suf_valid_2d)

                if self.question_causal and self.tril_s is not None:
                    self.static_suf_joint_mask[:, :, :, : self.p_bucket].copy_(
                        pre_valid_1d.view(1, 1, 1, self.p_bucket).expand(
                            self.m_bucket, 1, self.s_bucket, self.p_bucket
                        )
                    )
                    suf_block = (
                        self.tril_s.view(1, 1, self.s_bucket, self.s_bucket)
                        & suf_valid_2d[:, None, None, :]
                    )
                    self.static_suf_joint_mask[:, :, :, self.p_bucket :].copy_(suf_block)
                else:
                    self.static_suf_joint_mask[:, :, :, : self.p_bucket].copy_(
                        pre_valid_1d.view(1, 1, 1, self.p_bucket).expand(
                            self.m_bucket, 1, 1, self.p_bucket
                        )
                    )
                    self.static_suf_joint_mask[:, :, :, self.p_bucket :].copy_(
                        suf_valid_2d[:, None, None, :]
                    )

                self.static_readout_b_idx.zero_()
                self.static_readout_s_idx.zero_()
                self.static_readout_b_idx[:total_readouts].copy_(
                    torch.tensor(validated_ro_b, dtype=torch.long, device=self.device)
                )
                self.static_readout_s_idx[:total_readouts].copy_(
                    torch.tensor(validated_ro_s, dtype=torch.long, device=self.device)
                )
            except BaseException:
                self.corrupted = True
                raise
        return total_readouts

    def replay(self, total_readouts: int) -> torch.Tensor:
        grad_ctx = torch.no_grad() if torch is not None else nullcontext()
        with grad_ctx:
            if self.use_cuda_graph and self.graph is not None:
                self.graph.replay()
            else:
                self.static_readout_fp32.copy_(self._forward_step())
            return self.static_readout_fp32[:total_readouts].clone()


class BlockBidirectionalRunner:
    """Shared-state multi-question runner with fail-closed eligibility and optional bucketed CUDA Graphs."""

    @staticmethod
    def _assert_model_available_for_runner(
        model: Any,
        *,
        owner_predictor: Any,
    ) -> None:
        if model is None:
            return
        for pred in iter_module_tree_owners(model, "_sensenova_predictor_ref"):
            if pred is owner_predictor or getattr(pred, "_closed", False):
                continue
            raise RuntimeError(
                "Model or shared submodule is already owned by an active Predictor. "
                "Close the active Predictor before attaching a standalone BlockBidirectionalRunner."
            )
        runners = list(iter_module_tree_owners(model, "_sensenova_block_bidir_runner_ref"))
        for obj in (model, getattr(model, "model", None)):
            direct = getattr(obj, "_block_bidir_runner", None) if obj is not None else None
            if direct is not None:
                runners.append(direct)
        for runner in runners:
            if is_block_bidir_runner_reserved(runner):
                raise RuntimeError(
                    "Model or shared submodule already has an unclosed BlockBidirectionalRunner. "
                    "Close the existing runner before attaching another one."
                )

    def __init__(
        self,
        model: Any,
        *,
        mode: str = "auto",
        configured_mode: str | None = None,
        fast_kernels: bool = True,
        min_prefix_tokens: int = 4,
        cuda_graph_mode: str = "off",
        cuda_graph_disabled_reason: str | None = None,
        prefix_buckets: Sequence[int] = DEFAULT_BLOCK_BIDIR_PREFIX_BUCKETS,
        question_buckets: Sequence[int] = DEFAULT_BLOCK_BIDIR_QUESTION_BUCKETS,
        suffix_buckets: Sequence[int] = DEFAULT_BLOCK_BIDIR_SUFFIX_BUCKETS,
        max_cached_graphs: int = DEFAULT_BLOCK_BIDIR_MAX_CACHED_GRAPHS,
        max_graph_total_tokens: int = DEFAULT_BLOCK_BIDIR_MAX_GRAPH_TOTAL_TOKENS,
        min_free_vram_bytes: int = DEFAULT_BLOCK_BIDIR_MIN_FREE_VRAM_BYTES,
        max_bucket_failures: int = 2,
        max_eager_suffix_tokens: int = DEFAULT_BLOCK_BIDIR_MAX_EAGER_SUFFIX_TOKENS,
        max_eager_mask_bytes: int = DEFAULT_BLOCK_BIDIR_MAX_EAGER_MASK_BYTES,
        max_eager_kv_bytes: int = DEFAULT_BLOCK_BIDIR_MAX_EAGER_KV_BYTES,
        max_eager_pad_ratio: float = DEFAULT_BLOCK_BIDIR_MAX_EAGER_PAD_RATIO,
        capability_source: str = "model_config",
        env: Mapping[str, str] | None = None,
        allow_cpu_simulation: bool = False,
        graph_factory: Callable[[], Any] | None = None,
        _owner_predictor: Any = None,
    ) -> None:
        resolved_mode = resolve_block_bidirectional_mode(mode, env={})
        resolved_configured = (
            resolved_mode
            if configured_mode is None
            else resolve_block_bidirectional_mode(configured_mode, env={})
        )
        if resolved_mode not in BLOCK_BIDIRECTIONAL_MODES:
            raise ValueError(f"Unsupported block_bidirectional mode: {resolved_mode!r}")
        resolved_graph_mode = resolve_block_bidirectional_cuda_graph_mode(
            cuda_graph_mode,
            env={} if _owner_predictor is not None else env,
        )
        if torch is None and model is not None:
            raise RuntimeError("PyTorch is required for BlockBidirectionalRunner")
        if model is not None:
            self._assert_model_available_for_runner(model, owner_predictor=_owner_predictor)
        self.model = model
        self.fast_kernels = bool(fast_kernels)
        self.min_prefix_tokens = max(1, int(min_prefix_tokens))
        self.prefix_buckets = tuple(sorted(int(b) for b in prefix_buckets))
        self.question_buckets = tuple(sorted(int(b) for b in question_buckets))
        self.suffix_buckets = tuple(sorted(int(b) for b in suffix_buckets))
        self.max_cached_graphs = max(1, int(max_cached_graphs))
        self.max_graph_total_tokens = max(64, int(max_graph_total_tokens))
        self.min_free_vram_bytes = max(0, int(min_free_vram_bytes))
        self._cuda_graph_disabled_reason_override = cuda_graph_disabled_reason
        self.max_bucket_failures = max(1, int(max_bucket_failures))
        self.max_eager_suffix_tokens = max(64, int(max_eager_suffix_tokens))
        self.max_eager_mask_bytes = max(4096, int(max_eager_mask_bytes))
        self.max_eager_kv_bytes = max(4096, int(max_eager_kv_bytes))
        self.max_eager_pad_ratio = max(1.0, float(max_eager_pad_ratio))
        self._env = env
        self.allow_cpu_simulation = bool(allow_cpu_simulation)
        self._graph_factory = graph_factory
        self._lock = threading.RLock()
        self._closed = False
        self._owner_predictor_ref = (
            weakref.ref(_owner_predictor) if _owner_predictor is not None else None
        )
        self.backbone, self.language_model = _resolve_backbones(model)
        self.capability = detect_block_bidirectional_capability(model)

        self._graph_slots: OrderedDict[tuple[int, int, int], _BlockBidirGraphSlot] = OrderedDict()
        self._graph_bucket_failures: dict[tuple[int, int, int], int] = {}
        self._disabled_graph_buckets: set[tuple[int, int, int]] = set()
        self._logged_graph_events: set[tuple[tuple[int, int, int], str]] = set()
        self._graph_pool: Any = None
        self._runtime_device: Any = None
        self._graph_device: torch.device | None = None
        self._graph_dtype: torch.dtype | None = None
        self._graph_hidden_size: int = 0

        is_causal = bool(self.capability["checkpoint_is_causal"])
        declares_bb = bool(self.capability["checkpoint_declares_block_bidirectional"])
        compatible = bool(self.capability["compatible"])

        enabled = False
        reason = "disabled_by_mode"
        state_causal = False
        question_causal = False
        exact_for_unmasked = False

        if resolved_mode == "off":
            enabled = False
            reason = "disabled_by_mode"
        elif not self.fast_kernels:
            enabled = False
            reason = "fast_kernels_disabled"
        elif not compatible:
            enabled = False
            reason = f"unsupported_architecture:{self.capability['incompatibility_reason']}"
        elif resolved_mode == "auto":
            if declares_bb:
                enabled = True
                reason = "enabled_metadata"
                state_causal = False
                question_causal = False
                exact_for_unmasked = False
            elif is_causal:
                enabled = True
                reason = "enabled_causal"
                state_causal = True
                question_causal = True
                exact_for_unmasked = False
            else:
                enabled = False
                reason = "auto_unmasked_bidirectional_checkpoint"
                exact_for_unmasked = False
        else:
            enabled = True
            if declares_bb:
                reason = "enabled_metadata"
                state_causal = False
                question_causal = False
            elif is_causal:
                reason = "enabled_causal"
                state_causal = True
                question_causal = True
            else:
                reason = "enabled_opt_in"
                state_causal = False
                question_causal = False
            exact_for_unmasked = False

        self._base_enabled = enabled
        self._base_reason = reason
        self.stats = BlockBidirectionalStats(
            mode=resolved_mode,
            configured_mode=resolved_configured,
            enabled=enabled,
            reason=reason,
            capability_source=str(capability_source),
            checkpoint_is_causal=is_causal,
            checkpoint_declares_block_bidirectional=declares_bb,
            exact_for_unmasked_bidirectional=exact_for_unmasked,
            state_causal=state_causal,
            question_causal=question_causal,
            cuda_graph_mode=resolved_graph_mode,
        )
        self._sync_eligibility_locked(force_reconfigure=True)
        if self.model is not None:
            tag_module_tree_owner(self.model, "_sensenova_block_bidir_runner_ref", self)

    def _is_training_mode(self) -> bool:
        return bool(
            getattr(self.model, "training", False)
            or getattr(self.backbone, "training", False)
            or getattr(self.language_model, "training", False)
        )

    def _is_model_quantized(self) -> bool:
        if getattr(self.model, "_quantization_active", False) or getattr(
            self.backbone, "_quantization_active", False
        ):
            return True
        if self.model is not None:
            for mod in iter_module_tree(self.model):
                if getattr(mod, "_is_quantized_linear", False):
                    return True
        return False

    def _sync_eligibility_locked(self, *, force_reconfigure: bool = False) -> None:
        if self._closed:
            self._clear_graph_slots_locked()
            self.stats.enabled = False
            self.stats.reason = "closed"
            self.stats.cuda_graph_enabled = False
            self.stats.cuda_graph_disabled_reason = "closed"
            return

        if not self._base_enabled:
            self.stats.enabled = False
            self.stats.reason = self._base_reason
            if force_reconfigure:
                self._configure_graph_eligibility_locked()
            return

        is_training = self._is_training_mode()
        if is_training:
            if force_reconfigure or self.stats.enabled or self.stats.reason != "training_mode":
                self._clear_graph_slots_locked()
                self.stats.enabled = False
                self.stats.reason = "training_mode"
                self.stats.cuda_graph_enabled = False
                self.stats.cuda_graph_disabled_reason = "training_mode"
            return

        restored_from_training = (not self.stats.enabled) and (self.stats.reason == "training_mode")
        self.stats.enabled = True
        self.stats.reason = self._base_reason

        embed_mod = getattr(self.language_model, "embed_tokens", None)
        device_or_dtype_changed = embed_mod is not None and (
            embed_mod.weight.device != self._graph_device
            or embed_mod.weight.dtype != self._graph_dtype
        )
        quant_drift = self.stats.cuda_graph_enabled and self._is_model_quantized()
        if force_reconfigure or restored_from_training or device_or_dtype_changed or quant_drift:
            self._configure_graph_eligibility_locked()

    def _clear_graph_slots_locked(self) -> None:
        for slot in list(self._graph_slots.values()):
            slot.close()
        self._graph_slots.clear()
        self.stats.cuda_graph_captured_buckets.clear()
        self._graph_bucket_failures.clear()
        self._disabled_graph_buckets.clear()
        self._logged_graph_events.clear()
        self._graph_pool = None

    def _configure_graph_eligibility_locked(self) -> None:
        self._clear_graph_slots_locked()
        embed_mod = getattr(self.language_model, "embed_tokens", None)
        if embed_mod is not None and hasattr(embed_mod, "weight"):
            self._runtime_device = embed_mod.weight.device
        else:
            self._runtime_device = None
        if not self.stats.enabled:
            self.stats.cuda_graph_enabled = False
            self.stats.cuda_graph_disabled_reason = self.stats.reason
            return
        if torch is None:
            self.stats.cuda_graph_enabled = False
            self.stats.cuda_graph_disabled_reason = "torch_unavailable"
            return
        if self._is_training_mode():
            self.stats.cuda_graph_enabled = False
            self.stats.cuda_graph_disabled_reason = "training_mode"
            return
        if self._is_model_quantized():
            self.stats.cuda_graph_enabled = False
            self.stats.cuda_graph_disabled_reason = "quantization_active"
            return
        if self.stats.cuda_graph_mode == "off":
            self.stats.cuda_graph_enabled = False
            self.stats.cuda_graph_disabled_reason = (
                self._cuda_graph_disabled_reason_override or "mode_off"
            )
            return
        if has_expandable_segments(env=self._env):
            self.stats.cuda_graph_enabled = False
            self.stats.cuda_graph_disabled_reason = "expandable_segments"
            return
        if embed_mod is None or not hasattr(embed_mod, "weight"):
            self.stats.cuda_graph_enabled = False
            self.stats.cuda_graph_disabled_reason = "missing_embeddings"
            return
        self._graph_device = embed_mod.weight.device
        self._graph_dtype = embed_mod.weight.dtype
        self._graph_hidden_size = int(embed_mod.weight.shape[1])

        if self._graph_device.type != "cuda" and not self.allow_cpu_simulation:
            self.stats.cuda_graph_enabled = False
            self.stats.cuda_graph_disabled_reason = f"device_{self._graph_device.type}"
            return
        if self._graph_device.type == "cuda":
            cuda_ok = False
            try:
                cuda_ok = bool(torch.cuda.is_available())
            except Exception:
                cuda_ok = False
            if not cuda_ok:
                self.stats.cuda_graph_enabled = False
                self.stats.cuda_graph_disabled_reason = "cuda_unavailable"
                return
            with torch.cuda.device(self._graph_device):
                self._graph_pool = torch.cuda.graphs.graph_pool_handle()

        self.stats.cuda_graph_enabled = True
        self.stats.cuda_graph_disabled_reason = None

    def sync_eligibility(self) -> None:
        """Re-check training/device/quantization drift under lock and refresh runtime eligibility."""
        with self._lock:
            self._sync_eligibility_locked()

    def reset(self) -> None:
        """Invalidate captured block-bidirectional CUDA Graphs and re-evaluate eligibility after lifecycle changes."""
        with self._lock:
            if self._closed:
                self._clear_graph_slots_locked()
                self.stats.enabled = False
                self.stats.reason = "closed"
                self.stats.cuda_graph_enabled = False
                self.stats.cuda_graph_disabled_reason = "closed"
                return
            self._sync_eligibility_locked(force_reconfigure=True)
            if self.model is not None:
                tag_module_tree_owner(self.model, "_sensenova_block_bidir_runner_ref", self)

    def close(self) -> None:
        """Release all captured block-bidirectional CUDA Graphs, static buffers, and ownership tags."""
        with self._lock:
            self._closed = True
            model = self.model
            if model is not None:
                clear_module_tree_owner(model, "_sensenova_block_bidir_runner_ref", self)
                clear_fusion_caches(model)
            self._clear_graph_slots_locked()
            self.stats.enabled = False
            self.stats.reason = "closed"
            self.stats.cuda_graph_enabled = False
            self.stats.cuda_graph_disabled_reason = "closed"
            _safe_cuda_empty_cache(self._graph_device or self._runtime_device)
            self.model = None
            self.backbone = None
            self.language_model = None

    def _evict_graph_slot_locked(
        self,
        bucket: tuple[int, int, int],
        *,
        count_failure: bool,
    ) -> None:
        slot = self._graph_slots.pop(bucket, None)
        if slot is not None:
            slot.close()
        b_list = list(bucket)
        if b_list in self.stats.cuda_graph_captured_buckets:
            self.stats.cuda_graph_captured_buckets.remove(b_list)
        if count_failure:
            fails = self._graph_bucket_failures.get(bucket, 0) + 1
            self._graph_bucket_failures[bucket] = fails
            if fails >= self.max_bucket_failures:
                self._disabled_graph_buckets.add(bucket)
        gc.collect()
        _safe_cuda_empty_cache(self._graph_device or self._runtime_device)

    def _log_graph_event_once(
        self,
        bucket: tuple[int, int, int],
        reason: str,
        exc: BaseException,
    ) -> None:
        key = (bucket, reason)
        if key not in self._logged_graph_events:
            self._logged_graph_events.add(key)
            logger.warning(
                "Block-bidirectional CUDA Graph %s on bucket %s (%s); falling back to Eager.",
                reason,
                bucket,
                type(exc).__name__,
            )

    def _has_safe_vram_for_graph_capture_locked(self, bucket: tuple[int, int, int]) -> bool:
        if (
            self._graph_device is None
            or self._graph_device.type != "cuda"
            or self._graph_factory is not None
            or self.min_free_vram_bytes <= 0
        ):
            return True
        mem_info_fn = getattr(torch.cuda, "mem_get_info", None)
        if not callable(mem_info_fn):
            return True
        try:
            free_bytes, _ = mem_info_fn(self._graph_device)
        except Exception:
            return True
        p_b, m_b, s_b = bucket
        total_toks = p_b + m_b * s_b
        num_layers = max(1, int(self.capability.get("num_layers", 1)))
        elem_bytes = 2 if self._graph_dtype in (torch.bfloat16, torch.float16) else 4
        est_pool_bytes = total_toks * max(1, self._graph_hidden_size) * elem_bytes * max(8, num_layers)
        return int(free_bytes) >= (self.min_free_vram_bytes + est_pool_bytes)

    def _get_or_capture_graph_slot_locked(
        self,
        bucket: tuple[int, int, int],
    ) -> _BlockBidirGraphSlot | None:
        if bucket in self._disabled_graph_buckets:
            return None
        slot = self._graph_slots.get(bucket)
        if slot is not None:
            if not slot.corrupted:
                self._graph_slots.move_to_end(bucket)
                return slot
            self._evict_graph_slot_locked(bucket, count_failure=True)
            if bucket in self._disabled_graph_buckets:
                return None

        while len(self._graph_slots) >= self.max_cached_graphs:
            oldest_key, oldest_slot = self._graph_slots.popitem(last=False)
            oldest_slot.close()
            oldest_list = list(oldest_key)
            if oldest_list in self.stats.cuda_graph_captured_buckets:
                self.stats.cuda_graph_captured_buckets.remove(oldest_list)
            gc.collect()
            _safe_cuda_empty_cache(self._graph_device or self._runtime_device)

        if not self._has_safe_vram_for_graph_capture_locked(bucket):
            self._log_graph_event_once(
                bucket,
                "insufficient_vram_headroom",
                MemoryError("Insufficient free VRAM for 3D CUDA Graph pool capture"),
            )
            return None

        use_graph = (
            self._graph_device is not None and self._graph_device.type == "cuda"
        ) or (self._graph_factory is not None)
        new_slot: _BlockBidirGraphSlot | None = None
        try:
            new_slot = _BlockBidirGraphSlot(
                language_model=self.language_model,
                bucket=bucket,
                hidden_size=self._graph_hidden_size,
                num_layers=int(self.capability["num_layers"]),
                state_causal=self.stats.state_causal,
                question_causal=self.stats.question_causal,
                dtype=self._graph_dtype,
                device=self._graph_device,
                graph_pool=self._graph_pool,
                use_cuda_graph=use_graph,
                graph_factory=self._graph_factory,
            )
        except Exception as exc:
            if new_slot is not None:
                new_slot.close()
            self._evict_graph_slot_locked(bucket, count_failure=True)
            if is_unrecoverable_device_error(exc):
                if isinstance(exc, UnrecoverableDeviceError):
                    raise
                raise UnrecoverableDeviceError(str(exc)) from exc
            self._log_graph_event_once(bucket, "capture_failed", exc)
            return None

        self._graph_slots[bucket] = new_slot
        b_list = list(bucket)
        if b_list not in self.stats.cuda_graph_captured_buckets:
            self.stats.cuda_graph_captured_buckets.append(b_list)
        self.stats.cuda_graph_capture_s += new_slot.capture_s
        return new_slot

    def _record_fallback(self, reason: str) -> None:
        self.stats.fallback_calls += 1
        self.stats.fallback_reasons[reason] = self.stats.fallback_reasons.get(reason, 0) + 1

    def record_single_question_bypass(self) -> None:
        with self._lock:
            self._record_fallback("single_question")

    def _validate_question_inputs(
        self,
        question: Any,
        *,
        require_min_prefix: bool = True,
    ) -> tuple[int | None, int, str | None]:
        inputs = getattr(question, "inputs", None)
        if not isinstance(inputs, Mapping) or "input_ids" not in inputs:
            return None, 0, "invalid_input_ids_shape"
        if any(key not in _ALLOWED_INPUT_KEYS for key in inputs):
            return None, 0, "unsupported_input_keys"
        input_ids = inputs["input_ids"]
        if not torch.is_tensor(input_ids) or input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 2:
            return None, 0, "invalid_input_ids_shape"
        if input_ids.dtype not in _TOKEN_ID_DTYPES:
            return None, int(input_ids.shape[1]), "invalid_input_ids_dtype"
        seq_len = int(input_ids.shape[1])

        attn_mask = inputs.get("attention_mask")
        if attn_mask is not None:
            if not torch.is_tensor(attn_mask) or attn_mask.shape != input_ids.shape:
                return None, seq_len, "non_unit_attention_mask"
            if attn_mask.dtype == torch.bool:
                mask_ok = bool(attn_mask.all().item())
            elif attn_mask.dtype in _INTEGER_DTYPES:
                mask_ok = bool(attn_mask.eq(1).all().item())
            else:
                mask_ok = False
            if not mask_ok:
                return None, seq_len, "non_unit_attention_mask"

        has_pv = inputs.get("pixel_values") is not None
        has_ig = inputs.get("image_grid_thw") is not None
        if has_pv != has_ig:
            return None, seq_len, "unpaired_image_tensors"
        has_pvv = inputs.get("pixel_values_videos") is not None
        has_vg = inputs.get("video_grid_thw") is not None
        if has_pvv != has_vg:
            return None, seq_len, "unpaired_video_tensors"
        if has_pv and has_pvv:
            return None, seq_len, "mixed_image_and_video"

        mm_types = inputs.get("mm_token_type_ids")
        if mm_types is not None:
            if (
                not torch.is_tensor(mm_types)
                or mm_types.shape != input_ids.shape
                or mm_types.dtype not in _INTEGER_DTYPES
            ):
                return None, seq_len, "invalid_mm_token_type_ids"

        raw_positions = getattr(question, "positions", None)
        positions = list(raw_positions) if raw_positions else [seq_len - 1]
        min_ro = seq_len - 1
        for pos in positions:
            if isinstance(pos, bool) or not isinstance(pos, int) or pos < 0 or pos >= seq_len:
                return None, seq_len, "readout_position_out_of_bounds"
            if pos < min_ro:
                min_ro = pos

        sp_len = getattr(question, "state_prefix_len", None)
        if sp_len is None:
            return None, seq_len, "missing_state_prefix_len"
        if isinstance(sp_len, bool) or not isinstance(sp_len, int):
            return None, seq_len, "invalid_state_prefix_len"
        if sp_len <= 0 or sp_len >= seq_len or sp_len > min_ro:
            return None, seq_len, "invalid_state_prefix_len"
        if require_min_prefix and sp_len < self.min_prefix_tokens:
            return None, seq_len, "insufficient_shared_prefix"

        return sp_len, seq_len, None

    def _partition_groups(
        self,
        encoded_questions: Sequence[tuple[str, Any]],
    ) -> list[tuple[list[tuple[str, Any]], str | None]]:
        groups: list[list[tuple[str, Any]]] = []
        group_meta: list[tuple[int | None, torch.Tensor | None, Mapping[str, Any], torch.Tensor | None, str | None]] = []

        for qid, question in encoded_questions:
            sp_len, _, reason = self._validate_question_inputs(question, require_min_prefix=True)
            if sp_len is None or reason is not None:
                groups.append([(qid, question)])
                group_meta.append((None, None, {}, None, reason or "ineligible_question"))
                continue
            inputs = question.inputs
            prefix_ids = inputs["input_ids"][0, :sp_len]
            mm_types = inputs.get("mm_token_type_ids")
            prefix_mm = mm_types[:, :sp_len] if mm_types is not None else None
            placed = False
            for idx, (g_sp, g_prefix, g_inputs, g_mm, _) in enumerate(group_meta):
                if (
                    g_sp == sp_len
                    and g_prefix is not None
                    and _tensors_equal(g_prefix, prefix_ids)
                    and _media_signature_compatible(g_inputs, inputs)
                    and _tensors_equal(g_mm, prefix_mm)
                ):
                    groups[idx].append((qid, question))
                    placed = True
                    break
            if not placed:
                groups.append([(qid, question)])
                group_meta.append((sp_len, prefix_ids, inputs, prefix_mm, None))

        result: list[tuple[list[tuple[str, Any]], str | None]] = []
        for grp, (_, _, _, _, err_reason) in zip(groups, group_meta):
            if len(grp) == 1:
                result.append((grp, err_reason or "unmatched_prefix_group"))
            else:
                result.append((grp, None))
        return result

    def _estimate_working_set_bytes(self, m_bsz: int, prefix_len: int, max_s: int) -> int:
        lm = self.language_model
        embed_mod = getattr(lm, "embed_tokens", None) if lm is not None else None
        weight = getattr(embed_mod, "weight", None)
        elem_bytes = int(weight.element_size()) if torch.is_tensor(weight) else 2
        hidden_size = int(weight.shape[1]) if torch.is_tensor(weight) and weight.ndim == 2 else 0
        if hidden_size <= 0 and lm is not None:
            hidden_size = int(getattr(getattr(lm, "config", None), "hidden_size", 0) or 0)

        max_kv_per_tok = 0
        layers = getattr(lm, "layers", None) if lm is not None else None
        layer_types = getattr(getattr(lm, "config", None), "layer_types", None) if lm is not None else None
        if layers is not None and isinstance(layer_types, (list, tuple)):
            for layer, ltype in zip(layers, layer_types):
                if ltype != "full_attention":
                    continue
                sa = getattr(layer, "self_attn", None)
                if sa is None:
                    continue
                head_dim = _positive_int_attr(sa, "head_dim")
                o_proj = getattr(sa, "o_proj", None)
                o_in = _positive_int_attr(o_proj, "in_features") if o_proj is not None else None
                if head_dim is not None and o_in is not None and o_in >= head_dim:
                    n_q = o_in // head_dim
                    kv_per_tok = 2 * n_q * head_dim * elem_bytes
                    if kv_per_tok > max_kv_per_tok:
                        max_kv_per_tok = kv_per_tok
        kv_bytes = m_bsz * (prefix_len + max_s) * max_kv_per_tok
        hidden_bytes = 4 * (prefix_len + m_bsz * max_s) * hidden_size * elem_bytes
        return kv_bytes + hidden_bytes

    def _split_group_for_memory_budget(
        self,
        group: Sequence[tuple[str, Any]],
        prefix_len: int,
    ) -> list[tuple[list[tuple[str, Any]], str | None]]:
        if len(group) <= 1:
            return [(list(group), None)]
        max_chunk_q = max(self.question_buckets) if self.question_buckets else 32
        indexed = [
            (int(q.inputs["input_ids"].shape[1]) - prefix_len, orig_idx, (qid, q))
            for orig_idx, (qid, q) in enumerate(group)
        ]
        indexed.sort(key=lambda item: (item[0], item[1]))

        chunks: list[tuple[list[tuple[str, Any]], str | None]] = []
        cur_items: list[tuple[int, int, tuple[str, Any]]] = []

        def _chunk_fits(items: list[tuple[int, int, tuple[str, Any]]]) -> bool:
            m = len(items)
            if m <= 1:
                return True
            if m > max_chunk_q:
                return False
            min_s = items[0][0]
            max_s = items[-1][0]
            if m * max_s > self.max_eager_suffix_tokens:
                return False
            if self._estimate_working_set_bytes(m, prefix_len, max_s) > self.max_eager_kv_bytes:
                return False
            if self.stats.question_causal:
                mask_bytes = m * max_s * (prefix_len + max_s)
                if mask_bytes > self.max_eager_mask_bytes:
                    return False
            if max_s > 128 and max_s > min_s * self.max_eager_pad_ratio:
                return False
            return True

        def _flush(items: list[tuple[int, int, tuple[str, Any]]], *, reason_if_single: str) -> None:
            if not items:
                return
            ordered = [pair for _, _, pair in sorted(items, key=lambda x: x[1])]
            chunks.append((ordered, reason_if_single if len(ordered) == 1 else None))

        for item in indexed:
            if not cur_items:
                cur_items = [item]
                continue
            candidate = cur_items + [item]
            if _chunk_fits(candidate):
                cur_items = candidate
            else:
                _flush(cur_items, reason_if_single="eager_memory_budget_exceeded")
                cur_items = [item]
        _flush(cur_items, reason_if_single="eager_memory_budget_exceeded")
        return chunks

    def _run_single_fixed_boundary(
        self,
        question: Any,
        criteria: Any,
        sequential_fn: Callable[[Any, Any], dict[str, Any]],
    ) -> dict[str, Any]:
        sp_len, seq_len, reason = self._validate_question_inputs(question, require_min_prefix=False)
        decode_fn = getattr(self.model, "decode_readout_states", None)
        if sp_len is None or reason is not None or not callable(decode_fn):
            return sequential_fn(question, criteria)
        if _module_has_hooks_or_override(self.backbone):
            return sequential_fn(question, criteria)

        device = self.model.lm_head.weight.device
        inputs = question.inputs
        input_ids = inputs["input_ids"].to(device=device)
        has_image = inputs.get("pixel_values") is not None and inputs.get("image_grid_thw") is not None
        has_video = (
            inputs.get("pixel_values_videos") is not None and inputs.get("video_grid_thw") is not None
        )
        media_token_id = None
        if has_image or has_video:
            root_cfg = getattr(self.backbone, "config", None)
            media_token_id = (
                getattr(root_cfg, "image_token_id", None)
                if has_image
                else getattr(root_cfg, "video_token_id", None)
            )
            if media_token_id is None:
                return sequential_fn(question, criteria)
            if not hasattr(self.backbone, "get_placeholder_mask") or not hasattr(
                self.backbone, "get_rope_index"
            ):
                return sequential_fn(question, criteria)

        use_hooked_lm = _model_has_bypassed_hooks_or_overrides(None, self.language_model)
        suf_len = seq_len - sp_len
        if use_hooked_lm and seq_len * seq_len > self.max_eager_mask_bytes:
            raise RuntimeError(
                f"Hooked fixed-boundary attention mask ({seq_len * seq_len} bytes) exceeds "
                f"max_eager_mask_bytes ({self.max_eager_mask_bytes})"
            )
        if not use_hooked_lm and self.stats.question_causal and suf_len * seq_len > self.max_eager_mask_bytes:
            raise RuntimeError(
                f"Single-question causal suffix mask ({suf_len * seq_len} bytes) exceeds "
                f"max_eager_mask_bytes ({self.max_eager_mask_bytes})"
            )

        if hasattr(self.backbone, "rope_deltas"):
            self.backbone.rope_deltas = None
        try:
            embed_fn = (
                self.backbone.get_input_embeddings()
                if hasattr(self.backbone, "get_input_embeddings")
                else self.language_model.embed_tokens
            )
            inputs_embeds = embed_fn(input_ids)
            if has_image:
                pv = inputs["pixel_values"].to(device=device, dtype=inputs_embeds.dtype)
                grid_thw = inputs["image_grid_thw"].to(device=device)
                img_out = self.backbone.get_image_features(pv, grid_thw, return_dict=True)
                img_embeds = torch.cat(list(img_out.pooler_output), dim=0).to(
                    device=device, dtype=inputs_embeds.dtype
                )
                img_mask, _ = self.backbone.get_placeholder_mask(
                    input_ids, inputs_embeds=inputs_embeds, image_features=img_embeds
                )
                inputs_embeds = inputs_embeds.masked_scatter(img_mask, img_embeds)
                raw_mm = inputs.get("mm_token_type_ids")
                mm_t = (
                    raw_mm.to(device=device)
                    if raw_mm is not None
                    else input_ids.eq(media_token_id).int()
                )
                pos_ids, _ = self.backbone.get_rope_index(
                    input_ids,
                    mm_token_type_ids=mm_t,
                    image_grid_thw=grid_thw,
                    attention_mask=torch.ones_like(input_ids),
                )
            elif has_video:
                pv = inputs["pixel_values_videos"].to(device=device, dtype=inputs_embeds.dtype)
                grid_thw = inputs["video_grid_thw"].to(device=device)
                vid_out = self.backbone.get_video_features(pv, grid_thw, return_dict=True)
                vid_embeds = torch.cat(list(vid_out.pooler_output), dim=0).to(
                    device=device, dtype=inputs_embeds.dtype
                )
                _, vid_mask = self.backbone.get_placeholder_mask(
                    input_ids, inputs_embeds=inputs_embeds, video_features=vid_embeds
                )
                inputs_embeds = inputs_embeds.masked_scatter(vid_mask, vid_embeds)
                raw_mm = inputs.get("mm_token_type_ids")
                mm_t = (
                    raw_mm.to(device=device)
                    if raw_mm is not None
                    else (input_ids.eq(media_token_id).long() * 2)
                )
                pos_ids, _ = self.backbone.get_rope_index(
                    input_ids,
                    mm_token_type_ids=mm_t,
                    video_grid_thw=grid_thw,
                    attention_mask=torch.ones_like(input_ids),
                )
            else:
                pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)

            if not use_hooked_lm:
                h_pre = inputs_embeds[:, :sp_len, :]
                h_suf = inputs_embeds[:, sp_len:, :]
                pos_pre = pos_ids[..., :sp_len]
                pos_suf = pos_ids[..., sp_len:]
                rot_pre = self.language_model.rotary_emb(h_pre, pos_pre)
                rot_suf = self.language_model.rotary_emb(h_suf, pos_suf)
                if self.stats.question_causal:
                    pre_ones = torch.ones((1, 1, suf_len, sp_len), dtype=torch.bool, device=device)
                    tril = torch.tril(torch.ones((suf_len, suf_len), dtype=torch.bool, device=device))
                    suf_joint_mask: torch.Tensor | None = torch.cat(
                        [pre_ones, tril.view(1, 1, suf_len, suf_len)], dim=-1
                    )
                else:
                    suf_joint_mask = None
                num_layers = int(self.capability["num_layers"])
                layer_types = self.language_model.config.layer_types
                try:
                    for layer_idx in range(num_layers):
                        h_pre, h_suf = _run_shared_prefix_decoder_layer(
                            self.language_model.layers[layer_idx],
                            layer_idx,
                            layer_types[layer_idx],
                            h_pre,
                            h_suf,
                            rot_pre,
                            rot_suf,
                            suf_joint_mask,
                            None,
                            num_layers,
                            state_causal=self.stats.state_causal,
                            is_last_layer=(layer_idx == num_layers - 1),
                        )
                except _BlockBidirectionalIneligibleError:
                    use_hooked_lm = True
                else:
                    if not question.positions:
                        gathered = h_suf[0, -1:]
                        normed = self.language_model.norm(gathered.unsqueeze(0)).squeeze(0)
                        return decode_fn(question, normed[0], criteria)
                    rel_positions = [int(p) - sp_len for p in question.positions]
                    gathered = h_suf[0, rel_positions]
                    normed = self.language_model.norm(gathered.unsqueeze(0)).squeeze(0)
                    return decode_fn(question, normed, criteria)

            if seq_len * seq_len > self.max_eager_mask_bytes:
                raise RuntimeError(
                    f"Single-question fixed-boundary attention mask ({seq_len * seq_len} bytes) "
                    f"exceeds max_eager_mask_bytes ({self.max_eager_mask_bytes})"
                )
            idx = torch.arange(seq_len, device=device)
            row_in_pre = idx[:, None] < sp_len
            col_in_pre = idx[None, :] < sp_len
            state_mask = row_in_pre & col_in_pre
            if self.stats.state_causal:
                state_mask = state_mask & (idx[None, :] <= idx[:, None])
            q_to_state = (~row_in_pre) & col_in_pre
            q_to_q = (~row_in_pre) & (~col_in_pre)
            if self.stats.question_causal:
                q_to_q = q_to_q & (idx[None, :] <= idx[:, None])
            mask_bool = (state_mask | q_to_state | q_to_q).view(1, 1, seq_len, seq_len)

            hidden = self.language_model(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                position_ids=pos_ids,
                attention_mask={"full_attention": mask_bool, "linear_attention": None},
                use_cache=False,
                return_dict=True,
            ).last_hidden_state[0]
        finally:
            if hasattr(self.backbone, "rope_deltas"):
                self.backbone.rope_deltas = None

        if not question.positions:
            return decode_fn(question, hidden[-1], criteria)
        return decode_fn(question, hidden[question.positions], criteria)

    def _run_fallback_single(
        self,
        question: Any,
        criteria: Any,
        sequential_fn: Callable[[Any, Any], dict[str, Any]],
    ) -> dict[str, Any]:
        # Only checkpoints explicitly declaring block-bidirectional attention use
        # fixed-boundary single-question fallback; stock non-causal checkpoints
        # strictly stay on the native 24-causal + 8-full-bidirectional path.
        if (
            self.stats.enabled
            and self.stats.checkpoint_declares_block_bidirectional
            and not self.stats.state_causal
        ):
            return self._run_single_fixed_boundary(question, criteria, sequential_fn)
        return sequential_fn(question, criteria)

    def _prepare_prefix_and_suffix_inputs(
        self,
        group: Sequence[tuple[str, Any]],
        device: torch.device,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        list[list[int]],
        list[int],
        int,
    ]:
        seqs: list[list[int]] = []
        prefix_len: int | None = None
        first_prefix_tensor: torch.Tensor | None = None
        first_prefix_mm: torch.Tensor | None = None
        first_inputs_ref: Mapping[str, Any] | None = None

        for _, question in group:
            sp_len, _, reason = self._validate_question_inputs(question, require_min_prefix=True)
            if sp_len is None or reason is not None:
                raise _BlockBidirectionalIneligibleError(reason or "invalid_question_inputs")
            inputs = question.inputs
            input_ids = inputs["input_ids"]
            cur_prefix = input_ids[0, :sp_len]
            mm_types = inputs.get("mm_token_type_ids")
            cur_prefix_mm = mm_types[:, :sp_len] if mm_types is not None else None
            if prefix_len is None:
                prefix_len = sp_len
                first_prefix_tensor = cur_prefix
                first_prefix_mm = cur_prefix_mm
                first_inputs_ref = inputs
            else:
                if (
                    sp_len != prefix_len
                    or not _tensors_equal(first_prefix_tensor, cur_prefix)
                    or not _media_signature_compatible(first_inputs_ref, inputs)
                    or not _tensors_equal(first_prefix_mm, cur_prefix_mm)
                ):
                    raise _BlockBidirectionalIneligibleError("mismatched_state_prefix")
            seqs.append([int(t) for t in input_ids[0].tolist()])

        if prefix_len is None or prefix_len < self.min_prefix_tokens:
            raise _BlockBidirectionalIneligibleError("insufficient_shared_prefix")

        suffix_seqs = [seq[prefix_len:] for seq in seqs]
        suffix_lens = [len(s) for s in suffix_seqs]
        if any(s_len <= 0 for s_len in suffix_lens):
            raise _BlockBidirectionalIneligibleError("empty_suffix")

        max_suf_len = max(suffix_lens)
        text_config = self.language_model.config
        max_pos = getattr(text_config, "max_position_embeddings", None)
        if isinstance(max_pos, int) and max_pos > 0 and (prefix_len + max_suf_len) > max_pos:
            raise _BlockBidirectionalIneligibleError("exceeds_context_limit")

        pad_id = int(getattr(text_config, "pad_token_id", 0) or 0)
        padded_suffixes = [
            s + [pad_id] * (max_suf_len - len(s))
            for s in suffix_seqs
        ]
        prefix_ids = torch.tensor([seqs[0][:prefix_len]], dtype=torch.long, device=device)
        suffix_ids = torch.tensor(padded_suffixes, dtype=torch.long, device=device)

        first_inputs = group[0][1].inputs
        has_image = (
            first_inputs.get("pixel_values") is not None
            and first_inputs.get("image_grid_thw") is not None
        )
        has_video = (
            first_inputs.get("pixel_values_videos") is not None
            and first_inputs.get("video_grid_thw") is not None
        )
        if has_image and has_video:
            raise _BlockBidirectionalIneligibleError("mixed_image_and_video")

        embed_fn = (
            self.backbone.get_input_embeddings()
            if hasattr(self.backbone, "get_input_embeddings")
            else self.language_model.embed_tokens
        )
        h_pre = embed_fn(prefix_ids)
        h_suf = embed_fn(suffix_ids)
        m_bsz = len(group)

        if has_image or has_video:
            root_cfg = getattr(self.backbone, "config", None)
            media_token_id = (
                getattr(root_cfg, "image_token_id", None)
                if has_image
                else getattr(root_cfg, "video_token_id", None)
            )
            if media_token_id is None:
                raise _BlockBidirectionalIneligibleError("missing_media_token_id")
            if any(media_token_id in suf for suf in suffix_seqs):
                raise _BlockBidirectionalIneligibleError("media_token_in_suffix")

            for _, question in group:
                mm_types = question.inputs.get("mm_token_type_ids")
                if mm_types is not None and bool(mm_types[:, prefix_len:].ne(0).any().item()):
                    raise _BlockBidirectionalIneligibleError("media_token_in_suffix")

            if not hasattr(self.backbone, "get_placeholder_mask") or not hasattr(
                self.backbone, "get_rope_index"
            ):
                raise _BlockBidirectionalIneligibleError("missing_multimodal_api")

            if has_image:
                pv = first_inputs["pixel_values"].to(device=device, dtype=h_pre.dtype)
                grid_thw = first_inputs["image_grid_thw"].to(device=device)
                img_out = self.backbone.get_image_features(pv, grid_thw, return_dict=True)
                img_embeds = torch.cat(list(img_out.pooler_output), dim=0).to(
                    device=device, dtype=h_pre.dtype
                )
                img_mask, _ = self.backbone.get_placeholder_mask(
                    prefix_ids, inputs_embeds=h_pre, image_features=img_embeds
                )
                h_pre = h_pre.masked_scatter(img_mask, img_embeds)
                raw_mm = first_inputs.get("mm_token_type_ids")
                prefix_mm = (
                    raw_mm[:, :prefix_len].to(device=device)
                    if raw_mm is not None
                    else prefix_ids.eq(media_token_id).int()
                )
                pos_pre, _ = self.backbone.get_rope_index(
                    prefix_ids,
                    mm_token_type_ids=prefix_mm,
                    image_grid_thw=grid_thw,
                    attention_mask=torch.ones_like(prefix_ids),
                )
            else:
                pv = first_inputs["pixel_values_videos"].to(device=device, dtype=h_pre.dtype)
                grid_thw = first_inputs["video_grid_thw"].to(device=device)
                vid_out = self.backbone.get_video_features(pv, grid_thw, return_dict=True)
                vid_embeds = torch.cat(list(vid_out.pooler_output), dim=0).to(
                    device=device, dtype=h_pre.dtype
                )
                _, vid_mask = self.backbone.get_placeholder_mask(
                    prefix_ids, inputs_embeds=h_pre, video_features=vid_embeds
                )
                h_pre = h_pre.masked_scatter(vid_mask, vid_embeds)
                raw_mm = first_inputs.get("mm_token_type_ids")
                prefix_mm = (
                    raw_mm[:, :prefix_len].to(device=device)
                    if raw_mm is not None
                    else (prefix_ids.eq(media_token_id).long() * 2)
                )
                pos_pre, _ = self.backbone.get_rope_index(
                    prefix_ids,
                    mm_token_type_ids=prefix_mm,
                    video_grid_thw=grid_thw,
                    attention_mask=torch.ones_like(prefix_ids),
                )

            if pos_pre.ndim != 3 or pos_pre.shape != (3, 1, prefix_len):
                raise _BlockBidirectionalIneligibleError("invalid_multimodal_position_ids")
            next_pos = int(pos_pre.max().item()) + 1
            if isinstance(max_pos, int) and max_pos > 0 and (next_pos + max_suf_len) > max_pos:
                raise _BlockBidirectionalIneligibleError("exceeds_context_limit")
            pos_suf = (
                (torch.arange(max_suf_len, device=device, dtype=torch.long) + next_pos)
                .view(1, 1, max_suf_len)
                .expand(3, m_bsz, max_suf_len)
            )
        else:
            next_pos = prefix_len
            pos_pre = torch.arange(prefix_len, device=device, dtype=torch.long).unsqueeze(0)
            pos_suf = (
                (torch.arange(max_suf_len, device=device, dtype=torch.long) + prefix_len)
                .unsqueeze(0)
                .expand(m_bsz, max_suf_len)
            )

        readout_suffix_positions: list[list[int]] = []
        for idx, (_, question) in enumerate(group):
            if question.positions:
                rel = [int(p) - prefix_len for p in question.positions]
            else:
                rel = [suffix_lens[idx] - 1]
            if any(p < 0 or p >= suffix_lens[idx] for p in rel):
                raise _BlockBidirectionalIneligibleError("readout_position_out_of_bounds")
            readout_suffix_positions.append(rel)

        return (
            h_pre,
            h_suf,
            pos_pre,
            pos_suf,
            next_pos,
            readout_suffix_positions,
            suffix_lens,
            prefix_len,
        )

    def _try_graph_readout_locked(
        self,
        *,
        h_pre: torch.Tensor,
        h_suf: torch.Tensor,
        pos_pre: torch.Tensor,
        next_pos: int,
        suffix_lens: Sequence[int],
        batch_indices: Sequence[int],
        seq_indices: Sequence[int],
        prefix_len: int,
    ) -> torch.Tensor | None:
        if _model_has_bypassed_hooks_or_overrides(self.backbone, self.language_model):
            self._clear_graph_slots_locked()
            return None
        embed_mod = getattr(self.language_model, "embed_tokens", None)
        if embed_mod is not None and (
            embed_mod.weight.device != self._graph_device
            or embed_mod.weight.dtype != self._graph_dtype
        ):
            self._configure_graph_eligibility_locked()

        if not self.stats.cuda_graph_enabled:
            return None

        m_real = int(h_suf.shape[0])
        s_real = int(h_suf.shape[1])
        bucket = select_block_bidir_bucket(
            prefix_len,
            m_real,
            s_real,
            prefix_buckets=self.prefix_buckets,
            question_buckets=self.question_buckets,
            suffix_buckets=self.suffix_buckets,
        )
        if bucket is None:
            self.stats.cuda_graph_fallbacks += 1
            return None
        if bucket[0] + bucket[1] * bucket[2] > self.max_graph_total_tokens:
            self.stats.cuda_graph_fallbacks += 1
            return None
        if len(batch_indices) > bucket[1] * 4:
            self.stats.cuda_graph_fallbacks += 1
            return None

        slot = self._get_or_capture_graph_slot_locked(bucket)
        if slot is None:
            self.stats.cuda_graph_fallbacks += 1
            return None

        try:
            total_ro = slot.prepare(
                h_pre=h_pre,
                h_suf=h_suf,
                pos_pre=pos_pre,
                next_pos=next_pos,
                suffix_lens=suffix_lens,
                readout_b_idx=batch_indices,
                readout_s_idx=seq_indices,
            )
        except Exception as exc:
            if slot.corrupted:
                self._evict_graph_slot_locked(bucket, count_failure=True)
            if is_unrecoverable_device_error(exc):
                if isinstance(exc, UnrecoverableDeviceError):
                    raise
                raise UnrecoverableDeviceError(str(exc)) from exc
            self._log_graph_event_once(bucket, "staging_failed", exc)
            self.stats.cuda_graph_fallbacks += 1
            return None

        try:
            readout_fp32 = slot.replay(total_ro)
        except Exception as exc:
            self._evict_graph_slot_locked(bucket, count_failure=True)
            if is_unrecoverable_device_error(exc):
                if isinstance(exc, UnrecoverableDeviceError):
                    raise
                raise UnrecoverableDeviceError(str(exc)) from exc
            self._log_graph_event_once(bucket, "replay_failed", exc)
            self.stats.cuda_graph_fallbacks += 1
            return None

        self._graph_bucket_failures.pop(bucket, None)
        self.stats.cuda_graph_hits += 1
        return readout_fp32

    def _run_eager_readout(
        self,
        *,
        h_pre: torch.Tensor,
        h_suf: torch.Tensor,
        pos_pre: torch.Tensor,
        pos_suf: torch.Tensor,
        suffix_lens: Sequence[int],
        batch_indices: Sequence[int],
        seq_indices: Sequence[int],
        prefix_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        rot_pre = self.language_model.rotary_emb(h_pre, pos_pre)
        rot_suf = self.language_model.rotary_emb(h_suf, pos_suf)
        m_bsz = int(h_suf.shape[0])
        s_len = int(h_suf.shape[1])
        has_padding = any(length < s_len for length in suffix_lens)

        suf_valid_2d: torch.Tensor | None = None
        if has_padding:
            col_idx = torch.arange(s_len, device=device).unsqueeze(0)
            len_t = torch.tensor(suffix_lens, dtype=torch.long, device=device).unsqueeze(1)
            suf_valid_2d = col_idx < len_t

        if self.stats.question_causal:
            pre_ones = torch.ones((m_bsz, 1, s_len, prefix_len), dtype=torch.bool, device=device)
            tril = torch.tril(torch.ones((s_len, s_len), dtype=torch.bool, device=device))
            suf_block = tril.view(1, 1, s_len, s_len).expand(m_bsz, 1, s_len, s_len)
            if suf_valid_2d is not None:
                suf_block = suf_block & suf_valid_2d[:, None, None, :]
            suf_joint_mask: torch.Tensor | None = torch.cat([pre_ones, suf_block], dim=-1)
        elif suf_valid_2d is not None:
            pre_ones = torch.ones((m_bsz, 1, 1, prefix_len), dtype=torch.bool, device=device)
            suf_joint_mask = torch.cat([pre_ones, suf_valid_2d[:, None, None, :]], dim=-1)
        else:
            suf_joint_mask = None

        suf_linear_mask = suf_valid_2d if has_padding else None

        num_layers = int(self.capability["num_layers"])
        layer_types = self.language_model.config.layer_types
        for layer_idx in range(num_layers):
            h_pre, h_suf = _run_shared_prefix_decoder_layer(
                self.language_model.layers[layer_idx],
                layer_idx,
                layer_types[layer_idx],
                h_pre,
                h_suf,
                rot_pre,
                rot_suf,
                suf_joint_mask,
                suf_linear_mask,
                num_layers,
                state_causal=self.stats.state_causal,
                is_last_layer=(layer_idx == num_layers - 1),
            )

        b_idx_t = torch.tensor(batch_indices, dtype=torch.long, device=device)
        s_idx_t = torch.tensor(seq_indices, dtype=torch.long, device=device)
        gathered = h_suf[b_idx_t, s_idx_t]
        return self.language_model.norm(gathered.unsqueeze(0)).squeeze(0)

    def _run_group(
        self,
        group: Sequence[tuple[str, Any]],
        criteria_by_qid: Mapping[str, Any],
    ) -> dict[str, dict[str, Any]]:
        if _model_has_bypassed_hooks_or_overrides(self.backbone, self.language_model):
            self._clear_graph_slots_locked()
            raise _BlockBidirectionalIneligibleError("hooked_or_overridden_module")
        device = self.model.lm_head.weight.device
        if hasattr(self.backbone, "rope_deltas"):
            self.backbone.rope_deltas = None
        try:
            (
                h_pre,
                h_suf,
                pos_pre,
                pos_suf,
                next_pos,
                readout_suffix_positions,
                suffix_lens,
                prefix_len,
            ) = self._prepare_prefix_and_suffix_inputs(group, device)

            batch_indices: list[int] = []
            seq_indices: list[int] = []
            spans: list[tuple[int, int]] = []
            cursor = 0
            for q_idx, rel_positions in enumerate(readout_suffix_positions):
                for pos in rel_positions:
                    batch_indices.append(q_idx)
                    seq_indices.append(pos)
                spans.append((cursor, cursor + len(rel_positions)))
                cursor += len(rel_positions)

            normed = self._try_graph_readout_locked(
                h_pre=h_pre,
                h_suf=h_suf,
                pos_pre=pos_pre,
                next_pos=next_pos,
                suffix_lens=suffix_lens,
                batch_indices=batch_indices,
                seq_indices=seq_indices,
                prefix_len=prefix_len,
            )
            if normed is None:
                normed = self._run_eager_readout(
                    h_pre=h_pre,
                    h_suf=h_suf,
                    pos_pre=pos_pre,
                    pos_suf=pos_suf,
                    suffix_lens=suffix_lens,
                    batch_indices=batch_indices,
                    seq_indices=seq_indices,
                    prefix_len=prefix_len,
                    device=device,
                )
        finally:
            if hasattr(self.backbone, "rope_deltas"):
                self.backbone.rope_deltas = None

        decode_fn = getattr(self.model, "decode_readout_states", None)
        if not callable(decode_fn):
            raise _BlockBidirectionalIneligibleError("missing_decode_readout_states")

        decode_cls_fn = getattr(self.model, "decode_classification_logits", None)
        cls_items: list[tuple[str, Any, int]] = []
        loc_items: list[tuple[str, Any, int, int]] = []
        for idx, (qid, question) in enumerate(group):
            lo, hi = spans[idx]
            if not question.positions and callable(decode_cls_fn):
                cls_items.append((qid, question, lo))
            else:
                loc_items.append((qid, question, lo, hi))

        answers: dict[str, dict[str, Any]] = {}
        if cls_items:
            cls_rows = torch.tensor([row for _, _, row in cls_items], dtype=torch.long, device=device)
            cls_states = normed.index_select(0, cls_rows)
            cls_logits_cpu = fp32_lm_head_logits(cls_states, self.model.lm_head).detach().cpu()
            for row_idx, (qid, question, _) in enumerate(cls_items):
                logits_row = cls_logits_cpu[row_idx, : len(question.keys)]
                answers[qid] = decode_cls_fn(question, logits_row, criteria_by_qid.get(qid))

        for qid, question, lo, hi in loc_items:
            answers[qid] = decode_fn(question, normed[lo:hi], criteria_by_qid.get(qid))
        return answers

    def predict_questions(
        self,
        encoded_questions: Sequence[tuple[str, Any]],
        criteria_by_qid: Mapping[str, Any],
        *,
        sequential_fn: Callable[[Any, Any], dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """Evaluate multiple encoded questions using shared-state fast path with fail-closed fallback."""
        with self._lock:
            if self._closed:
                raise RuntimeError("BlockBidirectionalRunner is closed.")
            self._sync_eligibility_locked()
            if not self.stats.enabled:
                self._record_fallback(self.stats.reason)
                return {
                    qid: sequential_fn(question, criteria_by_qid.get(qid))
                    for qid, question in encoded_questions
                }
            # N == 1 single-question requests strictly keep native sequential
            # execution (24 causal GDN + 8 bidirectional Full-Attention).
            if len(encoded_questions) <= 1:
                self._record_fallback("single_question")
                return {
                    qid: sequential_fn(question, criteria_by_qid.get(qid))
                    for qid, question in encoded_questions
                }

            partitioned = self._partition_groups(encoded_questions)
            computed: dict[str, dict[str, Any]] = {}
            for group, singleton_reason in partitioned:
                if len(group) == 1:
                    self._record_fallback(singleton_reason or "unmatched_prefix_group")
                    qid, question = group[0]
                    computed[qid] = self._run_fallback_single(
                        question, criteria_by_qid.get(qid), sequential_fn
                    )
                    continue

                prefix_len = int(group[0][1].state_prefix_len)
                sub_chunks = self._split_group_for_memory_budget(group, prefix_len)
                for sub_group, chunk_reason in sub_chunks:
                    if len(sub_group) == 1:
                        self._record_fallback(chunk_reason or "eager_memory_budget_exceeded")
                        qid, question = sub_group[0]
                        computed[qid] = self._run_fallback_single(
                            question, criteria_by_qid.get(qid), sequential_fn
                        )
                        continue

                    fallback_reason: str | None = None
                    try:
                        group_answers = self._run_group(sub_group, criteria_by_qid)
                        computed.update(group_answers)
                        self.stats.fast_path_calls += 1
                        self.stats.fast_path_questions += len(sub_group)
                    except _BlockBidirectionalIneligibleError as exc:
                        if self.model is not None:
                            clear_fusion_caches(self.model)
                        fallback_reason = exc.reason
                    except ValueError:
                        if self.model is not None:
                            clear_fusion_caches(self.model)
                        raise
                    except Exception as exc:
                        if self.model is not None:
                            clear_fusion_caches(self.model)
                        if is_unrecoverable_device_error(exc):
                            if isinstance(exc, UnrecoverableDeviceError):
                                raise
                            raise UnrecoverableDeviceError(str(exc)) from exc
                        logger.warning(
                            "Block-bidirectional multi-question path fell back to sequential: %s",
                            type(exc).__name__,
                        )
                        fallback_reason = "oom" if _is_oom_error(exc) else "runtime_error"

                    if fallback_reason is not None:
                        if fallback_reason == "oom":
                            gc.collect()
                            _safe_cuda_empty_cache(self._graph_device or self._runtime_device)
                        self._record_fallback(fallback_reason)
                        for qid, question in sub_group:
                            computed[qid] = self._run_fallback_single(
                                question, criteria_by_qid.get(qid), sequential_fn
                            )

            return {qid: computed[qid] for qid, _ in encoded_questions}
