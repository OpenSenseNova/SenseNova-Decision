"""SenseNova-Decision-4B forward pass and structured readouts."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3_5Config, Qwen3_5Model

from .calibration import rating_stats as _rating_stats
from .fast_runtime.constants import iter_module_tree_owners, resolve_attention_config_flags
from .fast_runtime.fused_ops import sync_fast_prefill
from .fast_runtime.precision import (
    _autocast_disabled_ctx,
    _is_low_precision_float_dtype,
    cast_backbone_preserving_fp32_norm,
    enforce_fp32_heads,
    fp32_lm_head_logits,
    install_fp32_final_norm,
    safe_decision_model_to,
)
from .processing import EncodedQuestion


class ScalarHead(nn.Module):
    """Read one coordinate per marker or a joint quality score across markers."""

    def __init__(self, hidden_size, width, slots=1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.in_proj = nn.Linear(hidden_size * slots, width)
        self.out_proj = nn.Linear(width, 1)

    def forward(self, states):
        with _autocast_disabled_ctx(states):
            states_f = states.float()
            features = self.norm(states_f).reshape(-1, self.in_proj.in_features)
            return self.out_proj(F.silu(self.in_proj(features))).squeeze(-1)


def _classification(kind, keys, logits, criteria):
    with _autocast_disabled_ctx(logits):
        logits_f = logits.float()
        probs_f = logits_f.softmax(dim=-1)
    n_keys = len(keys)
    combined = torch.cat((logits_f[:n_keys], probs_f[:n_keys]), dim=-1).tolist()
    if not all(math.isfinite(v) for v in combined[:n_keys]):
        raise ValueError("Non-finite classification logits")
    weights = combined[n_keys:]
    probabilities = dict(zip(keys, weights, strict=True))
    if kind == "noul":
        return {"type": kind, "noul": probabilities["true"]}

    # Insertion order resolves ties in favor of the first listed option.
    mode = max(probabilities, key=probabilities.get)
    if kind == "choice":
        n = len(keys)
        confidence = 1.0 if n == 1 else max(0.0, (n * probabilities[mode] - 1) / (n - 1))
        return {"type": kind, "choice": mode, "probabilities": probabilities, "confidence": confidence}

    score, confidence = _rating_stats(probabilities, mode)
    return {
        "type": kind,
        "score": score,
        "probabilities": probabilities,
        "legend": criteria if isinstance(criteria, dict) else dict(zip(keys, criteria, strict=True)),
        "confidence": confidence,
    }


def _localization(values, quality, duration):
    if torch.is_tensor(quality):
        combined = torch.cat((values.float().reshape(-1), quality.float().reshape(1)), dim=0).tolist()
        coords = combined[:-1]
        quality_val = combined[-1]
    else:
        coords = values.float().tolist()
        quality_val = float(quality)
    if not all(math.isfinite(v) for v in coords) or not math.isfinite(quality_val):
        raise ValueError("Non-finite localization prediction")
    if duration is None:
        x1, y1, x2, y2 = coords
        return {
            "type": "bbox",
            "image": 0,
            "coordinate_format": "normalized_xyxy",
            "bbox": {"x1": min(x1, x2), "y1": min(y1, y2), "x2": max(x1, x2), "y2": max(y1, y2)},
            "confidence": quality_val,
            "confidence_type": "predicted_iou",
        }
    lo, hi = sorted(coords)
    return {
        "type": "temporal_grounding",
        "video": 0,
        "unit": "seconds",
        "duration": duration,
        "segment": [lo * duration, hi * duration],
        "normalized_segment": [lo, hi],
        "confidence": quality_val,
        "confidence_type": "predicted_temporal_iou",
    }


class DecisionModel(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self._in_managed_cast = False
        root_dict = backbone if isinstance(backbone, dict) else {}
        raw_text = root_dict.get("text_config")
        if raw_text is not None and not isinstance(raw_text, dict):
            raise ValueError("backbone.text_config must be a mapping")
        text_dict = raw_text if isinstance(raw_text, dict) else {}
        attn_flags = resolve_attention_config_flags(root_dict, text_dict, prefix="backbone")
        config = Qwen3_5Config.from_dict(backbone)
        config._attn_implementation = "sdpa"
        # Native SenseNova-Decision-4B uses 24 causal Gated DeltaNet layers and
        # 8 bidirectional Full-Attention layers (text_config.is_causal=False).
        if attn_flags["root_has_causal"]:
            config.is_causal = attn_flags["is_causal"]
        config.text_config.is_causal = attn_flags["is_causal"]
        config.text_config.use_cache = False
        if attn_flags["root_has_bb"]:
            config.block_bidirectional_prefix = attn_flags["root_bb"]
        if attn_flags["text_has_bb"]:
            config.text_config.block_bidirectional_prefix = attn_flags["text_bb"]
        if attn_flags["root_mode"] is not None:
            config.attention_mode = attn_flags["root_mode"]
        if attn_flags["text_mode"] is not None:
            config.text_config.attention_mode = attn_flags["text_mode"]
        self.model = Qwen3_5Model(config)
        install_fp32_final_norm(self.model.language_model)

        size = config.text_config.hidden_size
        self.lm_head = nn.Linear(size, head["num_classes"], bias=False)
        bbox, time = head["bbox"], head["temporal"]
        self.bbox_head = ScalarHead(size, bbox["intermediate_size"])
        self.temporal_head = ScalarHead(size, time["intermediate_size"])
        self.bbox_confidence_head = ScalarHead(size, bbox["confidence_size"], 4)
        self.temporal_confidence_head = ScalarHead(size, time["confidence_size"], 2)
        self._graph_runner = None
        self._block_bidir_runner = None
        enforce_fp32_heads(self, include_lm_head=True, verify=False)

    def _notify_lifecycle_change(self) -> None:
        sync_fast_prefill(self)
        if (
            getattr(self, "_quantization_active", False)
            or getattr(getattr(self, "model", None), "_quantization_active", False)
            or bool(iter_module_tree_owners(self, "_sensenova_quant_owner_ref"))
        ):
            from .fast_runtime.quantization.fusion import clear_fusion_caches

            clear_fusion_caches(self)
        seen_runners: set[int] = set()
        candidates = []
        for attr in ("_graph_runner", "_block_bidir_runner"):
            direct_runner = getattr(self, attr, None)
            if direct_runner is not None:
                candidates.append(direct_runner)
        candidates.extend(iter_module_tree_owners(self, "_sensenova_graph_runner_ref"))
        candidates.extend(iter_module_tree_owners(self, "_sensenova_block_bidir_runner_ref"))
        for runner in candidates:
            rid = id(runner)
            if rid in seen_runners:
                continue
            seen_runners.add(rid)
            if callable(getattr(runner, "reset", None)):
                runner.reset()

    def train(self, mode: bool = True):
        result = super().train(mode)
        if hasattr(self, "model"):
            self._notify_lifecycle_change()
        return result

    def _run_managed_cast(self, op):
        self._in_managed_cast = True
        try:
            return op()
        finally:
            self._in_managed_cast = False

    def _apply(self, fn, recurse=True):
        if getattr(self, "_in_managed_cast", False):
            return super()._apply(fn, recurse=recurse)

        def _op():
            result = super(DecisionModel, self)._apply(fn, recurse=recurse)
            if (
                hasattr(self, "model")
                and hasattr(self, "lm_head")
                and hasattr(self, "temporal_confidence_head")
            ):
                target_dev = self.lm_head.weight.device
                install_fp32_final_norm(self.model.language_model, device=target_dev)
                enforce_fp32_heads(self, device=target_dev, include_lm_head=True, verify=False)
                self._notify_lifecycle_change()
            return result

        return self._run_managed_cast(_op)

    def to(self, *args, **kwargs):
        def _op():
            safe_decision_model_to(self, self.model, super(DecisionModel, self).to, *args, **kwargs)
            self._notify_lifecycle_change()
            return self

        return self._run_managed_cast(_op)

    def bfloat16(self):
        def _op():
            cast_backbone_preserving_fp32_norm(self.model, self.model.bfloat16)
            enforce_fp32_heads(self, include_lm_head=True, verify=True)
            self._notify_lifecycle_change()
            return self

        return self._run_managed_cast(_op)

    def half(self):
        def _op():
            cast_backbone_preserving_fp32_norm(self.model, self.model.half)
            enforce_fp32_heads(self, include_lm_head=True, verify=True)
            self._notify_lifecycle_change()
            return self

        return self._run_managed_cast(_op)

    def type(self, dst_type):
        def _op():
            if _is_low_precision_float_dtype(dst_type):
                cast_backbone_preserving_fp32_norm(self.model, lambda: self.model.type(dst_type))
            else:
                super(DecisionModel, self).type(dst_type)
                install_fp32_final_norm(self.model.language_model)
            enforce_fp32_heads(self, include_lm_head=True, verify=True)
            self._notify_lifecycle_change()
            return self

        return self._run_managed_cast(_op)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        enforce_fp32_heads(self, include_lm_head=True, verify=False)
        install_fp32_final_norm(self.model.language_model)
        self._notify_lifecycle_change()
        return result

    def decode_classification_logits(self, question: EncodedQuestion, logits, criteria=None):
        """Decode precomputed FP32 classification logits for a single question."""
        return _classification(question.kind, question.keys, logits[: len(question.keys)], criteria)

    def decode_readout_states(self, question: EncodedQuestion, readout_states, criteria=None):
        """Decode normalized readout hidden states into classification or localization output."""
        if not question.positions:
            state = readout_states[0] if readout_states.ndim == 2 else readout_states
            logits = fp32_lm_head_logits(state, self.lm_head)[: len(question.keys)]
            return self.decode_classification_logits(question, logits, criteria)
        states = readout_states.float()
        with _autocast_disabled_ctx(states):
            if question.kind == "bbox":
                values = self.bbox_head(states).float().sigmoid()
                quality = self.bbox_confidence_head(states).float().sigmoid()
            else:
                values = self.temporal_head(states).float().sigmoid()
                quality = self.temporal_confidence_head(states).float().sigmoid()
        return _localization(values, quality, question.duration)

    def forward(self, question: EncodedQuestion, criteria=None):
        device = self.lm_head.weight.device
        inputs = {key: value.to(device) for key, value in question.inputs.items()}

        runner = getattr(self, "_graph_runner", None)
        if runner is not None and runner.stats.enabled:
            readout = runner.forward_readout(inputs, question.positions or None)
            return self.decode_readout_states(question, readout, criteria)

        self.model.rope_deltas = None
        hidden = self.model(**inputs, use_cache=False, return_dict=True).last_hidden_state[0]
        if not question.positions:
            return self.decode_readout_states(question, hidden[-1], criteria)
        return self.decode_readout_states(question, hidden[question.positions], criteria)
