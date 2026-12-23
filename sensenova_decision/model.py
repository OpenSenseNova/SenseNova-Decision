"""SenseNova-Decision-4B forward pass and structured readouts."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3_5Config, Qwen3_5Model

from .processing import EncodedQuestion


class ScalarHead(nn.Module):
    """Read one coordinate per marker or a joint quality score across markers."""

    def __init__(self, hidden_size, width, slots=1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.in_proj = nn.Linear(hidden_size * slots, width)
        self.out_proj = nn.Linear(width, 1)

    def forward(self, states):
        features = self.norm(states).reshape(-1, self.in_proj.in_features)
        return self.out_proj(F.silu(self.in_proj(features))).squeeze(-1)


def _rating_stats(probabilities, mode):
    """Compute the expected level and concentration around the modal level."""
    levels = [(int(key), weight) for key, weight in probabilities.items()]
    center = int(mode)
    n = len(levels)
    mean = math.fsum(level * weight for level, weight in levels)
    if n == 1:
        return mean, 1.0

    distance = math.fsum(weight * abs(level - center) for level, weight in levels)
    midpoint = (n - 1) / 2
    uniform = math.fsum(abs(level - midpoint) for level in range(n)) / n
    return mean, max(0.0, 1 - distance / uniform)


def _classification(kind, keys, logits, criteria):
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite classification logits")
    weights = logits.float().softmax(dim=-1).tolist()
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
        "confidence": confidence,
        "legend": criteria if isinstance(criteria, dict) else dict(zip(keys, criteria, strict=True)),
    }


def _localization(values, quality, duration):
    if not torch.isfinite(values).all() or not math.isfinite(quality):
        raise ValueError("Non-finite localization prediction")
    if duration is None:
        x1, y1, x2, y2 = values.tolist()
        return {
            "type": "bbox",
            "image": 0,
            "coordinate_format": "normalized_xyxy",
            "bbox": {"x1": min(x1, x2), "y1": min(y1, y2), "x2": max(x1, x2), "y2": max(y1, y2)},
            "confidence": quality,
            "confidence_type": "predicted_iou",
        }
    segment = values.sort().values
    return {
        "type": "temporal_grounding",
        "video": 0,
        "unit": "seconds",
        "duration": duration,
        "segment": (segment * duration).tolist(),
        "normalized_segment": segment.tolist(),
        "confidence": quality,
        "confidence_type": "predicted_temporal_iou",
    }


class DecisionModel(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        config = Qwen3_5Config.from_dict(backbone)
        config._attn_implementation = "sdpa"
        # Each question is a complete sequence. Transformers applies this flag
        # to text SDPA. DeltaNet retains its recurrent, causal update.
        config.text_config.is_causal = False
        self.model = Qwen3_5Model(config)

        size = config.text_config.hidden_size
        self.lm_head = nn.Linear(size, head["num_classes"], bias=False)
        bbox, time = head["bbox"], head["temporal"]
        self.bbox_head = ScalarHead(size, bbox["intermediate_size"])
        self.temporal_head = ScalarHead(size, time["intermediate_size"])
        self.bbox_confidence_head = ScalarHead(size, bbox["confidence_size"], 4)
        self.temporal_confidence_head = ScalarHead(size, time["confidence_size"], 2)

    def forward(self, question: EncodedQuestion, criteria=None):
        device = self.lm_head.weight.device
        inputs = {key: value.to(device) for key, value in question.inputs.items()}
        self.model.rope_deltas = None
        hidden = self.model(**inputs, use_cache=False, return_dict=True).last_hidden_state[0]
        if not question.positions:
            logits = self.lm_head(hidden[-1])[: len(question.keys)]
            return _classification(question.kind, question.keys, logits, criteria)

        states = hidden[question.positions]
        if question.kind == "bbox":
            values = self.bbox_head(states).sigmoid().float()
            quality = self.bbox_confidence_head(states)
        else:
            values = self.temporal_head(states).float().sigmoid()
            quality = self.temporal_confidence_head(states)
        return _localization(values, quality.float().sigmoid().item(), question.duration)
