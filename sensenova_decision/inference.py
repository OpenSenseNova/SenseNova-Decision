"""Load the fixed Decision-4B architecture and reuse it across requests."""

import json
from contextlib import contextmanager
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoProcessor
from transformers.initialization import no_init_weights

from . import InferenceMemoryError
from .structured import MODEL, format_response
from .model import DecisionModel
from .processing import DecisionProcessor


def _processor_path(folder, override):
    if override is not None:
        path = Path(override).expanduser()
        if not (path / "tokenizer.json").is_file():
            raise FileNotFoundError(f"Missing tokenizer.json in {path}")
        return path
    for path in (folder / "native", folder):
        if (path / "tokenizer.json").is_file():
            return path
    return snapshot_download(
        "Qwen/Qwen3.5-4B",
        revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        allow_patterns=[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
        ],
    )


def _device(value):
    if value == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(value)
    if device.type not in ("cuda", "mps", "cpu"):
        raise ValueError("Choose auto, cuda, mps or cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable on this machine")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable on this machine")
    return device


@contextmanager
def _memory_hint(*, loading):
    try:
        yield
    except (RuntimeError, MemoryError) as exc:
        if not isinstance(exc, (MemoryError, torch.OutOfMemoryError)) and not any(
            term in str(exc).lower() for term in ("out of memory", "can't allocate memory", "cannot allocate memory")
        ):
            raise
        if loading:
            hint = (
                "Out of memory while loading model weights. Free memory or use a device with more memory. "
                "Reducing SENSENOVA_DECISION_MAX_CTX does not reduce weight memory."
            )
        else:
            hint = (
                "Out of memory during inference. Shorten the input or reduce the media size. "
                "Lower SENSENOVA_DECISION_MAX_CTX before loading the model to reject oversized requests earlier."
            )
        raise InferenceMemoryError(hint) from exc


class Predictor:
    def __init__(self, model, processor):
        self.model = model
        self.processor = processor

    @torch.inference_mode()
    @_memory_hint(loading=False)
    def predict(self, payload: dict) -> dict:
        """Return one structured answer per question, preserving the input order."""
        if not isinstance(payload, dict):
            raise TypeError("Expected a JSON object with state and questions")
        answers = {}
        tokens = 0
        for qid, question in self.processor.encode(payload):
            tokens += question.inputs["input_ids"].numel()
            answers[qid] = self.model(question, payload["questions"][qid].get("criteria"))
        result = {
            "model": MODEL,
            "answers": answers,
            "usage": {"input_tokens": tokens, "output_tokens": 0},
        }
        return format_response(payload, result)


@_memory_hint(loading=True)
def load_model(model_path, device="auto", processor_path=None) -> Predictor:
    """Load a local model.safetensors file or a directory containing it."""
    path = Path(model_path).expanduser()
    if path.is_dir():
        path /= "model.safetensors"
    if not path.is_file() or path.suffix != ".safetensors":
        raise FileNotFoundError(f"Expected a local .safetensors file at {path}")
    device = _device(device)
    config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    backbone, head = config["backbone"], config["head"]
    processor = AutoProcessor.from_pretrained(
        _processor_path(path.parent, processor_path), local_files_only=True, trust_remote_code=False
    )
    encoder = DecisionProcessor(processor, backbone, config["codes"], config["settings"], head)

    with no_init_weights():
        model = DecisionModel(backbone, head)
    # Map the checkpoint directly. Avoid allocating a second full set of parameters.
    weights = load_file(str(path), device="cpu")
    if not all(key.startswith("model.") for key in weights):
        raise ValueError("Expected SenseNova-Decision model weights")
    model.load_state_dict({k.removeprefix("model."): v for k, v in weights.items()}, strict=True, assign=True)
    del weights
    return Predictor(model.to(device=device, dtype=torch.bfloat16).eval(), encoder)
