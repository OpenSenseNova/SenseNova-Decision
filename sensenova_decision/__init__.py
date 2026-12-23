"""Run SenseNova-Decision-4B using the released Safetensors weights."""

__all__ = ["InferenceMemoryError", "load_model"]


class InferenceMemoryError(RuntimeError):
    """Memory exhaustion when loading or running the PyTorch model."""


def load_model(model_path, device="auto", processor_path=None):
    """Load local weights. Import the PyTorch runtime only for inference."""
    from .inference import load_model as load

    return load(model_path, device, processor_path)
