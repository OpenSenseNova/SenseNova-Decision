"""Run SenseNova-Decision-4B using the released Safetensors weights."""

__all__ = [
    "CoarseToFineConfig",
    "ContextLengthError",
    "CropWindow",
    "DEFAULT_IMAGE_MAX_PIXELS",
    "DeviceUnavailableError",
    "HIGHRES_IMAGE_MAX_PIXELS",
    "InferenceMemoryError",
    "InputValidationError",
    "UnrecoverableDeviceError",
    "is_unrecoverable_device_error",
    "load_model",
]


class InferenceMemoryError(RuntimeError):
    """Memory exhaustion when loading or running the PyTorch model."""


class DeviceUnavailableError(RuntimeError):
    """Requested inference accelerator (such as CUDA or MPS) is unavailable on this host."""


class InputValidationError(ValueError):
    """Client request schema, route, profile, or media validation error (maps to HTTP 400)."""


class ContextLengthError(InputValidationError):
    """Encoded prompt and media exceed the active context window limit."""


class UnrecoverableDeviceError(RuntimeError):
    """Sticky accelerator context fault requiring worker restart (switches service to HTTP 503)."""


_STICKY_CUDA_FAULT_PATTERNS = (
    "device-side assert triggered",
    "illegal memory access",
    "illegal instruction",
    "unspecified launch failure",
    "misaligned address",
    "hardware stack error",
    "warp illegal address",
    "uncorrectable ecc",
    "ecc uncorrected",
    "driver shutting down",
)


def is_unrecoverable_device_error(exc: BaseException) -> bool:
    """Return True when ``exc`` indicates a poisoned GPU context that cannot safely serve further requests."""
    if isinstance(exc, UnrecoverableDeviceError):
        return True
    if isinstance(exc, InferenceMemoryError) or type(exc).__name__ == "OutOfMemoryError":
        return False
    text = str(exc).lower()
    if "out of memory" in text:
        return False
    if "cuda" in text or "cublas" in text or "cudnn" in text or "nccl" in text or "device-side assert" in text:
        return any(pat in text for pat in _STICKY_CUDA_FAULT_PATTERNS)
    return False


def load_model(
    model_path,
    device="auto",
    processor_path=None,
    *,
    profile="raw",
    fast_kernels=True,
    cuda_graph=None,
    configured_cuda_graph=None,
    block_bidirectional="auto",
    configured_block_bidirectional=None,
    quantization="none",
    configured_quantization=None,
    defer_warmup=False,
    base_model="SenseNova-Decision",
    enable_profile_routes=False,
    allow_request_profile=False,
    config_path=None,
    settings_overrides=None,
    calibrator=None,
    image_max_pixels=None,
    coarse_to_fine=None,
    max_forward_passes=None,
):
    """Load local weights. Import the PyTorch runtime only for inference."""
    from .inference import load_model as load

    return load(
        model_path,
        device,
        processor_path,
        profile=profile,
        fast_kernels=fast_kernels,
        cuda_graph=cuda_graph,
        configured_cuda_graph=configured_cuda_graph,
        block_bidirectional=block_bidirectional,
        configured_block_bidirectional=configured_block_bidirectional,
        quantization=quantization,
        configured_quantization=configured_quantization,
        defer_warmup=defer_warmup,
        base_model=base_model,
        enable_profile_routes=enable_profile_routes,
        allow_request_profile=allow_request_profile,
        config_path=config_path,
        settings_overrides=settings_overrides,
        calibrator=calibrator,
        image_max_pixels=image_max_pixels,
        coarse_to_fine=coarse_to_fine,
        max_forward_passes=max_forward_passes,
    )


from .coarse_to_fine import (  # noqa: E402
    CoarseToFineConfig,
    CropWindow,
    DEFAULT_IMAGE_MAX_PIXELS,
    HIGHRES_IMAGE_MAX_PIXELS,
)
