"""FP32 readout precision protection for classification, localization, and final normalization."""

from __future__ import annotations

from contextlib import nullcontext
import types
from typing import Any, Callable

from .constants import PROTECTED_AUX_HEAD_NAMES

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

_WRAPPER_ATTRS: tuple[str, ...] = (
    "model",
    "module",
    "backbone",
    "native",
    "predictor",
    "language_model",
)


def _autocast_disabled_ctx(tensor: Any):
    if torch is None or not hasattr(torch, "amp") or not hasattr(tensor, "device"):
        return nullcontext()
    dev_type = getattr(tensor.device, "type", "cpu")
    if dev_type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=dev_type, enabled=False)
    return nullcontext()


def qwen35_rmsnorm_fp32(x: Any, weight: Any, eps: float = 1e-6, *, keep_fp32: bool = False) -> Any:
    """Compute ``(1 + weight)`` RMSNorm in ``torch.float32``, optionally keeping FP32 output."""
    if torch is None:
        raise RuntimeError("PyTorch is required for qwen35_rmsnorm_fp32")
    orig_dtype = x.dtype
    with _autocast_disabled_ctx(x):
        x_f = x.float()
        inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        out = (x_f * inv) * (1.0 + weight.float())
    return out if keep_fp32 else out.to(dtype=orig_dtype)


def fp32_lm_head_logits(hidden_state: Any, lm_head: Any) -> Any:
    """Project final readout state through ``lm_head`` in ``torch.float32`` with autocast disabled."""
    if torch is None:
        raise RuntimeError("PyTorch is required for fp32_lm_head_logits")
    with _autocast_disabled_ctx(hidden_state):
        h_fp32 = hidden_state.float()
        weight = getattr(lm_head, "weight", None)
        if weight is not None and F is not None:
            bias = getattr(lm_head, "bias", None)
            w_fp32 = weight if weight.dtype == torch.float32 else weight.float()
            b_fp32 = None if bias is None else (bias if bias.dtype == torch.float32 else bias.float())
            return F.linear(h_fp32, w_fp32, b_fp32)
        return lm_head(h_fp32).float()


def is_qwen35_one_plus_w_rmsnorm(module: Any) -> bool:
    """Return True only for ``Qwen3_5RMSNorm`` (``1 + weight``), excluding gated norms and ``LayerNorm``."""
    if module is None:
        return False
    cls_name = type(module).__name__
    if "Gated" in cls_name or "LayerNorm" in cls_name:
        return False
    if hasattr(module, "variance_epsilon"):
        return False
    if getattr(module, "_is_qwen35_one_plus_w_rmsnorm", False):
        return getattr(module, "weight", None) is not None and isinstance(
            getattr(module, "eps", None), (int, float)
        )
    if cls_name != "Qwen3_5RMSNorm":
        return False
    return getattr(module, "weight", None) is not None and isinstance(
        getattr(module, "eps", None), (int, float)
    )


def _locate_final_norm(backbone_or_lm: Any) -> Any:
    if backbone_or_lm is None:
        return None
    lm = getattr(backbone_or_lm, "language_model", backbone_or_lm)
    norm = getattr(lm, "norm", None)
    if norm is not None and is_qwen35_one_plus_w_rmsnorm(norm):
        return norm
    return None


def install_fp32_final_norm(language_model: Any, *, device: Any = None) -> bool:
    """Keep ``language_model.norm`` parameters and output in ``torch.float32``."""
    final_norm = _locate_final_norm(language_model)
    if final_norm is None:
        return False
    if torch is not None:
        if device is not None:
            final_norm.to(device=device, dtype=torch.float32)
        else:
            final_norm.to(dtype=torch.float32)
    if not hasattr(final_norm, "_sensenova_orig_final_norm_forward"):
        final_norm._sensenova_orig_final_norm_forward = final_norm.forward

    def _fp32_final_norm_forward(self_norm: Any, x: Any) -> Any:
        return qwen35_rmsnorm_fp32(x, self_norm.weight, float(self_norm.eps), keep_fp32=True)

    _fp32_final_norm_forward._sensenova_managed_forward = True
    final_norm.forward = types.MethodType(_fp32_final_norm_forward, final_norm)
    final_norm._sensenova_keep_fp32_output = True
    return True


def uninstall_fp32_final_norm(language_model: Any) -> bool:
    """Restore the original ``language_model.norm.forward`` method."""
    final_norm = getattr(language_model, "norm", None)
    if final_norm is not None and hasattr(final_norm, "_sensenova_orig_final_norm_forward"):
        final_norm.forward = final_norm._sensenova_orig_final_norm_forward
        delattr(final_norm, "_sensenova_orig_final_norm_forward")
        if hasattr(final_norm, "_sensenova_keep_fp32_output"):
            delattr(final_norm, "_sensenova_keep_fp32_output")
        return True
    return False


def _snapshot_final_norm_fp32(backbone_model: Any) -> tuple[Any, dict[str, Any]]:
    final_norm = _locate_final_norm(backbone_model)
    if final_norm is None or torch is None:
        return None, {}
    saved: dict[str, Any] = {}
    if hasattr(final_norm, "named_parameters"):
        for name, param in final_norm.named_parameters(recurse=False):
            if _is_floating_tensor(param):
                saved[name] = param.detach().to(dtype=torch.float32).clone()
    elif getattr(final_norm, "weight", None) is not None and _is_floating_tensor(final_norm.weight):
        saved["weight"] = final_norm.weight.detach().to(dtype=torch.float32).clone()
    return final_norm, saved


def _restore_final_norm_fp32(final_norm: Any, saved: dict[str, Any], *, device: Any = None) -> None:
    if final_norm is None or torch is None:
        return
    target_device = device
    if target_device is None and getattr(final_norm, "weight", None) is not None:
        target_device = getattr(final_norm.weight, "device", None)
    if target_device is not None:
        final_norm.to(device=target_device, dtype=torch.float32)
    else:
        final_norm.to(dtype=torch.float32)
    for name, tensor_fp32 in saved.items():
        current = getattr(final_norm, name, None)
        if current is not None and hasattr(current, "data"):
            dev = target_device if target_device is not None else getattr(current, "device", None)
            restored = tensor_fp32.to(device=dev, dtype=torch.float32) if dev is not None else tensor_fp32
            current.data = restored


def cast_backbone_preserving_fp32_norm(
    backbone_model: Any,
    cast_fn: Callable[[], Any],
    *,
    device: Any = None,
) -> None:
    """Execute ``cast_fn`` on ``backbone_model`` without truncating ``final_norm`` FP32 weights."""
    final_norm, saved_norm = _snapshot_final_norm_fp32(backbone_model)
    cast_fn()
    _restore_final_norm_fp32(final_norm, saved_norm, device=device)
    lm = getattr(backbone_model, "language_model", backbone_model)
    install_fp32_final_norm(lm, device=device)


def _is_floating_tensor(obj: Any) -> bool:
    if not (hasattr(obj, "dtype") and hasattr(obj, "to")):
        return False
    fn = getattr(obj, "is_floating_point", None)
    if callable(fn):
        return bool(fn())
    dt = str(obj.dtype).lower()
    return "float" in dt or "bfloat" in dt


def _cast_floating_tree_to_fp32(obj: Any, target_fp32: Any) -> Any:
    if _is_floating_tensor(obj):
        return obj if str(obj.dtype) == "torch.float32" else obj.to(dtype=target_fp32)
    if isinstance(obj, tuple):
        return tuple(_cast_floating_tree_to_fp32(v, target_fp32) for v in obj)
    if isinstance(obj, list):
        return [_cast_floating_tree_to_fp32(v, target_fp32) for v in obj]
    if isinstance(obj, dict):
        return {k: _cast_floating_tree_to_fp32(v, target_fp32) for k, v in obj.items()}
    return obj


def discover_auxiliary_heads(
    root_model: Any,
    *,
    include_lm_head: bool = True,
) -> list[tuple[str, Any]]:
    """Recursively discover auxiliary heads (``ScalarHead``, ``bbox_*``, ``temporal_*``, and optional ``lm_head``)."""
    target_names = set(PROTECTED_AUX_HEAD_NAMES)
    if include_lm_head:
        target_names.add("lm_head")

    found: list[tuple[str, Any]] = []
    seen_heads: set[int] = set()
    visited: set[int] = set()

    def _is_scalar_head(obj: Any) -> bool:
        return obj is not None and type(obj).__name__ == "ScalarHead"

    def _record(qual: str, mod: Any) -> None:
        if mod is not None and id(mod) not in seen_heads:
            seen_heads.add(id(mod))
            found.append((qual, mod))

    def _visit(prefix: str, obj: Any, depth: int) -> None:
        if obj is None or depth > 12 or id(obj) in visited:
            return
        visited.add(id(obj))

        if hasattr(obj, "named_modules"):
            for sub_name, sub_mod in obj.named_modules():
                if not sub_name:
                    continue
                leaf = sub_name.rsplit(".", 1)[-1]
                qual = f"{prefix}.{sub_name}" if prefix else sub_name
                if leaf in target_names or _is_scalar_head(sub_mod):
                    _record(qual, sub_mod)

        for attr in target_names:
            cand = getattr(obj, attr, None)
            if cand is not None:
                qual = f"{prefix}.{attr}" if prefix else attr
                _record(qual, cand)

        for name, val in list(getattr(obj, "__dict__", {}).items()):
            if _is_scalar_head(val):
                qual = f"{prefix}.{name}" if prefix else name
                _record(qual, val)
            elif isinstance(val, dict):
                for k, item in val.items():
                    if k in target_names or _is_scalar_head(item):
                        qual = f"{prefix}.{name}[{k!r}]" if prefix else f"{name}[{k!r}]"
                        _record(qual, item)
            elif isinstance(val, (list, tuple)):
                for idx, item in enumerate(val):
                    if _is_scalar_head(item):
                        qual = f"{prefix}.{name}[{idx}]" if prefix else f"{name}[{idx}]"
                        _record(qual, item)

        for wrap in _WRAPPER_ATTRS:
            inner = getattr(obj, wrap, None)
            if inner is not None and inner is not obj:
                qual = f"{prefix}.{wrap}" if prefix else wrap
                _visit(qual, inner, depth + 1)

    _visit("", root_model, 0)
    return found


def _is_low_precision_float_dtype(dtype: Any) -> bool:
    if dtype is None:
        return False
    dt_str = str(dtype).lower()
    if dt_str in ("torch.float32", "float32", "torch.float64", "float64"):
        return False
    is_fp = getattr(dtype, "is_floating_point", None)
    if isinstance(is_fp, bool):
        return is_fp
    return any(tok in dt_str for tok in ("bfloat16", "float16", "half", "float8"))


def _parse_to_args(*args: Any, **kwargs: Any) -> tuple[Any, Any, bool, Any]:
    if torch is not None and hasattr(getattr(torch, "_C", None), "_nn") and hasattr(
        torch._C._nn, "_parse_to"
    ):
        return torch._C._nn._parse_to(*args, **kwargs)
    device = kwargs.get("device")
    dtype = kwargs.get("dtype")
    non_blocking = bool(kwargs.get("non_blocking", False))
    memory_format = kwargs.get("memory_format")
    for arg in args:
        if isinstance(arg, bool):
            non_blocking = arg
        elif hasattr(arg, "dtype") and hasattr(arg, "device"):
            device = arg.device
            dtype = arg.dtype
        elif isinstance(arg, str) and ("float" in arg or "bfloat" in arg or "half" in arg):
            dtype = arg
        elif hasattr(arg, "is_floating_point") and isinstance(getattr(arg, "is_floating_point"), bool):
            dtype = arg
        else:
            device = arg
    return device, dtype, non_blocking, memory_format


def safe_decision_model_to(
    root_model: Any,
    backbone_model: Any,
    super_to_fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Move or cast ``root_model`` while preserving FP32 parameters on heads and ``final_norm``."""
    device, dtype, non_blocking, memory_format = _parse_to_args(*args, **kwargs)
    target_fp32 = getattr(torch, "float32", "torch.float32")
    if _is_low_precision_float_dtype(dtype) and backbone_model is not None:
        cast_backbone_preserving_fp32_norm(
            backbone_model,
            lambda: backbone_model.to(*args, **kwargs),
            device=device,
        )
        for _, head in discover_auxiliary_heads(root_model, include_lm_head=True):
            move_kwargs: dict[str, Any] = {"dtype": target_fp32}
            if device is not None:
                move_kwargs["device"] = device
            if non_blocking:
                move_kwargs["non_blocking"] = True
            if memory_format is not None:
                move_kwargs["memory_format"] = memory_format
            try:
                head.to(**move_kwargs)
            except TypeError:
                head.to(device=device, dtype=target_fp32)
    else:
        super_to_fn(*args, **kwargs)
        lm = getattr(backbone_model, "language_model", None)
        if lm is not None:
            install_fp32_final_norm(lm, device=device)

    enforce_fp32_heads(root_model, include_lm_head=True, verify=True)
    return root_model


def _module_float_dtype_summary(module: Any) -> str:
    params = list(module.parameters()) if hasattr(module, "parameters") else []
    buffers = list(module.buffers()) if hasattr(module, "buffers") else []
    if not params and getattr(module, "weight", None) is not None:
        params = [module.weight]
    float_tensors = [t for t in (params + buffers) if _is_floating_tensor(t)]
    if not float_tensors:
        return "torch.float32"
    dtypes = sorted({str(t.dtype) for t in float_tensors})
    return dtypes[0] if len(dtypes) == 1 else ",".join(dtypes)


def enforce_fp32_heads(
    root_model: Any,
    *,
    device: Any = None,
    include_lm_head: bool = True,
    verify: bool = True,
) -> dict[str, str]:
    """Keep all auxiliary heads (and optional ``lm_head``) in ``torch.float32`` with idempotent pre-hooks."""
    target_fp32 = getattr(torch, "float32", "torch.float32")

    def _pre_hook_with_kwargs(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
        return (
            _cast_floating_tree_to_fp32(args, target_fp32),
            _cast_floating_tree_to_fp32(kwargs, target_fp32),
        )

    def _pre_hook_pos_only(_mod: Any, inputs: tuple[Any, ...]):
        return _cast_floating_tree_to_fp32(inputs, target_fp32)

    receipt: dict[str, str] = {}
    for qual_name, head in discover_auxiliary_heads(root_model, include_lm_head=include_lm_head):
        if device is not None:
            head.to(device=device, dtype=target_fp32)
        else:
            head.to(dtype=target_fp32)

        if hasattr(head, "register_forward_pre_hook") and not getattr(
            head, "_sensenova_fp32_hook_installed", False
        ):
            try:
                head.register_forward_pre_hook(_pre_hook_with_kwargs, with_kwargs=True)
            except TypeError:
                head.register_forward_pre_hook(_pre_hook_pos_only)
            setattr(head, "_sensenova_fp32_hook_installed", True)

        dtype_str = _module_float_dtype_summary(head)
        receipt[qual_name] = dtype_str
        if verify and dtype_str != "torch.float32":
            raise RuntimeError(
                f"Expected torch.float32 parameters and buffers on {qual_name}, found {dtype_str}"
            )

    backbone = getattr(root_model, "model", root_model)
    final_norm = _locate_final_norm(backbone)
    if final_norm is not None:
        install_fp32_final_norm(getattr(backbone, "language_model", backbone), device=device)
        norm_dtype = _module_float_dtype_summary(final_norm)
        receipt["final_norm"] = norm_dtype
        if verify and norm_dtype != "torch.float32":
            raise RuntimeError(
                f"Expected torch.float32 parameters on final_norm, found {norm_dtype}"
            )
    return receipt


def describe_readout_precision(root_model: Any) -> dict[str, dict[str, str]]:
    """Report separate ``param_dtype``, ``compute_dtype``, and ``output_dtype`` per readout module."""
    details: dict[str, dict[str, str]] = {}
    for qual_name, head in discover_auxiliary_heads(root_model, include_lm_head=True):
        param_dt = _module_float_dtype_summary(head)
        details[qual_name] = {
            "param_dtype": param_dt,
            "compute_dtype": "torch.float32",
            "output_dtype": "torch.float32",
        }
    backbone = getattr(root_model, "model", root_model)
    final_norm = _locate_final_norm(backbone)
    if final_norm is not None:
        param_dt = _module_float_dtype_summary(final_norm)
        fp32_active = bool(getattr(final_norm, "_sensenova_keep_fp32_output", False))
        details["final_norm"] = {
            "param_dtype": param_dt,
            "compute_dtype": "torch.float32",
            "output_dtype": "torch.float32" if fp32_active else param_dt,
        }
    return details
