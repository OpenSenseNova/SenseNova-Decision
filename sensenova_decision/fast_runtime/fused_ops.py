"""Optional BF16 prefill operator fusions for SenseNova-Decision decoder layers."""

from __future__ import annotations

import types
from typing import Any

from .constants import MAX_FUSED_SWIGLU_TOKENS
from .precision import is_qwen35_one_plus_w_rmsnorm

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None and tl is not None:

    @triton.jit
    def _qwen35_rmsnorm_1pw_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        width: tl.constexpr,
        eps: tl.constexpr,
        block: tl.constexpr,
    ):
        row_offset = tl.program_id(0).to(tl.int64) * width
        cols = tl.arange(0, block)
        mask = cols < width
        vals = tl.load(x_ptr + row_offset + cols, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
        inv_rms = tl.rsqrt(tl.sum(vals * vals, axis=0) / width + eps)
        tl.store(y_ptr + row_offset + cols, (vals * inv_rms) * scale, mask=mask)

    @triton.jit
    def _packed_swiglu_kernel(
        gu_ptr,
        out_ptr,
        width: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * block + tl.arange(0, block)
        mask = cols < width
        base = row * (2 * width) + cols
        gate = tl.load(gu_ptr + base, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gu_ptr + base + width, mask=mask, other=0.0)
        activated = (gate * tl.sigmoid(gate)).to(tl.bfloat16)
        tl.store(out_ptr + row * width + cols, activated * up, mask=mask)

else:
    _qwen35_rmsnorm_1pw_kernel = None
    _packed_swiglu_kernel = None


def _safe_cuda_is_available() -> bool:
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _is_cuda_stream_capturing(*, is_cuda_tensor: bool = True) -> bool:
    if not is_cuda_tensor or not _safe_cuda_is_available():
        return False
    fn = getattr(torch.cuda, "is_current_stream_capturing", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _remove_packed_buffer(mlp: Any) -> None:
    if "packed_gate_up" in getattr(mlp, "_buffers", {}):
        del mlp._buffers["packed_gate_up"]
    if "packed_gate_up" in getattr(mlp, "__dict__", {}):
        delattr(mlp, "packed_gate_up")


def _packed_views_in_sync(mlp: Any) -> bool:
    packed = getattr(mlp, "packed_gate_up", None)
    g_mod = getattr(mlp, "gate_proj", None)
    u_mod = getattr(mlp, "up_proj", None)
    if packed is None or g_mod is None or u_mod is None:
        return False
    if getattr(g_mod, "bias", None) is not None or getattr(u_mod, "bias", None) is not None:
        return False
    gw = getattr(g_mod, "weight", None)
    uw = getattr(u_mod, "weight", None)
    if gw is None or uw is None:
        return False
    if gw.shape != uw.shape or gw.ndim != 2:
        return False
    if packed.shape != (gw.shape[0] * 2, gw.shape[1]):
        return False
    if packed.device != gw.device or packed.device != uw.device:
        return False
    if packed.dtype != gw.dtype or packed.dtype != uw.dtype:
        return False
    try:
        p_ptr = packed.untyped_storage().data_ptr()
        if gw.untyped_storage().data_ptr() != p_ptr or uw.untyped_storage().data_ptr() != p_ptr:
            return False
    except Exception:
        return False
    p_off = packed.storage_offset()
    if gw.storage_offset() != p_off or uw.storage_offset() != p_off + gw.numel():
        return False
    return gw.stride() == packed.stride() and uw.stride() == packed.stride()


def _pack_mlp_from_live_weights(mlp: Any, *, allow_cpu: bool = False) -> bool:
    if torch is None:
        return False
    g_mod = getattr(mlp, "gate_proj", None)
    u_mod = getattr(mlp, "up_proj", None)
    d_mod = getattr(mlp, "down_proj", None)
    if g_mod is None or u_mod is None or d_mod is None:
        return False
    if getattr(g_mod, "bias", None) is not None or getattr(u_mod, "bias", None) is not None:
        return False
    gw = g_mod.weight
    uw = u_mod.weight
    if gw.shape != uw.shape or gw.ndim != 2:
        return False
    eligible_dtype = (gw.dtype == torch.bfloat16) or allow_cpu
    eligible_dev = gw.is_cuda or allow_cpu
    if not (eligible_dtype and eligible_dev and gw.dtype == uw.dtype and gw.device == uw.device):
        _remove_packed_buffer(mlp)
        return False
    with torch.no_grad():
        packed = torch.cat((gw.detach(), uw.detach()), dim=0).contiguous()
        if "packed_gate_up" in getattr(mlp, "_buffers", {}):
            mlp._buffers["packed_gate_up"] = packed
        else:
            mlp.register_buffer("packed_gate_up", packed, persistent=False)
        g_view, u_view = packed.chunk(2, dim=0)
        g_mod.weight.data = g_view
        u_mod.weight.data = u_view
    return True


def _fused_decoder_rmsnorm_forward(self_norm: Any, x: Any) -> Any:
    if (
        _qwen35_rmsnorm_1pw_kernel is not None
        and triton is not None
        and torch is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and self_norm.weight.is_cuda
        and self_norm.weight.dtype == torch.bfloat16
        and self_norm.weight.is_contiguous()
    ):
        width = int(x.shape[-1])
        if 0 < width <= 8192:
            rows = int(x.numel() // width)
            if rows == 0:
                return x
            out = torch.empty_like(x)
            block = triton.next_power_of_2(width)
            warps = 8 if block >= 4096 else 4
            _qwen35_rmsnorm_1pw_kernel[(rows,)](
                x,
                self_norm.weight,
                out,
                width=width,
                eps=float(self_norm.eps),
                block=block,
                num_warps=warps,
            )
            return out
    return self_norm._sensenova_orig_rmsnorm_forward(x)


def _packed_swiglu_ffn_forward(self_mlp: Any, x: Any) -> Any:
    allow_cpu = bool(getattr(self_mlp, "_sensenova_allow_cpu_pack", False))
    x_is_cuda = bool(getattr(x, "is_cuda", False))
    if not _packed_views_in_sync(self_mlp):
        if _is_cuda_stream_capturing(is_cuda_tensor=x_is_cuda) or not _pack_mlp_from_live_weights(
            self_mlp, allow_cpu=allow_cpu
        ):
            return self_mlp.down_proj(F.silu(self_mlp.gate_proj(x)) * self_mlp.up_proj(x))

    packed = self_mlp.packed_gate_up
    width = int(packed.shape[0] // 2)
    tokens = int(x.numel() // x.shape[-1]) if x.numel() > 0 else 0
    if (
        tokens > MAX_FUSED_SWIGLU_TOKENS
        or _packed_swiglu_kernel is None
        or triton is None
        or torch is None
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or packed.dtype != torch.bfloat16
    ):
        gate_w, up_w = packed.chunk(2, dim=0)
        return self_mlp.down_proj(F.silu(F.linear(x, gate_w)) * F.linear(x, up_w))

    if tokens == 0:
        empty_mid = torch.empty((*x.shape[:-1], width), device=x.device, dtype=x.dtype)
        return self_mlp.down_proj(empty_mid)

    gu = F.linear(x, packed)
    out = torch.empty((*x.shape[:-1], width), device=x.device, dtype=x.dtype)
    _packed_swiglu_kernel[(tokens, triton.cdiv(width, 1024))](
        gu,
        out,
        width=width,
        block=1024,
        num_warps=4,
    )
    return self_mlp.down_proj(out)


def _resolve_text_backbone(root_model: Any) -> Any:
    candidates = [
        getattr(getattr(root_model, "model", None), "language_model", None),
        getattr(root_model, "language_model", None),
        getattr(root_model, "model", None),
        root_model,
    ]
    for cand in candidates:
        if cand is not None and hasattr(cand, "layers"):
            return cand
    return None


def sync_fast_prefill(root_model: Any) -> dict[str, int]:
    """Re-synchronize any installed ``packed_gate_up`` buffers after ``.to()`` or ``load_state_dict()``."""
    text_model = _resolve_text_backbone(root_model)
    if text_model is None:
        return {"resynced": 0, "dropped": 0}
    resynced = 0
    dropped = 0
    for layer in getattr(text_model, "layers", ()):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "_sensenova_orig_mlp_forward"):
            continue
        if _packed_views_in_sync(mlp):
            continue
        allow_cpu = bool(getattr(mlp, "_sensenova_allow_cpu_pack", False))
        if _pack_mlp_from_live_weights(mlp, allow_cpu=allow_cpu):
            resynced += 1
        else:
            _remove_packed_buffer(mlp)
            dropped += 1
    return {"resynced": resynced, "dropped": dropped}


def _infer_backbone_device_type(root_model: Any, text_model: Any) -> str:
    for mod in (text_model, root_model):
        if mod is not None and hasattr(mod, "parameters"):
            for param in mod.parameters():
                dev = getattr(param, "device", None)
                if dev is not None and getattr(dev, "type", None) is not None:
                    return str(dev.type).lower()
    return "cpu"


def _uninstalled_prefill_result(reason: str) -> dict[str, Any]:
    return {"installed": False, "reason": reason, "ffn_layers": 0, "norm_modules": 0}


def install_fast_prefill(
    root_model: Any,
    *,
    fuse_norm: bool = True,
    fuse_ffn: bool = True,
    allow_cpu_for_testing: bool = False,
) -> dict[str, Any]:
    """Install packed_gate_up SwiGLU sharing and decoder-layer (1 + w) RMSNorm fusion."""
    if torch is None:
        return _uninstalled_prefill_result("torch_unavailable")
    if getattr(root_model, "training", False):
        return _uninstalled_prefill_result("training_mode")

    text_model = _resolve_text_backbone(root_model)
    if text_model is None:
        return _uninstalled_prefill_result("no_decoder_layers")

    model_dev_type = _infer_backbone_device_type(root_model, text_model)
    if model_dev_type != "cuda" and not allow_cpu_for_testing:
        return _uninstalled_prefill_result(f"device_{model_dev_type}")
    if not allow_cpu_for_testing and (triton is None or not _safe_cuda_is_available()):
        return _uninstalled_prefill_result("cuda_or_triton_unavailable")

    hidden_act = getattr(getattr(text_model, "config", None), "hidden_act", "silu")
    ffn_count = 0
    norm_count = 0

    with torch.no_grad():
        for layer in getattr(text_model, "layers", ()):
            if fuse_ffn and hidden_act == "silu":
                mlp = getattr(layer, "mlp", None)
                if mlp is not None:
                    if hasattr(mlp, "_sensenova_orig_mlp_forward"):
                        if _packed_views_in_sync(mlp) or _pack_mlp_from_live_weights(
                            mlp, allow_cpu=allow_cpu_for_testing
                        ):
                            mlp._sensenova_allow_cpu_pack = bool(allow_cpu_for_testing)
                            ffn_count += 1
                    elif _pack_mlp_from_live_weights(mlp, allow_cpu=allow_cpu_for_testing):
                        mlp._sensenova_allow_cpu_pack = bool(allow_cpu_for_testing)
                        mlp._sensenova_orig_mlp_forward = mlp.forward
                        mlp.forward = types.MethodType(_packed_swiglu_ffn_forward, mlp)
                        ffn_count += 1

            if fuse_norm:
                for attr_name in ("input_layernorm", "post_attention_layernorm"):
                    norm_mod = getattr(layer, attr_name, None)
                    if (
                        norm_mod is not None
                        and is_qwen35_one_plus_w_rmsnorm(norm_mod)
                        and (norm_mod.weight.is_cuda or allow_cpu_for_testing)
                        and (norm_mod.weight.dtype == torch.bfloat16 or allow_cpu_for_testing)
                    ):
                        if not hasattr(norm_mod, "_sensenova_orig_rmsnorm_forward"):
                            norm_mod._sensenova_orig_rmsnorm_forward = norm_mod.forward
                            norm_mod.forward = types.MethodType(_fused_decoder_rmsnorm_forward, norm_mod)
                        norm_count += 1

    if model_dev_type == "cuda" and (ffn_count > 0 or norm_count > 0) and _safe_cuda_is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    installed = ffn_count > 0 or norm_count > 0
    return {
        "installed": installed,
        "reason": "installed" if installed else "no_eligible_layers",
        "ffn_layers": ffn_count,
        "norm_modules": norm_count,
    }


def uninstall_fast_prefill(root_model: Any) -> dict[str, int]:
    """Restore original module ``forward`` methods while preserving current live parameter values."""
    text_model = _resolve_text_backbone(root_model)
    if text_model is None:
        return {"ffn_restored": 0, "norm_restored": 0}
    ffn_restored = 0
    norm_restored = 0
    for layer in getattr(text_model, "layers", ()):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and (
            hasattr(mlp, "_sensenova_orig_mlp_forward") or hasattr(mlp, "packed_gate_up")
        ):
            if hasattr(mlp, "_sensenova_orig_mlp_forward"):
                mlp.forward = mlp._sensenova_orig_mlp_forward
                delattr(mlp, "_sensenova_orig_mlp_forward")
            if hasattr(mlp, "_sensenova_allow_cpu_pack"):
                delattr(mlp, "_sensenova_allow_cpu_pack")
            packed = getattr(mlp, "packed_gate_up", None)
            if packed is not None:
                try:
                    p_ptr = packed.untyped_storage().data_ptr()
                except Exception:
                    p_ptr = None
                for proj_name in ("gate_proj", "up_proj"):
                    proj = getattr(mlp, proj_name, None)
                    w = getattr(proj, "weight", None) if proj is not None else None
                    if w is not None and p_ptr is not None:
                        try:
                            if w.untyped_storage().data_ptr() == p_ptr:
                                w.data = w.detach().clone()
                        except Exception:
                            w.data = w.detach().clone()
                _remove_packed_buffer(mlp)
            ffn_restored += 1

        for attr_name in ("input_layernorm", "post_attention_layernorm"):
            norm_mod = getattr(layer, attr_name, None)
            if norm_mod is not None and hasattr(norm_mod, "_sensenova_orig_rmsnorm_forward"):
                norm_mod.forward = norm_mod._sensenova_orig_rmsnorm_forward
                delattr(norm_mod, "_sensenova_orig_rmsnorm_forward")
                norm_restored += 1
    return {"ffn_restored": ffn_restored, "norm_restored": norm_restored}
