"""Optional BF16 prefill operator fusions for SenseNova-Decision decoder layers."""

from __future__ import annotations

import types
from typing import Any, Sequence

from .constants import (
    MAX_FUSED_SWIGLU_TOKENS,
    clear_module_tree_owner,
    is_block_bidir_runner_reserved,
    is_graph_runner_reserved,
    iter_module_tree,
    iter_module_tree_owners,
    materialize_layers,
    tag_module_tree_owner,
)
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
        and not getattr(self_norm, "training", False)
        and not torch.is_grad_enabled()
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
            with torch.cuda.device(x.device):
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
    if getattr(self_mlp, "training", False) or (torch is not None and torch.is_grad_enabled()):
        return self_mlp._sensenova_orig_mlp_forward(x)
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

    with torch.cuda.device(x.device):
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


def has_fast_prefill_hooks(root_model: Any) -> bool:
    """Return True if any reachable module currently has fast-prefill hooks or packed buffers."""
    for mod in iter_module_tree(root_model):
        if (
            hasattr(mod, "packed_gate_up")
            or "packed_gate_up" in getattr(mod, "_buffers", {})
            or hasattr(mod, "_sensenova_orig_mlp_forward")
            or hasattr(mod, "_sensenova_orig_rmsnorm_forward")
        ):
            return True
    return False


def has_fast_prefill_installed(root_model: Any) -> bool:
    """Return True if any reachable module is flagged or hooked for fast prefill."""
    for mod in iter_module_tree(root_model):
        if getattr(mod, "_fast_prefill_installed", False):
            return True
    return has_fast_prefill_hooks(root_model)


def sync_fast_prefill(root_model: Any) -> dict[str, int]:
    """Re-synchronize any installed ``packed_gate_up`` buffers after ``.to()`` or ``load_state_dict()``."""
    text_model = _resolve_text_backbone(root_model)
    if text_model is None:
        return {"resynced": 0, "dropped": 0}
    resynced = 0
    dropped = 0
    try:
        layers = materialize_layers(getattr(text_model, "layers", ()))
    except TypeError:
        return {"resynced": 0, "dropped": 0}
    for layer in layers:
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


def _infer_backbone_device_type(
    root_model: Any,
    text_model: Any,
    layers: Sequence[Any] = (),
) -> str:
    for mod in (text_model, root_model):
        if mod is not None and hasattr(mod, "parameters"):
            for param in mod.parameters():
                dev = getattr(param, "device", None)
                if dev is not None and getattr(dev, "type", None) is not None:
                    return str(dev.type).lower()
    for layer in layers:
        if hasattr(layer, "parameters"):
            for param in layer.parameters():
                dev = getattr(param, "device", None)
                if dev is not None and getattr(dev, "type", None) is not None:
                    return str(dev.type).lower()
    return "cpu"


def _assert_prefill_mutation_allowed(
    root_model: Any,
    *,
    fuse_ffn: bool,
    action: str,
    extra_nodes: Sequence[Any] = (),
) -> None:
    """Fail closed before mutating prefill hooks if any module in the tree is graph- or Predictor-owned."""
    tree_roots = [root_model, *extra_nodes] if extra_nodes else root_model
    modules = iter_module_tree(tree_roots)
    related_roots: dict[int, Any] = {id(root_model): root_model}
    runners: dict[int, Any] = {}
    bb_runners: dict[int, Any] = {}

    for mod in modules:
        for pred in iter_module_tree_owners(mod, "_sensenova_predictor_ref", recurse=False):
            if getattr(pred, "_closed", False):
                continue
            raise RuntimeError(
                f"Cannot {action} fast prefill on a model or shared submodule owned by "
                "an active Predictor."
            )
        for runner in iter_module_tree_owners(mod, "_sensenova_graph_runner_ref", recurse=False):
            runners[id(runner)] = runner
        for bb_runner in iter_module_tree_owners(
            mod, "_sensenova_block_bidir_runner_ref", recurse=False
        ):
            bb_runners[id(bb_runner)] = bb_runner
        for owner in iter_module_tree_owners(mod, "_sensenova_quant_owner_ref", recurse=False):
            related_roots[id(owner)] = owner

    for obj in list(related_roots.values()):
        for candidate in (obj, getattr(obj, "model", None)):
            r = getattr(candidate, "_graph_runner", None) if candidate is not None else None
            if r is not None:
                runners[id(r)] = r
            bbr = getattr(candidate, "_block_bidir_runner", None) if candidate is not None else None
            if bbr is not None:
                bb_runners[id(bbr)] = bbr

    for runner in runners.values():
        if is_graph_runner_reserved(runner):
            raise RuntimeError(
                f"Cannot {action} fast prefill while an active or captured CUDA Graph runner "
                "owns this model or any shared submodule. Apply prefill optimizations before "
                "attaching or capturing CUDA Graphs."
            )
    for bb_runner in bb_runners.values():
        if is_block_bidir_runner_reserved(bb_runner):
            raise RuntimeError(
                f"Cannot {action} fast prefill while an active BlockBidirectionalRunner "
                "owns this model or any shared submodule. Close the runner before mutating "
                "fast prefill hooks."
            )

    if fuse_ffn and action == "install":
        for mod in modules:
            if (
                getattr(mod, "_quantization_active", False)
                or getattr(mod, "_is_quantized_linear", False)
                or hasattr(mod, "gate_up_proj")
                or hasattr(mod, "_orig_unfused_mlp_forward")
            ):
                raise RuntimeError(
                    "Cannot install fast prefill FFN packing on a quantized or projection-fused "
                    "model or shared submodule; pass fuse_ffn=False instead."
                )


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
    text_model = _resolve_text_backbone(root_model)
    layers = materialize_layers(getattr(text_model, "layers", ())) if text_model is not None else []
    _assert_prefill_mutation_allowed(
        root_model,
        fuse_ffn=bool(fuse_ffn),
        action="install",
        extra_nodes=layers,
    )
    if (
        getattr(root_model, "training", False)
        or getattr(text_model, "training", False)
        or any(getattr(layer, "training", False) for layer in layers)
    ):
        return _uninstalled_prefill_result("training_mode")

    if text_model is None:
        return _uninstalled_prefill_result("no_decoder_layers")

    model_dev_type = _infer_backbone_device_type(root_model, text_model, layers)
    if model_dev_type != "cuda" and not allow_cpu_for_testing:
        return _uninstalled_prefill_result(f"device_{model_dev_type}")
    if not allow_cpu_for_testing and (triton is None or not _safe_cuda_is_available()):
        return _uninstalled_prefill_result("cuda_or_triton_unavailable")

    hidden_act = getattr(getattr(text_model, "config", None), "hidden_act", "silu")
    ffn_count = 0
    norm_count = 0

    with torch.no_grad():
        for layer in layers:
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
                        _packed_swiglu_ffn_forward._sensenova_managed_forward = True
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
                            _fused_decoder_rmsnorm_forward._sensenova_managed_forward = True
                            norm_mod.forward = types.MethodType(_fused_decoder_rmsnorm_forward, norm_mod)
                        norm_count += 1

    if model_dev_type == "cuda" and (ffn_count > 0 or norm_count > 0) and _safe_cuda_is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    installed = ffn_count > 0 or norm_count > 0
    if installed:
        try:
            setattr(root_model, "_fast_prefill_installed", True)
        except (AttributeError, TypeError):
            pass
        tag_module_tree_owner(root_model, "_sensenova_prefill_owner_ref", root_model)
        if layers:
            tag_module_tree_owner(layers, "_sensenova_prefill_owner_ref", root_model)
    return {
        "installed": installed,
        "reason": "installed" if installed else "no_eligible_layers",
        "ffn_layers": ffn_count,
        "norm_modules": norm_count,
    }


def uninstall_fast_prefill(root_model: Any) -> dict[str, int]:
    """Restore original module ``forward`` methods while preserving current live parameter values."""
    text_model = _resolve_text_backbone(root_model)
    layers = materialize_layers(getattr(text_model, "layers", ())) if text_model is not None else []
    _assert_prefill_mutation_allowed(
        root_model,
        fuse_ffn=False,
        action="uninstall",
        extra_nodes=layers,
    )
    if text_model is None:
        return {"ffn_restored": 0, "norm_restored": 0}
    prefill_owners = iter_module_tree_owners(
        [root_model, *layers] if layers else root_model,
        "_sensenova_prefill_owner_ref",
    )
    ffn_restored = 0
    norm_restored = 0
    for layer in layers:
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

    owners_to_clear: dict[int, Any] = {id(owner): owner for owner in prefill_owners}
    owners_to_clear[id(root_model)] = root_model
    for owner in owners_to_clear.values():
        if not has_fast_prefill_hooks(owner):
            if hasattr(owner, "_fast_prefill_installed"):
                try:
                    setattr(owner, "_fast_prefill_installed", False)
                except (AttributeError, TypeError):
                    pass
            clear_module_tree_owner(owner, "_sensenova_prefill_owner_ref", owner)
            clear_module_tree_owner(root_model, "_sensenova_prefill_owner_ref", owner)
            if layers:
                clear_module_tree_owner(layers, "_sensenova_prefill_owner_ref", owner)
    return {"ffn_restored": ffn_restored, "norm_restored": norm_restored}
