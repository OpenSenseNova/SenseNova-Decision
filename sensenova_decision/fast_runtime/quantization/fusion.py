"""Architecture-aware linear projection fusion for quantized decoder backbones.

Fuses sibling projections before quantization so quantized backends execute one
wide GEMM instead of multiple narrow GEMMs and read activations once:
  - MLP: ``gate_proj`` + ``up_proj`` -> ``gate_up_proj`` (+ fused SwiGLU / NVFP4 epilogue)
  - Full Attention: ``q_proj`` + ``k_proj`` + ``v_proj`` -> ``qkv_proj``
  - Gated DeltaNet: ``in_proj_qkv`` + ``in_proj_z`` -> ``in_proj_qkvz``
    (``in_proj_a`` and ``in_proj_b`` remain untouched and protected)

Coordinates cleanly with ``install_fast_prefill(..., fuse_ffn=False)`` without
mutating private prefill buffers or monkey-patched attributes.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import threading
import types
from typing import Any, Callable, Sequence
import weakref

from ..constants import (
    MAX_FUSED_SWIGLU_TOKENS,
    clear_module_tree_owner,
    is_block_bidir_runner_reserved,
    is_graph_runner_active_or_captured,
    is_graph_runner_reserved,
    iter_module_tree,
    iter_module_tree_owners,
    materialize_layers,
    tag_module_tree_owner,
)
from ..fused_ops import has_fast_prefill_installed

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


_SWIGLU_BLOCK: int = 1024
_NVFP4_FUSED_WIDTH_ALIGN: int = 64


if triton is not None and tl is not None:

    @triton.jit
    def _fused_swiglu_kernel(
        gu_ptr,
        out_ptr,
        width: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1).to(tl.int64) * block + tl.arange(0, block).to(tl.int64)
        mask = cols < width
        base = row * (2 * width) + cols
        gate = tl.load(gu_ptr + base, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gu_ptr + base + width, mask=mask, other=0.0)
        activated = (gate * tl.sigmoid(gate)).to(tl.bfloat16)
        tl.store(out_ptr + row * width + cols, activated * up, mask=mask)

else:
    _fused_swiglu_kernel = None


def _cuda_device_context(device: Any):
    """Return ``torch.cuda.device(dev)`` for CUDA devices, otherwise ``nullcontext()``."""
    if torch is None or device is None:
        return nullcontext()
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return nullcontext()
    return torch.cuda.device(dev)


def apply_fused_swiglu(gate_up: Any, width: int) -> Any:
    """Compute ``silu(gate) * up`` from a concatenated ``[..., 2 * width]`` tensor."""
    if (
        _fused_swiglu_kernel is not None
        and triton is not None
        and torch is not None
        and gate_up.is_cuda
        and gate_up.dtype == torch.bfloat16
        and gate_up.is_contiguous()
    ):
        tokens = int(gate_up.numel() // (2 * width))
        if 0 < tokens <= MAX_FUSED_SWIGLU_TOKENS:
            with _cuda_device_context(gate_up.device):
                out = torch.empty(
                    (*gate_up.shape[:-1], width),
                    device=gate_up.device,
                    dtype=gate_up.dtype,
                )
                _fused_swiglu_kernel[(tokens, triton.cdiv(width, _SWIGLU_BLOCK))](
                    gate_up,
                    out,
                    width=width,
                    block=_SWIGLU_BLOCK,
                    num_warps=4,
                )
            return out
    gate, up = gate_up.split(width, dim=-1)
    return F.silu(gate) * up


@dataclass
class FusionSummary:
    """Counts of decoder projections fused prior to quantization."""

    mlp_fused: int = 0
    full_attn_qkv_fused: int = 0
    gdn_qkvz_fused: int = 0

    @property
    def total_launches_saved(self) -> int:
        return self.mlp_fused + 2 * self.full_attn_qkv_fused + self.gdn_qkvz_fused

    def to_dict(self) -> dict[str, int]:
        return {
            "mlp_fused": self.mlp_fused,
            "full_attn_qkv_fused": self.full_attn_qkv_fused,
            "gdn_qkvz_fused": self.gdn_qkvz_fused,
            "total_launches_saved": self.total_launches_saved,
        }


def _tensor_version(x: Any) -> int | None:
    try:
        return x._version
    except (AttributeError, RuntimeError):
        # PyTorch inference_mode() tensors do not track version counters.
        return None


class _ThreadSliceState:
    """Per-thread cached fused projection output with version and bitmask tracking."""

    __slots__ = ("input_ref", "input_version", "fused_out", "seen_mask", "generation", "finalizer")

    def __init__(self) -> None:
        self.input_ref: Any = None
        self.input_version: int | None = None
        self.fused_out: Any = None
        self.seen_mask: int = 0
        self.generation: int = -1
        self.finalizer: Any = None

    def clear_local(self) -> None:
        fin = self.finalizer
        self.finalizer = None
        if fin is not None:
            fin.detach()
        self.input_ref = None
        self.input_version = None
        self.fused_out = None
        self.seen_mask = 0
        self.generation = -1


class _SplitSliceCache:
    """Thread-isolated bitmask cache with generation invalidation, tensor-version checks, and weakref cleanup.

    - Each thread keeps isolated state via ``threading.local()`` so concurrent forward calls
      never race or overwrite each other's fused outputs.
    - ``clear()`` increments a cross-thread ``_generation`` counter so any cached entry on
      every thread is invalidated immediately on lifecycle changes (e.g. ``.to()`` / ``.bfloat16()``).
    - ``matches(x, slot_bit)`` verifies generation, tensor identity, ``x._version`` (catching
      in-place ``copy_()`` mutations on a reused tensor), and ``(seen_mask & slot_bit) == 0``
      (catching repeated partial-slice replay).
    - A weakref finalizer bound to ``x`` releases ``fused_out`` automatically if a partial-slice
      caller drops ``x`` without invoking the remaining sibling slices.
    """

    __slots__ = ("_local", "_lock", "_generation")

    def __init__(self) -> None:
        self._local = threading.local()
        self._lock = threading.Lock()
        self._generation: int = 0

    def _state(self) -> _ThreadSliceState:
        st = getattr(self._local, "state", None)
        if st is None:
            st = _ThreadSliceState()
            self._local.state = st
        return st

    @property
    def fused_out(self) -> Any:
        st = self._state()
        if st.generation != self._generation:
            st.clear_local()
            return None
        return st.fused_out

    def matches(self, x: Any, slot_bit: int) -> bool:
        st = self._state()
        if st.generation != self._generation:
            st.clear_local()
            return False
        if st.fused_out is None or st.input_ref is None:
            return False
        if (st.seen_mask & slot_bit) != 0:
            return False
        same_obj = st.input_ref() is x if isinstance(st.input_ref, weakref.ReferenceType) else st.input_ref is x
        if not same_obj:
            return False
        if _tensor_version(x) != st.input_version:
            return False
        return True

    def store(self, x: Any, fused_out: Any, slot_bit: int) -> None:
        st = self._state()
        st.clear_local()
        gen = self._generation
        try:
            st.input_ref = weakref.ref(x)
            st.finalizer = weakref.finalize(x, st.clear_local)
        except TypeError:
            st.input_ref = x
            st.finalizer = None
        st.input_version = _tensor_version(x)
        st.fused_out = fused_out
        st.seen_mask = slot_bit
        st.generation = gen

    def mark_seen_or_clear(self, slot_bit: int, all_mask: int) -> Any:
        st = self._state()
        fused_out = st.fused_out
        seen = st.seen_mask | slot_bit
        if seen == all_mask:
            st.clear_local()
        else:
            st.seen_mask = seen
        return fused_out

    def clear_thread_local(self) -> None:
        self._state().clear_local()

    def clear(self) -> None:
        with self._lock:
            self._generation += 1
        self._state().clear_local()


if nn is not None:

    class _FusedSplitSlice(nn.Module):
        """Zero-parameter slice proxy backed by a sibling fused projection."""

        def __init__(
            self,
            parent_ref: tuple[Any],
            fused_attr: str,
            cache: _SplitSliceCache,
            *,
            in_features: int,
            out_features: int,
            start: int,
            end: int,
            slot_index: int,
            num_slots: int,
        ) -> None:
            super().__init__()
            # Store parent inside a plain tuple so nn.Module does not create a cycle.
            self._parent_ref = parent_ref
            self._fused_attr = fused_attr
            self._cache = cache
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            self._start = int(start)
            self._end = int(end)
            self._slot_bit = 1 << int(slot_index)
            self._all_mask = (1 << int(num_slots)) - 1

        def clear_cache(self) -> None:
            self._cache.clear()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            fused_proj = getattr(self._parent_ref[0], self._fused_attr)
            if not self._cache.matches(x, self._slot_bit):
                fused_out = fused_proj(x)
                if self._slot_bit == self._all_mask:
                    self._cache.clear_thread_local()
                else:
                    self._cache.store(x, fused_out, self._slot_bit)
            else:
                fused_out = self._cache.mark_seen_or_clear(self._slot_bit, self._all_mask)
            return fused_out[..., self._start : self._end]


def _fused_mlp_forward(self_mlp: Any, x: Any) -> Any:
    gu = self_mlp.gate_up_proj(x)
    width = int(self_mlp._fused_intermediate_size)
    down = self_mlp.down_proj
    fused_down = getattr(down, "forward_from_gate_up", None)
    if (
        callable(fused_down)
        and torch is not None
        and gu.is_cuda
        and gu.dtype == torch.bfloat16
        and width % _NVFP4_FUSED_WIDTH_ALIGN == 0
    ):
        return fused_down(gu, width)
    return down(apply_fused_swiglu(gu, width))


_fused_mlp_forward._sensenova_managed_forward = True


def _resolve_decoder_layers(root_model: Any) -> list[Any]:
    for cand in (
        getattr(getattr(root_model, "model", None), "language_model", None),
        getattr(root_model, "language_model", None),
        getattr(root_model, "model", None),
        root_model,
    ):
        if cand is not None and hasattr(cand, "layers"):
            return materialize_layers(cand.layers)
    return []


def _can_fuse_linears(linears: tuple[Any, ...]) -> bool:
    if nn is None or not linears or not all(isinstance(m, nn.Linear) for m in linears):
        return False
    if any(m.bias is not None for m in linears):
        return False
    k0 = linears[0].in_features
    dt0 = linears[0].weight.dtype
    dev0 = linears[0].weight.device
    return all(
        m.in_features == k0 and m.weight.dtype == dt0 and m.weight.device == dev0
        for m in linears
    )


def _install_split_slices(
    parent: Any,
    fused_attr: str,
    specs: tuple[tuple[str, int, int], ...],
    in_features: int,
) -> None:
    cache = _SplitSliceCache()
    parent_ref = (parent,)
    num_slots = len(specs)
    offset = 0
    for slot_index, (attr_name, out_features, _unused) in enumerate(specs):
        setattr(
            parent,
            attr_name,
            _FusedSplitSlice(
                parent_ref,
                fused_attr,
                cache,
                in_features=in_features,
                out_features=out_features,
                start=offset,
                end=offset + out_features,
                slot_index=slot_index,
                num_slots=num_slots,
            ),
        )
        offset += out_features


def clear_fusion_caches(root_model: Any) -> int:
    """Explicitly clear any cached partial-slice tensors across fused projections."""
    cleared = 0
    seen: set[int] = set()
    for mod in iter_module_tree(root_model):
        cache = getattr(mod, "_cache", None)
        if isinstance(cache, _SplitSliceCache) and id(cache) not in seen:
            seen.add(id(cache))
            cache.clear()
            cleared += 1
    return cleared


def _has_fast_prefill_installed(root_model: Any) -> bool:
    return has_fast_prefill_installed(root_model)


def _is_graph_runner_active_or_captured(runner: Any) -> bool:
    return is_graph_runner_active_or_captured(runner)


def _collect_runtime_ownership(
    root_model: Any,
    *,
    extra_nodes: Sequence[Any] = (),
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    """Collect related root models, attached graph runners, block-bidir runners, and active Predictors."""
    related_roots: dict[int, Any] = {id(root_model): root_model}
    related_runners: dict[int, Any] = {}
    related_bb_runners: dict[int, Any] = {}
    active_predictors: dict[int, Any] = {}

    def _add_root(obj: Any) -> None:
        if obj is not None and id(obj) not in related_roots:
            related_roots[id(obj)] = obj

    def _add_runner(runner: Any) -> None:
        if runner is not None and id(runner) not in related_runners:
            related_runners[id(runner)] = runner

    def _add_bb_runner(runner: Any) -> None:
        if runner is not None and id(runner) not in related_bb_runners:
            related_bb_runners[id(runner)] = runner

    tree_roots = [root_model, *extra_nodes] if extra_nodes else root_model
    for mod in iter_module_tree(tree_roots):
        for pred in iter_module_tree_owners(mod, "_sensenova_predictor_ref", recurse=False):
            if not getattr(pred, "_closed", False):
                active_predictors[id(pred)] = pred
                _add_root(getattr(pred, "model", None))
                _add_runner(getattr(pred, "graph_runner", None))
                _add_bb_runner(getattr(pred, "block_bidirectional_runner", None))
        for prefill_owner in iter_module_tree_owners(
            mod, "_sensenova_prefill_owner_ref", recurse=False
        ):
            _add_root(prefill_owner)
        for quant_owner in iter_module_tree_owners(mod, "_sensenova_quant_owner_ref", recurse=False):
            _add_root(quant_owner)
        for runner in iter_module_tree_owners(mod, "_sensenova_graph_runner_ref", recurse=False):
            _add_runner(runner)
        for bb_runner in iter_module_tree_owners(
            mod, "_sensenova_block_bidir_runner_ref", recurse=False
        ):
            _add_bb_runner(bb_runner)

    for obj in list(related_roots.values()):
        _add_runner(getattr(obj, "_graph_runner", None))
        _add_bb_runner(getattr(obj, "_block_bidir_runner", None))
        inner = getattr(obj, "model", None)
        if inner is not None and inner is not obj:
            _add_runner(getattr(inner, "_graph_runner", None))
            _add_bb_runner(getattr(inner, "_block_bidir_runner", None))

    return (
        list(related_roots.values()),
        list(related_runners.values()),
        list(related_bb_runners.values()),
        list(active_predictors.values()),
    )


def _has_existing_quantization_or_fusion(
    root_model: Any,
    *,
    extra_nodes: Sequence[Any] = (),
) -> bool:
    tree_roots = [root_model, *extra_nodes] if extra_nodes else root_model
    for mod in iter_module_tree(tree_roots):
        if (
            getattr(mod, "_quantization_active", False)
            or getattr(mod, "_is_quantized_linear", False)
            or isinstance(getattr(mod, "_cache", None), _SplitSliceCache)
        ):
            return True
    for layer in (*_resolve_decoder_layers(root_model), *extra_nodes):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and (
            hasattr(mlp, "gate_up_proj") or hasattr(mlp, "_orig_unfused_mlp_forward")
        ):
            return True
        sa = getattr(layer, "self_attn", None)
        if sa is not None and hasattr(sa, "qkv_proj"):
            return True
        la = getattr(layer, "linear_attn", None)
        if la is not None and hasattr(la, "in_proj_qkvz"):
            return True
    return False


def assert_model_ready_for_quantization(
    root_model: Any,
    *,
    extra_nodes: Sequence[Any] = (),
) -> None:
    """Fail closed before any in-place mutation if prefill, CUDA Graphs, quantization, or Predictor owns the tree."""
    layers = _resolve_decoder_layers(root_model)
    all_extra = (*extra_nodes, *layers) if (extra_nodes or layers) else ()
    related_roots, related_runners, related_bb_runners, active_predictors = _collect_runtime_ownership(
        root_model,
        extra_nodes=all_extra,
    )
    if any(_has_fast_prefill_installed(obj) for obj in related_roots) or (
        bool(all_extra) and _has_fast_prefill_installed(all_extra)
    ):
        raise RuntimeError(
            "Quantization must be applied at model initialization before installing fast prefill "
            "optimizations (install_fast_prefill). Uninstall fast prefill or pass quantization=... "
            "to load_model()/Predictor() instead."
        )
    if any(is_graph_runner_reserved(runner) for runner in related_runners):
        raise RuntimeError(
            "Quantization must be applied at model initialization before attaching or capturing "
            "CUDA Graphs. Pass quantization=... to load_model()/Predictor() instead."
        )
    if any(_has_existing_quantization_or_fusion(obj) for obj in related_roots) or (
        bool(all_extra) and _has_existing_quantization_or_fusion(root_model, extra_nodes=all_extra)
    ):
        raise RuntimeError(
            "Model has already been quantized or projection-fused; duplicate in-place quantization "
            "is not supported."
        )
    if active_predictors:
        raise RuntimeError(
            "Quantization cannot be applied to a model or submodule owned by an active Predictor. "
            "Pass quantization=... to load_model()/Predictor() at initialization instead."
        )
    if any(is_block_bidir_runner_reserved(runner) for runner in related_bb_runners):
        raise RuntimeError(
            "Quantization must be applied at model initialization before attaching or capturing "
            "BlockBidirectionalRunner. Pass quantization=... to load_model()/Predictor() instead."
        )


def _fuse_decision_model_projections_with_rollback(
    root_model: Any,
    *,
    fuse_mlp: bool = True,
    fuse_qkv: bool = True,
    fuse_gdn: bool = True,
) -> tuple[FusionSummary, Callable[[], None]]:
    """Fuse projections in-place and return ``(summary, rollback_fn)`` for atomic callers."""
    if torch is None or nn is None:
        return FusionSummary(), (lambda: None)

    layers = _resolve_decoder_layers(root_model)
    assert_model_ready_for_quantization(root_model, extra_nodes=layers)

    summary = FusionSummary()
    rollback_actions: list[Callable[[], None]] = []

    def _rollback() -> None:
        while rollback_actions:
            action = rollback_actions.pop()
            try:
                action()
            except Exception:
                pass

    try:
        with torch.no_grad():
            for layer in layers:
                if fuse_mlp:
                    mlp = getattr(layer, "mlp", None)
                    if (
                        mlp is not None
                        and not hasattr(mlp, "gate_up_proj")
                        and not hasattr(mlp, "packed_gate_up")
                    ):
                        g = getattr(mlp, "gate_proj", None)
                        u = getattr(mlp, "up_proj", None)
                        if (
                            g is not None
                            and u is not None
                            and _can_fuse_linears((g, u))
                            and g.out_features == u.out_features
                        ):
                            inter = g.out_features
                            with _cuda_device_context(g.weight.device):
                                fused = nn.Linear(
                                    g.in_features,
                                    2 * inter,
                                    bias=False,
                                    device=g.weight.device,
                                    dtype=g.weight.dtype,
                                )
                                fused.weight.data.copy_(torch.cat((g.weight.data, u.weight.data), dim=0))
                            orig_forward = mlp.forward

                            def _undo_mlp(
                                _mlp=mlp,
                                _g=g,
                                _u=u,
                                _orig_fwd=orig_forward,
                            ) -> None:
                                _mlp.gate_proj = _g
                                _mlp.up_proj = _u
                                _mlp.forward = _orig_fwd
                                for attr in (
                                    "gate_up_proj",
                                    "_fused_intermediate_size",
                                    "_orig_unfused_mlp_forward",
                                ):
                                    if hasattr(_mlp, attr):
                                        delattr(_mlp, attr)

                            mlp.gate_up_proj = fused
                            mlp._fused_intermediate_size = inter
                            del mlp.gate_proj
                            del mlp.up_proj
                            mlp._orig_unfused_mlp_forward = orig_forward
                            mlp.forward = types.MethodType(_fused_mlp_forward, mlp)
                            rollback_actions.append(_undo_mlp)
                            summary.mlp_fused += 1

                if fuse_qkv:
                    sa = getattr(layer, "self_attn", None)
                    if sa is not None and not hasattr(sa, "qkv_proj"):
                        qp = getattr(sa, "q_proj", None)
                        kp = getattr(sa, "k_proj", None)
                        vp = getattr(sa, "v_proj", None)
                        if qp is not None and kp is not None and vp is not None and _can_fuse_linears((qp, kp, vp)):
                            q_out, k_out, v_out = qp.out_features, kp.out_features, vp.out_features
                            with _cuda_device_context(qp.weight.device):
                                fused = nn.Linear(
                                    qp.in_features,
                                    q_out + k_out + v_out,
                                    bias=False,
                                    device=qp.weight.device,
                                    dtype=qp.weight.dtype,
                                )
                                fused.weight.data.copy_(
                                    torch.cat((qp.weight.data, kp.weight.data, vp.weight.data), dim=0)
                                )

                            def _undo_qkv(_sa=sa, _qp=qp, _kp=kp, _vp=vp) -> None:
                                clear_fusion_caches(_sa)
                                _sa.q_proj = _qp
                                _sa.k_proj = _kp
                                _sa.v_proj = _vp
                                if hasattr(_sa, "qkv_proj"):
                                    delattr(_sa, "qkv_proj")

                            sa.qkv_proj = fused
                            _install_split_slices(
                                sa,
                                "qkv_proj",
                                (("q_proj", q_out, 0), ("k_proj", k_out, 1), ("v_proj", v_out, 2)),
                                in_features=qp.in_features,
                            )
                            rollback_actions.append(_undo_qkv)
                            summary.full_attn_qkv_fused += 1

                if fuse_gdn:
                    la = getattr(layer, "linear_attn", None)
                    if la is not None and not hasattr(la, "in_proj_qkvz"):
                        pqkv = getattr(la, "in_proj_qkv", None)
                        pz = getattr(la, "in_proj_z", None)
                        if pqkv is not None and pz is not None and _can_fuse_linears((pqkv, pz)):
                            qkv_out, z_out = pqkv.out_features, pz.out_features
                            with _cuda_device_context(pqkv.weight.device):
                                fused = nn.Linear(
                                    pqkv.in_features,
                                    qkv_out + z_out,
                                    bias=False,
                                    device=pqkv.weight.device,
                                    dtype=pqkv.weight.dtype,
                                )
                                fused.weight.data.copy_(torch.cat((pqkv.weight.data, pz.weight.data), dim=0))

                            def _undo_gdn(_la=la, _pqkv=pqkv, _pz=pz) -> None:
                                clear_fusion_caches(_la)
                                _la.in_proj_qkv = _pqkv
                                _la.in_proj_z = _pz
                                if hasattr(_la, "in_proj_qkvz"):
                                    delattr(_la, "in_proj_qkvz")

                            la.in_proj_qkvz = fused
                            _install_split_slices(
                                la,
                                "in_proj_qkvz",
                                (("in_proj_qkv", qkv_out, 0), ("in_proj_z", z_out, 1)),
                                in_features=pqkv.in_features,
                            )
                            rollback_actions.append(_undo_gdn)
                            summary.gdn_qkvz_fused += 1

        if summary.total_launches_saved > 0:
            had_quant_attr = hasattr(root_model, "_quantization_active")
            prev_quant_val = getattr(root_model, "_quantization_active", None)

            def _undo_tags(
                _root=root_model,
                _layers=layers,
                _had=had_quant_attr,
                _prev=prev_quant_val,
            ) -> None:
                clear_module_tree_owner(_root, "_sensenova_quant_owner_ref", _root)
                if _layers:
                    clear_module_tree_owner(_layers, "_sensenova_quant_owner_ref", _root)
                try:
                    if _had:
                        setattr(_root, "_quantization_active", _prev)
                    elif hasattr(_root, "_quantization_active"):
                        delattr(_root, "_quantization_active")
                except (AttributeError, TypeError):
                    pass

            try:
                setattr(root_model, "_quantization_active", True)
            except (AttributeError, TypeError):
                pass
            tag_module_tree_owner(root_model, "_sensenova_quant_owner_ref", root_model)
            if layers:
                tag_module_tree_owner(layers, "_sensenova_quant_owner_ref", root_model)
            rollback_actions.append(_undo_tags)
    except BaseException:
        _rollback()
        raise

    return summary, _rollback


def fuse_decision_model_projections(
    root_model: Any,
    *,
    fuse_mlp: bool = True,
    fuse_qkv: bool = True,
    fuse_gdn: bool = True,
) -> FusionSummary:
    """Fuse MLP Gate+Up, Full-Attn QKV, and GDN QKV+Z projections in-place prior to quantization."""
    summary, _ = _fuse_decision_model_projections_with_rollback(
        root_model,
        fuse_mlp=fuse_mlp,
        fuse_qkv=fuse_qkv,
        fuse_gdn=fuse_gdn,
    )
    return summary
