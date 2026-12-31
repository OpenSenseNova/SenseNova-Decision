"""Load the fixed Decision-4B architecture and reuse it across requests."""

from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import threading

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoProcessor
from transformers.initialization import no_init_weights

from . import DeviceUnavailableError, InferenceMemoryError, InputValidationError
from .calibration import (
    ProfileCalibrator,
    ResolvedRoute,
    normalize_profile,
    resolve_profile_and_route,
)
from .coarse_to_fine import (
    CoarseToFineConfig,
    DEFAULT_PATCH_STRIDE,
    ForwardPassBudget,
    load_checkpoint_image_max_pixels,
    parse_coarse_to_fine_config,
    resolve_predictor_defaults,
    resolve_request_options,
    run_coarse_to_fine_bbox,
    validate_c2f_compatibility,
    validate_image_max_pixels,
    validate_max_forward_passes,
)
from .media import _image as _decode_rgb_image
from .processing import DecisionProcessor, _structured_image
from .fast_runtime import (
    BlockBidirectionalRunner,
    BucketedCUDAGraphRunner,
    DEFAULT_QUANTIZATION_MODE,
    WARMUP_GRAPH_BUCKETS,
    cast_backbone_preserving_fp32_norm,
    configure_fla_kernels,
    describe_readout_precision,
    enforce_fp32_heads,
    install_fast_prefill,
    probe_linear_attention_fast_path,
    release_fla_lease,
    resolve_attention_config_flags,
    resolve_block_bidirectional_cuda_graph_mode,
    resolve_block_bidirectional_mode,
    resolve_cuda_graph_mode,
    resolve_quantization_mode,
    resolve_target_device,
    uninstall_fast_prefill,
)
from .fast_runtime.constants import (
    clear_module_tree_owner,
    is_block_bidir_runner_reserved,
    is_graph_runner_reserved,
    iter_module_tree,
    iter_module_tree_owners,
    tag_module_tree_owner,
)
from .fast_runtime.fused_ops import has_fast_prefill_installed
from .model import DecisionModel
from .structured import MODEL, format_response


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
    return resolve_target_device(value)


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


def _infer_model_device(model) -> torch.device:
    if hasattr(model, "parameters"):
        for param in model.parameters():
            if hasattr(param, "device"):
                return param.device
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and hasattr(getattr(lm_head, "weight", None), "device"):
        return lm_head.weight.device
    return torch.device("cpu")


def _disabled_fla_kernels(reason: str) -> dict:
    return {
        "configured": False,
        "reason": reason,
        "selected_specs": 0,
        "seeded_cache_keys": 0,
        "selected_entries": 0,
        "pinned_entries": 0,
        "pinned_kernels": [],
    }


def _disabled_prefill(reason: str) -> dict:
    return {
        "installed": False,
        "reason": reason,
        "ffn_layers": 0,
        "norm_modules": 0,
    }


def _apply_checkpoint_attention_config(backbone: dict, checkpoint_dir: Path) -> str:
    cfg_path = checkpoint_dir / "config.json"
    if not cfg_path.is_file():
        return "builtin_config"
    try:
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid checkpoint config.json at {cfg_path}: {exc}") from exc
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Expected JSON object in checkpoint config.json at {cfg_path}")

    raw_text = raw_cfg.get("text_config")
    if raw_text is not None and not isinstance(raw_text, dict):
        raise ValueError("checkpoint config.json text_config must be an object")
    text_src = raw_text if isinstance(raw_text, dict) else {}

    flags = resolve_attention_config_flags(raw_cfg, text_src, prefix="checkpoint")
    if not flags["found_any"]:
        return "builtin_config"

    target_text = dict(backbone.get("text_config", {}))
    if flags["has_causal"]:
        target_text["is_causal"] = flags["is_causal"]
    if flags["root_has_bb"]:
        backbone["block_bidirectional_prefix"] = flags["root_bb"]
    if flags["text_has_bb"]:
        target_text["block_bidirectional_prefix"] = flags["text_bb"]
    if flags["root_mode"] is not None:
        backbone["attention_mode"] = flags["root_mode"]
    if flags["text_mode"] is not None:
        target_text["attention_mode"] = flags["text_mode"]
    backbone["text_config"] = target_text
    return "checkpoint_config"


def _assert_model_available_for_predictor(model) -> None:
    """Reject runtime-owned or already quantized models before changing their state."""
    for pred in iter_module_tree_owners(model, "_sensenova_predictor_ref"):
        if not getattr(pred, "_closed", False):
            raise RuntimeError(
                "Model or shared submodule is already owned by an active Predictor. "
                "Call predictor.close() on the existing Predictor before wrapping it again."
            )
    runners = list(iter_module_tree_owners(model, "_sensenova_graph_runner_ref"))
    bb_runners = list(iter_module_tree_owners(model, "_sensenova_block_bidir_runner_ref"))
    for obj in (model, getattr(model, "model", None)):
        r = getattr(obj, "_graph_runner", None) if obj is not None else None
        if r is not None:
            runners.append(r)
        bbr = getattr(obj, "_block_bidir_runner", None) if obj is not None else None
        if bbr is not None:
            bb_runners.append(bbr)
    for runner in runners:
        if is_graph_runner_reserved(runner):
            raise RuntimeError(
                "Model or shared submodule already has an active or captured CUDA Graph runner. "
                "Close the existing graph runner before creating a Predictor."
            )
    for bb_runner in bb_runners:
        if is_block_bidir_runner_reserved(bb_runner):
            raise RuntimeError(
                "Model or shared submodule already has an unclosed BlockBidirectionalRunner. "
                "Close the existing runner before creating a Predictor."
            )
    # BF16 fusion also sets _quantization_active, and shared layers may lack a root flag.
    if any(getattr(mod, "_is_quantized_linear", False) for mod in iter_module_tree(model)):
        raise RuntimeError(
            "The model contains already quantized linear layers. Reload the original weights "
            "and pass quantization=... to load_model() or Predictor() at construction."
        )


class Predictor:
    """Thread-safe inference wrapper around DecisionModel and DecisionProcessor.

    Enforces single active-owner semantics per model/submodule tree: wrapping a
    model (or any shared submodule) while another ``Predictor`` or active
    ``BucketedCUDAGraphRunner`` owns it fails closed before any mutation.
    """

    def __init__(
        self,
        model,
        processor,
        *,
        profile="raw",
        fast_kernels=True,
        cuda_graph=None,
        configured_cuda_graph=None,
        block_bidirectional="auto",
        configured_block_bidirectional=None,
        quantization=DEFAULT_QUANTIZATION_MODE,
        configured_quantization=None,
        defer_warmup=False,
        base_model=MODEL,
        enable_profile_routes=False,
        allow_request_profile=False,
        config_path=None,
        settings_overrides=None,
        calibrator=None,
        image_max_pixels=None,
        coarse_to_fine=None,
        max_forward_passes=None,
        capability_source="model_config",
    ):
        _assert_model_available_for_predictor(model)
        self.model = model
        self.processor = processor
        self._closed = False
        resolved_profile = normalize_profile(profile, allow_none=False)
        assert resolved_profile is not None
        self.profile = resolved_profile
        self.base_model = str(base_model)
        self.enable_profile_routes = bool(enable_profile_routes)
        self.allow_request_profile = bool(allow_request_profile)
        (
            self.image_max_pixels,
            self._encode_image_max_pixels,
            self.coarse_to_fine,
            self.max_forward_passes,
        ) = resolve_predictor_defaults(
            self.processor, image_max_pixels, coarse_to_fine, max_forward_passes
        )
        self.fast_kernels = bool(fast_kernels)
        env_cuda_graph = os.environ.get("SENSENOVA_CUDA_GRAPH", "").strip()
        default_bf16_graph = (
            "lazy"
            if configured_cuda_graph is None
            else resolve_cuda_graph_mode(configured_cuda_graph, env={})
        )
        if cuda_graph is not None:
            resolve_cuda_graph_mode(cuda_graph, env={})
        explicit_cuda_graph = bool(env_cuda_graph) or (cuda_graph is not None)
        requested_cuda_graph = resolve_cuda_graph_mode(
            default_bf16_graph if cuda_graph is None else cuda_graph
        )
        explicit_configured_graph = (
            resolve_cuda_graph_mode(cuda_graph, env={})
            if (configured_cuda_graph is None and cuda_graph is not None)
            else default_bf16_graph
        )
        resolve_block_bidirectional_mode(block_bidirectional, env={})
        raw_configured_bb = (
            block_bidirectional
            if configured_block_bidirectional is None
            else configured_block_bidirectional
        )
        self.configured_block_bidirectional_mode = resolve_block_bidirectional_mode(
            raw_configured_bb, env={}
        )
        self.block_bidirectional_mode = resolve_block_bidirectional_mode(block_bidirectional)
        raw_configured_quant = (
            quantization if configured_quantization is None else configured_quantization
        )
        self.configured_quantization_mode = resolve_quantization_mode(raw_configured_quant, env={})
        self.quantization_mode = resolve_quantization_mode(quantization)
        self._predict_lock = threading.RLock()
        self.calibrator = (
            calibrator
            if isinstance(calibrator, ProfileCalibrator)
            else ProfileCalibrator(
                self.profile,
                config_path=config_path,
                settings_overrides=settings_overrides,
                preload_decisive=True,
            )
        )

        self.device = _infer_model_device(self.model)
        if self.quantization_mode != "none":
            from .fast_runtime.quantization import apply_quantization

            quant_dict = apply_quantization(
                self.model,
                mode=self.quantization_mode,
                device=self.device,
            ).to_dict()
            quant_dict["configured_mode"] = self.configured_quantization_mode
            self.quantization = quant_dict
            if self.quantization.get("enabled"):
                self.model._quantization_active = True
        else:
            self.quantization = {
                "requested_mode": "none",
                "configured_mode": self.configured_quantization_mode,
                "active_mode": "none",
                "enabled": False,
                "reason": "disabled",
            }

        quant_active = bool(self.quantization.get("enabled", False))
        if quant_active and not explicit_cuda_graph:
            self.cuda_graph_mode = "off"
            self.configured_cuda_graph_mode = "off"
        elif explicit_cuda_graph:
            self.cuda_graph_mode = requested_cuda_graph
            self.configured_cuda_graph_mode = (
                "off"
                if (quant_active and cuda_graph is None)
                else explicit_configured_graph
            )
        else:
            self.cuda_graph_mode = default_bf16_graph
            self.configured_cuda_graph_mode = default_bf16_graph

        self.fp32_heads = enforce_fp32_heads(self.model, include_lm_head=True, verify=True)
        self.readout_precision = describe_readout_precision(self.model)
        self._fla_lease_id: str | None = None
        self.graph_runner: BucketedCUDAGraphRunner | None = None
        self._init_graph_runner: BucketedCUDAGraphRunner | None = None
        self.block_bidirectional_runner: BlockBidirectionalRunner | None = None
        self._init_block_bidir_runner: BlockBidirectionalRunner | None = None
        prefill_was_installed = has_fast_prefill_installed(self.model)
        self._installed_prefill_here = False

        try:
            if self.fast_kernels and self.device.type == "cuda":
                self.fla_fast_path = probe_linear_attention_fast_path(device=self.device, log=True)
                self.fla_kernels = configure_fla_kernels(device=self.device)
                self._fla_lease_id = self.fla_kernels.get("lease_id")
                self.prefill_fusion = install_fast_prefill(
                    self.model,
                    fuse_ffn=not (
                        quant_active or bool(getattr(self.model, "_quantization_active", False))
                    ),
                )
                self._installed_prefill_here = (not prefill_was_installed) and bool(
                    self.prefill_fusion.get("installed", False)
                )
            elif self.fast_kernels:
                reason = f"device_{self.device.type}"
                self.fla_fast_path = probe_linear_attention_fast_path(device=self.device, log=False)
                self.fla_kernels = _disabled_fla_kernels(reason)
                self.prefill_fusion = _disabled_prefill(reason)
            else:
                self.fla_fast_path = {
                    "fast_path_ready": False,
                    "reason": "disabled_by_flag",
                    "chunk_gated_delta_rule": False,
                    "causal_conv1d": False,
                    "fla_version": None,
                    "causal_conv1d_version": None,
                }
                self.fla_kernels = _disabled_fla_kernels("disabled_by_flag")
                self.prefill_fusion = _disabled_prefill("disabled_by_flag")

            tag_module_tree_owner(self.model, "_sensenova_predictor_ref", self)

            qwen_backbone = getattr(self.model, "model", None)
            target_backbone = qwen_backbone if qwen_backbone is not None else self.model
            effective_graph_mode = self.cuda_graph_mode if qwen_backbone is not None else "off"
            self.graph_runner = BucketedCUDAGraphRunner(
                target_backbone,
                mode=effective_graph_mode,
                configured_mode=self.configured_cuda_graph_mode,
                _owner_predictor=self,
            )
            self._init_graph_runner = self.graph_runner
            self.model._graph_runner = self.graph_runner
            tag_module_tree_owner(self.model, "_sensenova_graph_runner_ref", self.graph_runner)

            # 3D multi-question CUDA Graphs default to off (eager) to avoid >21 GiB
            # private graph pool OOM on 32 GiB GPUs and 3D bucket padding overhead.
            # When quantization is active or cuda_graph="off", 3D graphs stay strictly off.
            env_bb_graph = os.environ.get("SENSENOVA_BLOCK_BIDIR_CUDA_GRAPH", "").strip()
            if quant_active or bool(getattr(self.model, "_quantization_active", False)):
                bb_graph_mode = "off"
                bb_graph_disabled_reason: str | None = "quantization_active"
            elif effective_graph_mode == "off":
                bb_graph_mode = "off"
                bb_graph_disabled_reason = "mode_off"
            elif env_bb_graph:
                bb_graph_mode = resolve_block_bidirectional_cuda_graph_mode(None)
                bb_graph_disabled_reason = None
            else:
                bb_graph_mode = "off"
                bb_graph_disabled_reason = "eager_default"

            self.block_bidirectional_runner = BlockBidirectionalRunner(
                self.model,
                mode=self.block_bidirectional_mode,
                configured_mode=self.configured_block_bidirectional_mode,
                fast_kernels=self.fast_kernels,
                cuda_graph_mode=bb_graph_mode,
                cuda_graph_disabled_reason=bb_graph_disabled_reason,
                capability_source=capability_source,
                _owner_predictor=self,
            )
            self._init_block_bidir_runner = self.block_bidirectional_runner
            self.model._block_bidir_runner = self.block_bidirectional_runner
            tag_module_tree_owner(
                self.model, "_sensenova_block_bidir_runner_ref", self.block_bidirectional_runner
            )

            if self.cuda_graph_mode == "auto" and not defer_warmup:
                self.warmup_cuda_graphs()
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> "Predictor":
        if getattr(self, "_closed", False):
            raise RuntimeError("Predictor is closed.")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def warmup_cuda_graphs(self, buckets=WARMUP_GRAPH_BUCKETS) -> dict:
        with self._predict_lock:
            if getattr(self, "_closed", False):
                raise RuntimeError("Predictor is closed.")
            if self.graph_runner is None:
                return {"enabled": False}
            return self.graph_runner.warmup(buckets)

    def runtime_status(self) -> dict:
        return {
            "default_profile": self.profile,
            "enable_profile_routes": self.enable_profile_routes,
            "allow_request_profile": self.allow_request_profile,
            "fast_kernels": self.fast_kernels,
            "fla_fast_path": {
                **self.fla_fast_path,
                "cache_seeding_reason": self.fla_kernels.get("reason", "unconfigured"),
                "selected_specs": self.fla_kernels.get("selected_specs", self.fla_kernels.get("selected_entries", 0)),
                "seeded_cache_keys": self.fla_kernels.get("seeded_cache_keys", self.fla_kernels.get("pinned_entries", 0)),
                "selected_entries": self.fla_kernels.get("selected_entries", 0),
                "pinned_entries": self.fla_kernels.get("pinned_entries", 0),
                "pinned_kernels": list(self.fla_kernels.get("pinned_kernels", [])),
            },
            "prefill_fusion": dict(self.prefill_fusion),
            "quantization": dict(self.quantization),
            "cuda_graph": (
                self.graph_runner.stats.to_dict()
                if self.graph_runner is not None
                else {"enabled": False, "mode": "off", "configured_mode": self.configured_cuda_graph_mode}
            ),
            "block_bidirectional": (
                self.block_bidirectional_runner.stats.to_dict()
                if self.block_bidirectional_runner is not None
                else {
                    "enabled": False,
                    "mode": self.block_bidirectional_mode,
                    "configured_mode": self.configured_block_bidirectional_mode,
                    "reason": "closed",
                }
            ),
            "fp32_heads": dict(self.fp32_heads),
            "readout_precision": {k: dict(v) for k, v in self.readout_precision.items()},
            "image_max_pixels": self.image_max_pixels,
            "coarse_to_fine": self.coarse_to_fine.to_dict(),
            "max_forward_passes": self.max_forward_passes,
        }

    def close(self) -> None:
        with self._predict_lock:
            self._closed = True
            if getattr(self, "_fla_lease_id", None) is not None:
                release_fla_lease(self._fla_lease_id)
                self._fla_lease_id = None
            owned_runners: list[object] = []
            for attr in ("graph_runner", "_init_graph_runner"):
                r = getattr(self, attr, None)
                if r is not None and not any(r is existing for existing in owned_runners):
                    owned_runners.append(r)
            self.graph_runner = None
            self._init_graph_runner = None
            owned_bb_runners: list[object] = []
            for attr in ("block_bidirectional_runner", "_init_block_bidir_runner"):
                bbr = getattr(self, attr, None)
                if bbr is not None and not any(bbr is existing for existing in owned_bb_runners):
                    owned_bb_runners.append(bbr)
            self.block_bidirectional_runner = None
            self._init_block_bidir_runner = None
            model = getattr(self, "model", None)
            for runner in owned_runners:
                if model is not None:
                    clear_module_tree_owner(model, "_sensenova_graph_runner_ref", runner)
                runner.close()
            for bb_runner in owned_bb_runners:
                if model is not None:
                    clear_module_tree_owner(model, "_sensenova_block_bidir_runner_ref", bb_runner)
                bb_runner.close()
            if model is not None:
                current_runner = getattr(model, "_graph_runner", None)
                if current_runner is not None and any(current_runner is r for r in owned_runners):
                    model._graph_runner = None
                current_bb_runner = getattr(model, "_block_bidir_runner", None)
                if current_bb_runner is not None and any(
                    current_bb_runner is r for r in owned_bb_runners
                ):
                    model._block_bidir_runner = None
                clear_module_tree_owner(model, "_sensenova_predictor_ref", self)
                if getattr(self, "_installed_prefill_here", False):
                    self._installed_prefill_here = False
                    try:
                        uninstall_fast_prefill(model)
                    except Exception:
                        pass

    def _encode_checked(self, payload, **kwargs):
        try:
            return list(self.processor.encode(payload, **kwargs))
        except InputValidationError:
            raise
        except OSError as exc:
            if type(exc).__name__ == "UnidentifiedImageError":
                raise InputValidationError("Invalid image data") from exc
            raise

    def _invoke_model(self, question, criteria, budget: ForwardPassBudget) -> tuple[dict, int]:
        toks = int(question.inputs["input_ids"].numel())
        budget.record_tokens(toks)
        return self.model(question, criteria), toks

    def _run_c2f_question(
        self, question, ctx, cfg: CoarseToFineConfig, budget: ForwardPassBudget
    ) -> dict:
        prompt, source, is_struct = ctx
        try:
            pil_img = _decode_rgb_image(_structured_image(source) if is_struct else source)
        except InputValidationError:
            raise
        except OSError as exc:
            if type(exc).__name__ == "UnidentifiedImageError":
                raise InputValidationError("Invalid image data") from exc
            raise

        def _single_pass(img_obj, px_budget):
            enc = self.processor.encode_bbox_for_image(prompt, img_obj, image_max_pixels=px_budget)
            return self._invoke_model(enc, None, budget)

        coarse_result = None
        if question is not None:
            budget.require_base()
            coarse_result = self._invoke_model(question, None, budget)
        img_proc = getattr(getattr(self.processor, "processor", None), "image_processor", None)
        stride = (
            int(img_proc.patch_size) * int(img_proc.merge_size)
            if img_proc is not None and hasattr(img_proc, "patch_size") and hasattr(img_proc, "merge_size")
            else DEFAULT_PATCH_STRIDE
        )
        min_toks = int(getattr(self.processor, "settings", {}).get("image_min_tokens", 64))
        ans, _ = run_coarse_to_fine_bbox(
            pil_img,
            _single_pass,
            cfg,
            coarse_result=coarse_result,
            budget=budget,
            patch_stride=stride,
            min_image_pixels=min_toks * stride * stride,
        )
        return ans

    @torch.inference_mode()
    @_memory_hint(loading=False)
    def predict_with_meta(
        self,
        payload: dict,
        *,
        profile: str | None = None,
        resolved: ResolvedRoute | None = None,
        image_max_pixels: int | None = None,
        coarse_to_fine: bool | dict | CoarseToFineConfig | None = None,
    ) -> tuple[dict, dict]:
        """Run inference and atomically return ``(formatted_response, profile_meta)`` from one snapshot."""
        if getattr(self, "_closed", False):
            raise RuntimeError("Predictor is closed.")
        if not isinstance(payload, dict):
            raise TypeError("Expected a JSON object with state and questions")
        clean_payload, req_px, eff_c2f, explicit_c2f = resolve_request_options(
            payload,
            default_c2f=self.coarse_to_fine,
            image_max_pixels=image_max_pixels,
            coarse_to_fine=coarse_to_fine,
        )
        if resolved is None:
            resolved = resolve_profile_and_route(
                clean_payload,
                base_model=self.base_model,
                default_profile=self.profile,
                enable_profile_routes=self.enable_profile_routes,
                allow_payload_profile=self.allow_request_profile,
                explicit_profile=profile,
                internal_encode_model=MODEL,
            )
            encode_payload = resolved.clean_payload
        else:
            encode_payload = clean_payload
        if eff_c2f.enabled and explicit_c2f:
            validate_c2f_compatibility(encode_payload)

        effective_profile = (
            resolved.effective_profile
            if profile is None
            else normalize_profile(profile, allow_none=False)
        )
        assert effective_profile is not None

        with self._predict_lock:
            if getattr(self, "_closed", False):
                raise RuntimeError("Predictor is closed.")
            raw_qs = encode_payload.get("questions")
            if (
                self.max_forward_passes is not None
                and isinstance(raw_qs, (dict, list))
                and len(raw_qs) > self.max_forward_passes
            ):
                raise InputValidationError(
                    f"Request has {len(raw_qs)} questions, exceeding max_forward_passes ({self.max_forward_passes})"
                )
            bbox_contexts = {} if eff_c2f.enabled else None
            base_px = req_px if req_px is not None else self._encode_image_max_pixels
            effective_base_px = base_px if base_px is not None else self.image_max_pixels
            encode_kwargs = {}
            if base_px is not None:
                encode_kwargs["image_max_pixels"] = base_px
            if eff_c2f.enabled:
                encode_kwargs.update(
                    _bbox_contexts=bbox_contexts,
                    _defer_bbox=(eff_c2f.coarse_max_pixels != effective_base_px),
                )
            bb_runner = self.block_bidirectional_runner
            if bb_runner is not None and callable(getattr(bb_runner, "sync_eligibility", None)):
                bb_runner.sync_eligibility()
            bb_active = bool(bb_runner is not None and bb_runner.stats.enabled)
            num_raw_qs = len(raw_qs) if isinstance(raw_qs, (dict, list)) else 0
            # Only compute state_prefix_len / enable prefix tokenization cache for
            # N >= 2 requests; N == 1 strictly bypasses block-bidirectional execution.
            use_bb_encode = bool(bb_active and num_raw_qs >= 2)
            if isinstance(self.processor, DecisionProcessor):
                encode_kwargs["use_prefix_cache"] = use_bb_encode
                encode_kwargs["compute_state_prefix_len"] = use_bb_encode
            encoded_questions = self._encode_checked(encode_payload, **encode_kwargs)
            budget = ForwardPassBudget(
                self.max_forward_passes, total_questions=len(encoded_questions)
            )

            standard_items = [
                (qid, question)
                for qid, question in encoded_questions
                if not (bbox_contexts is not None and qid in bbox_contexts)
            ]
            use_bb_multi = bb_active and len(standard_items) >= 2

            raw_answers = {}
            run_device = _infer_model_device(self.model)
            cuda_ctx = torch.cuda.device(run_device) if run_device.type == "cuda" else nullcontext()
            with cuda_ctx:
                if use_bb_multi:
                    assert bb_runner is not None
                    criteria_by_qid = {}
                    for qid, question in standard_items:
                        budget.require_base()
                        budget.record_tokens(int(question.inputs["input_ids"].numel()))
                        criteria_by_qid[qid] = encode_payload["questions"][qid].get("criteria")
                    standard_answers = bb_runner.predict_questions(
                        standard_items,
                        criteria_by_qid,
                        sequential_fn=self.model,
                    )
                    for qid, question in encoded_questions:
                        if bbox_contexts is not None and qid in bbox_contexts:
                            raw_answers[qid] = self._run_c2f_question(
                                question, bbox_contexts[qid], eff_c2f, budget
                            )
                        else:
                            raw_answers[qid] = standard_answers[qid]
                else:
                    # Strictly bypass BlockBidirectionalRunner for N == 1 (or when <2
                    # standard questions exist) to preserve native 24-GDN + 8-full-bi behavior.
                    if (
                        bb_active
                        and len(encoded_questions) == 1
                        and callable(getattr(bb_runner, "record_single_question_bypass", None))
                    ):
                        bb_runner.record_single_question_bypass()
                    for qid, question in encoded_questions:
                        if bbox_contexts is not None and qid in bbox_contexts:
                            ans = self._run_c2f_question(question, bbox_contexts[qid], eff_c2f, budget)
                        else:
                            budget.require_base()
                            ans, _ = self._invoke_model(
                                question, encode_payload["questions"][qid].get("criteria"), budget
                            )
                        raw_answers[qid] = ans
            tokens = budget.input_tokens
            answers, profile_meta = self.calibrator.apply_answers_with_meta(
                raw_answers, profile=effective_profile
            )

        result = {
            "model": MODEL,
            "answers": answers,
            "usage": {"input_tokens": tokens, "output_tokens": 0},
        }
        formatted = format_response(encode_payload, result)
        if resolved.response_model != MODEL:
            formatted = dict(formatted)
            formatted["model"] = resolved.response_model
        return formatted, profile_meta

    def predict(
        self,
        payload: dict,
        *,
        profile: str | None = None,
        include_profile_meta: bool = False,
        image_max_pixels: int | None = None,
        coarse_to_fine: bool | dict | CoarseToFineConfig | None = None,
        _resolved: ResolvedRoute | None = None,
    ) -> dict:
        """Return one structured or native answer per question, preserving input order."""
        formatted, profile_meta = self.predict_with_meta(
            payload,
            profile=profile,
            resolved=_resolved,
            image_max_pixels=image_max_pixels,
            coarse_to_fine=coarse_to_fine,
        )
        if include_profile_meta:
            formatted = dict(formatted)
            formatted["profile_meta"] = profile_meta
        return formatted


@_memory_hint(loading=True)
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
    quantization=DEFAULT_QUANTIZATION_MODE,
    configured_quantization=None,
    defer_warmup=False,
    base_model=MODEL,
    enable_profile_routes=False,
    allow_request_profile=False,
    config_path=None,
    settings_overrides=None,
    calibrator=None,
    image_max_pixels=None,
    coarse_to_fine=None,
    max_forward_passes=None,
) -> Predictor:
    """Load a local model.safetensors file or a directory containing it."""
    normalize_profile(profile, allow_none=False)
    if cuda_graph is not None:
        resolve_cuda_graph_mode(cuda_graph, env={})
    if configured_cuda_graph is not None:
        resolve_cuda_graph_mode(configured_cuda_graph, env={})
    resolve_cuda_graph_mode("lazy" if cuda_graph is None else cuda_graph)
    resolve_block_bidirectional_mode(block_bidirectional, env={})
    raw_configured_bb = (
        block_bidirectional
        if configured_block_bidirectional is None
        else configured_block_bidirectional
    )
    resolve_block_bidirectional_mode(raw_configured_bb, env={})
    resolve_block_bidirectional_mode(block_bidirectional)
    resolve_quantization_mode(quantization, env={})
    raw_configured_quant = (
        quantization if configured_quantization is None else configured_quantization
    )
    resolve_quantization_mode(raw_configured_quant, env={})
    resolve_quantization_mode(quantization)

    path = Path(model_path).expanduser()
    if path.is_dir():
        path /= "model.safetensors"
    if not path.is_file() or path.suffix != ".safetensors":
        raise FileNotFoundError(f"Expected a local .safetensors file at {path}")
    target_device = _device(device)
    bundled = Path(__file__).with_name("config.json")
    config = json.loads(bundled.read_text(encoding="utf-8"))
    backbone = dict(config["backbone"])
    head = dict(config["head"])
    capability_source = _apply_checkpoint_attention_config(backbone, path.parent)
    override_px = validate_image_max_pixels(image_max_pixels, allow_none=True)
    if override_px is None:
        override_px = load_checkpoint_image_max_pixels(path.parent, bundled)
    if override_px is not None:
        head["image_max_pixels"] = override_px
    parse_coarse_to_fine_config(coarse_to_fine)
    validate_max_forward_passes(max_forward_passes, allow_none=True)
    processor = AutoProcessor.from_pretrained(
        _processor_path(path.parent, processor_path), local_files_only=True, trust_remote_code=False
    )
    encoder = DecisionProcessor(
        processor, backbone, config["codes"], config["settings"], head, image_max_pixels=override_px
    )

    with no_init_weights():
        model = DecisionModel(backbone, head)
    weights = load_file(str(path), device="cpu")
    if not all(key.startswith("model.") for key in weights):
        raise ValueError("Expected SenseNova-Decision model weights")
    model.load_state_dict({k.removeprefix("model."): v for k, v in weights.items()}, strict=True, assign=True)
    del weights
    cast_backbone_preserving_fp32_norm(
        model.model,
        lambda: model.model.to(device=target_device, dtype=torch.bfloat16),
        device=target_device,
    )
    enforce_fp32_heads(model, device=target_device, include_lm_head=True, verify=True)
    model.eval()
    return Predictor(
        model,
        encoder,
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
        image_max_pixels=override_px,
        coarse_to_fine=coarse_to_fine,
        max_forward_passes=max_forward_passes,
        capability_source=capability_source,
    )
