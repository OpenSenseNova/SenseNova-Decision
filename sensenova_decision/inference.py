"""Load the fixed Decision-4B architecture and reuse it across requests."""

from contextlib import contextmanager
import json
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
from .fast_runtime import (
    BucketedCUDAGraphRunner,
    WARMUP_GRAPH_BUCKETS,
    cast_backbone_preserving_fp32_norm,
    configure_fla_kernels,
    describe_readout_precision,
    enforce_fp32_heads,
    install_fast_prefill,
    probe_linear_attention_fast_path,
    release_fla_lease,
    resolve_cuda_graph_mode,
    resolve_target_device,
    uninstall_fast_prefill,
)
from .model import DecisionModel
from .processing import DecisionProcessor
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


class Predictor:
    """Thread-safe inference wrapper around DecisionModel and DecisionProcessor."""

    def __init__(
        self,
        model,
        processor,
        *,
        profile="raw",
        fast_kernels=True,
        cuda_graph="lazy",
        configured_cuda_graph=None,
        defer_warmup=False,
        base_model=MODEL,
        enable_profile_routes=False,
        allow_request_profile=False,
        config_path=None,
        settings_overrides=None,
        calibrator=None,
    ):
        self.model = model
        self.processor = processor
        resolved_profile = normalize_profile(profile, allow_none=False)
        assert resolved_profile is not None
        self.profile = resolved_profile
        self.base_model = str(base_model)
        self.enable_profile_routes = bool(enable_profile_routes)
        self.allow_request_profile = bool(allow_request_profile)
        self.fast_kernels = bool(fast_kernels)
        raw_configured_graph = cuda_graph if configured_cuda_graph is None else configured_cuda_graph
        self.configured_cuda_graph_mode = resolve_cuda_graph_mode(raw_configured_graph, env={})
        self.cuda_graph_mode = resolve_cuda_graph_mode(cuda_graph)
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
        self.fp32_heads = enforce_fp32_heads(self.model, include_lm_head=True, verify=True)
        self.readout_precision = describe_readout_precision(self.model)
        self._fla_lease_id: str | None = None
        self.graph_runner: BucketedCUDAGraphRunner | None = None

        try:
            if self.fast_kernels and self.device.type == "cuda":
                self.fla_fast_path = probe_linear_attention_fast_path(device=self.device, log=True)
                self.fla_kernels = configure_fla_kernels(device=self.device)
                self._fla_lease_id = self.fla_kernels.get("lease_id")
                self.prefill_fusion = install_fast_prefill(self.model)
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

            qwen_backbone = getattr(self.model, "model", None)
            target_backbone = qwen_backbone if qwen_backbone is not None else self.model
            effective_graph_mode = self.cuda_graph_mode if qwen_backbone is not None else "off"
            self.graph_runner = BucketedCUDAGraphRunner(
                target_backbone,
                mode=effective_graph_mode,
                configured_mode=self.configured_cuda_graph_mode,
            )
            self.model._graph_runner = self.graph_runner

            if self.cuda_graph_mode == "auto" and not defer_warmup:
                self.warmup_cuda_graphs()
        except BaseException:
            if self.fast_kernels and self.device.type == "cuda":
                try:
                    uninstall_fast_prefill(self.model)
                except Exception:
                    pass
            self.close()
            raise

    def warmup_cuda_graphs(self, buckets=WARMUP_GRAPH_BUCKETS) -> dict:
        if self.graph_runner is None:
            return {"enabled": False}
        with self._predict_lock:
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
            "cuda_graph": (
                self.graph_runner.stats.to_dict()
                if self.graph_runner is not None
                else {"enabled": False, "mode": "off", "configured_mode": self.configured_cuda_graph_mode}
            ),
            "fp32_heads": dict(self.fp32_heads),
            "readout_precision": {k: dict(v) for k, v in self.readout_precision.items()},
        }

    def close(self) -> None:
        with self._predict_lock:
            if getattr(self, "_fla_lease_id", None) is not None:
                release_fla_lease(self._fla_lease_id)
                self._fla_lease_id = None
            if getattr(self, "graph_runner", None) is not None:
                self.graph_runner.close()
                self.graph_runner = None
            if getattr(self, "model", None) is not None:
                self.model._graph_runner = None

    @torch.inference_mode()
    @_memory_hint(loading=False)
    def predict_with_meta(
        self,
        payload: dict,
        *,
        profile: str | None = None,
        resolved: ResolvedRoute | None = None,
    ) -> tuple[dict, dict]:
        """Run inference and atomically return ``(formatted_response, profile_meta)`` from one snapshot."""
        if resolved is None:
            resolved = resolve_profile_and_route(
                payload,
                base_model=self.base_model,
                default_profile=self.profile,
                enable_profile_routes=self.enable_profile_routes,
                allow_payload_profile=self.allow_request_profile,
                explicit_profile=profile,
                internal_encode_model=MODEL,
            )
            encode_payload = resolved.clean_payload
        else:
            if not isinstance(payload, dict):
                raise TypeError("Expected a JSON object with state and questions")
            encode_payload = payload

        effective_profile = (
            resolved.effective_profile
            if profile is None
            else normalize_profile(profile, allow_none=False)
        )
        assert effective_profile is not None

        with self._predict_lock:
            try:
                encoded_questions = list(self.processor.encode(encode_payload))
            except InputValidationError:
                raise
            except OSError as exc:
                if type(exc).__name__ == "UnidentifiedImageError":
                    raise InputValidationError("Invalid image data") from exc
                raise

            raw_answers = {}
            tokens = 0
            for qid, question in encoded_questions:
                tokens += question.inputs["input_ids"].numel()
                raw_answers[qid] = self.model(
                    question, encode_payload["questions"][qid].get("criteria")
                )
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
        _resolved: ResolvedRoute | None = None,
    ) -> dict:
        """Return one structured or native answer per question, preserving input order."""
        formatted, profile_meta = self.predict_with_meta(
            payload, profile=profile, resolved=_resolved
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
    cuda_graph="lazy",
    configured_cuda_graph=None,
    defer_warmup=False,
    base_model=MODEL,
    enable_profile_routes=False,
    allow_request_profile=False,
    config_path=None,
    settings_overrides=None,
    calibrator=None,
) -> Predictor:
    """Load a local model.safetensors file or a directory containing it."""
    path = Path(model_path).expanduser()
    if path.is_dir():
        path /= "model.safetensors"
    if not path.is_file() or path.suffix != ".safetensors":
        raise FileNotFoundError(f"Expected a local .safetensors file at {path}")
    target_device = _device(device)
    config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    backbone, head = config["backbone"], config["head"]
    processor = AutoProcessor.from_pretrained(
        _processor_path(path.parent, processor_path), local_files_only=True, trust_remote_code=False
    )
    encoder = DecisionProcessor(processor, backbone, config["codes"], config["settings"], head)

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
        defer_warmup=defer_warmup,
        base_model=base_model,
        enable_profile_routes=enable_profile_routes,
        allow_request_profile=allow_request_profile,
        config_path=config_path,
        settings_overrides=settings_overrides,
        calibrator=calibrator,
    )
