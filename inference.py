"""Run a native SenseNova-Decision or structured JSON request locally with PyTorch."""

import argparse
import json
from pathlib import Path
import sys

from sensenova_decision import (
    DeviceUnavailableError,
    InferenceMemoryError,
    load_model as _load_model,
)
from sensenova_decision.calibration import (
    DEFAULT_BASE_MODEL,
    PROFILE_ALIASES,
    resolve_profile_and_route,
)
from sensenova_decision.coarse_to_fine import (
    DEFAULT_IMAGE_MAX_PIXELS,
    DEFAULT_MAX_EXTRA_FORWARD_PASSES,
    HIGHRES_IMAGE_MAX_PIXELS,
    parse_coarse_to_fine_config,
    validate_c2f_compatibility,
    validate_image_max_pixels,
    validate_max_forward_passes,
)
from sensenova_decision.fast_runtime.constants import (
    BLOCK_BIDIRECTIONAL_MODES,
    DEFAULT_QUANTIZATION_MODE,
    QUANTIZATION_MODES,
    resolve_block_bidirectional_mode,
)


class _TrackExplicitAction(argparse.Action):
    """Record on ``namespace`` whether an option was explicitly parsed by ``argparse``."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_explicit_{self.dest}", True)


class SenseNovaDecisionModel:
    """Keep the original Hugging Face entry point for existing callers."""

    def __init__(
        self,
        model_dir,
        device="auto",
        batch_token_budget=None,
        *,
        processor_path=None,
        profile="raw",
        fast_kernels=True,
        cuda_graph=None,
        configured_cuda_graph=None,
        block_bidirectional="auto",
        configured_block_bidirectional=None,
        quantization=DEFAULT_QUANTIZATION_MODE,
        configured_quantization=None,
        defer_warmup=False,
        base_model=DEFAULT_BASE_MODEL,
        enable_profile_routes=False,
        allow_request_profile=False,
        config_path=None,
        settings_overrides=None,
        calibrator=None,
        image_max_pixels=None,
        coarse_to_fine=None,
        max_forward_passes=None,
    ):
        if batch_token_budget is not None:
            import warnings

            warnings.warn(
                "batch_token_budget is deprecated. Questions now run individually.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.model_dir = Path(model_dir).expanduser().absolute()
        if (
            profile == "raw"
            and fast_kernels is True
            and cuda_graph is None
            and configured_cuda_graph is None
            and block_bidirectional == "auto"
            and configured_block_bidirectional is None
            and quantization == DEFAULT_QUANTIZATION_MODE
            and configured_quantization is None
            and not defer_warmup
            and base_model == DEFAULT_BASE_MODEL
            and not enable_profile_routes
            and not allow_request_profile
            and config_path is None
            and settings_overrides is None
            and calibrator is None
            and image_max_pixels is None
            and coarse_to_fine is None
            and max_forward_passes is None
        ):
            self.native = _load_model(self.model_dir, device, processor_path)
        else:
            self.native = _load_model(
                self.model_dir,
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

    @property
    def model(self):
        return self.native.model

    def predict(
        self,
        payload,
        *,
        profile=None,
        include_profile_meta=False,
        image_max_pixels=None,
        coarse_to_fine=None,
    ):
        kwargs = {}
        if profile is not None:
            kwargs["profile"] = profile
        if include_profile_meta:
            kwargs["include_profile_meta"] = True
        if image_max_pixels is not None:
            kwargs["image_max_pixels"] = image_max_pixels
        if coarse_to_fine is not None:
            kwargs["coarse_to_fine"] = coarse_to_fine
        return self.native.predict(payload, **kwargs)


def load_model(
    model_dir,
    device="auto",
    batch_token_budget=None,
    *,
    processor_path=None,
    profile="raw",
    fast_kernels=True,
    cuda_graph=None,
    configured_cuda_graph=None,
    block_bidirectional="auto",
    configured_block_bidirectional=None,
    quantization=DEFAULT_QUANTIZATION_MODE,
    configured_quantization=None,
    defer_warmup=False,
    base_model=DEFAULT_BASE_MODEL,
    enable_profile_routes=False,
    allow_request_profile=False,
    config_path=None,
    settings_overrides=None,
    calibrator=None,
    image_max_pixels=None,
    coarse_to_fine=None,
    max_forward_passes=None,
):
    return SenseNovaDecisionModel(
        model_dir,
        device,
        batch_token_budget,
        processor_path=processor_path,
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


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--model_path",
        "--model-path",
        "--model",
        default=Path(__file__).absolute().parent,
        type=Path,
        help="Local checkpoint directory or .safetensors file (default: this script's directory)",
    )
    parser.add_argument(
        "--input", type=Path, default=Path("request.json"), help="Request JSON file, or - for stdin"
    )
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout")
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, mps or cpu")
    parser.add_argument(
        "--processor_path",
        "--processor-path",
        type=Path,
        help="Local tokenizer and processor directory for offline use",
    )
    parser.add_argument(
        "--profile",
        action=_TrackExplicitAction,
        default="raw",
        choices=sorted(PROFILE_ALIASES),
        help=(
            "Output profile: raw (alias: default) or decisive (sharp-threshold post-processing; "
            "default: raw). Conflicts with suffix-locked routes are rejected."
        ),
    )
    parser.add_argument(
        "--enable-profile-routes",
        "--enable_profile_routes",
        dest="enable_profile_routes",
        action="store_true",
        help="Accept SenseNova-Decision-raw and SenseNova-Decision-decisive model route names in input JSON",
    )
    parser.add_argument(
        "--allow-request-profile",
        "--allow_request_profile",
        dest="allow_request_profile",
        action="store_true",
        help="Allow an input JSON 'profile' field to select raw or decisive",
    )
    parser.add_argument(
        "--include-profile-meta",
        "--include_profile_meta",
        dest="include_profile_meta",
        action="store_true",
        help="Include 'profile_meta' (effective profile, rules, and config SHA-256) in the output JSON",
    )
    parser.add_argument(
        "--cuda-graph",
        "--cuda_graph",
        dest="cuda_graph",
        default="off",
        choices=["off", "lazy", "auto"],
        help="CUDA Graph capture mode for CLI runs (default: off)",
    )
    parser.add_argument(
        "--block-bidirectional",
        "--block_bidirectional",
        dest="block_bidirectional",
        default="auto",
        choices=list(BLOCK_BIDIRECTIONAL_MODES),
        help=(
            "Block-bidirectional attention for N>=2 questions sharing a state prefix: "
            "auto, on, or off (default: auto; SENSENOVA_BLOCK_BIDIRECTIONAL overrides; "
            "auto stays off on stock unmasked non-causal checkpoints; N=1 always uses "
            "the native path; forcing 'on' applies shared-KV block-bidirectional attention "
            "to N>=2 requests)"
        ),
    )
    parser.add_argument(
        "--no-fast-kernels",
        "--no_fast_kernels",
        dest="no_fast_kernels",
        action="store_true",
        help=(
            "Disable FLA autotuner cache seeding, fused BF16 prefill kernels, and "
            "block-bidirectional attention for N>=2 shared-state questions "
            "(independent of single-question --cuda-graph)"
        ),
    )
    parser.add_argument(
        "--quantization",
        dest="quantization",
        default=DEFAULT_QUANTIZATION_MODE,
        choices=list(QUANTIZATION_MODES),
        help=(
            "Optional GPU quantization mode: none (default BF16), auto (hardware-aware), "
            "nvfp4_fp8down, nvfp4 (sm_120), or fp8 (sm_89+)"
        ),
    )
    parser.add_argument(
        "--image-max-pixels",
        "--image_max_pixels",
        dest="image_max_pixels",
        type=int,
        default=None,
        help=f"Override image pixel budget (default: {DEFAULT_IMAGE_MAX_PIXELS}; up to {HIGHRES_IMAGE_MAX_PIXELS})",
    )
    parser.add_argument(
        "--coarse-to-fine",
        "--coarse_to_fine",
        dest="coarse_to_fine",
        action="store_true",
        help="Enable opt-in whole-image-first two-stage coarse-to-fine localization refinement",
    )
    parser.add_argument(
        "--max-forward-passes",
        "--max_forward_passes",
        dest="max_forward_passes",
        type=int,
        default=None,
        help=(
            "Optional hard cap on total forward passes per request across all questions and refinement "
            f"passes (unset by default: keeps 1 base pass per question and caps optional refinement at {DEFAULT_MAX_EXTRA_FORWARD_PASSES} extra passes)"
        ),
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    explicit_cli_profile = args.profile if getattr(args, "_explicit_profile", False) else None
    try:
        resolved_bb = resolve_block_bidirectional_mode(args.block_bidirectional)
        cli_max_pixels = validate_image_max_pixels(args.image_max_pixels, allow_none=True)
        cli_max_passes = validate_max_forward_passes(args.max_forward_passes, allow_none=True)
        payload = (
            json.load(sys.stdin)
            if args.input == Path("-")
            else json.loads(args.input.read_text(encoding="utf-8"))
        )
        if isinstance(payload, dict):
            if "image_max_pixels" in payload:
                validate_image_max_pixels(payload["image_max_pixels"])
            if "coarse_to_fine" in payload and parse_coarse_to_fine_config(payload["coarse_to_fine"], allow_none=False).enabled:
                validate_c2f_compatibility(payload)
        resolve_profile_and_route(
            payload,
            base_model=DEFAULT_BASE_MODEL,
            default_profile=args.profile,
            enable_profile_routes=args.enable_profile_routes,
            allow_payload_profile=args.allow_request_profile,
            explicit_profile=explicit_cli_profile,
            internal_encode_model=DEFAULT_BASE_MODEL,
        )
        model = load_model(
            args.model_path,
            args.device,
            processor_path=args.processor_path,
            profile=args.profile,
            fast_kernels=not args.no_fast_kernels,
            cuda_graph=args.cuda_graph,
            block_bidirectional=resolved_bb,
            configured_block_bidirectional=args.block_bidirectional,
            quantization=args.quantization,
            enable_profile_routes=args.enable_profile_routes,
            allow_request_profile=args.allow_request_profile,
            image_max_pixels=cli_max_pixels,
            coarse_to_fine=True if args.coarse_to_fine else None,
            max_forward_passes=cli_max_passes,
        )
        prediction = model.predict(
            payload,
            profile=explicit_cli_profile,
            include_profile_meta=args.include_profile_meta,
        )
        result = json.dumps(prediction, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output:
            args.output.write_text(result + "\n", encoding="utf-8")
        else:
            print(result)
    except (OSError, ValueError, TypeError, InferenceMemoryError, DeviceUnavailableError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
