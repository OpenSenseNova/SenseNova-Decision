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
        cuda_graph="lazy",
        configured_cuda_graph=None,
        defer_warmup=False,
        base_model=DEFAULT_BASE_MODEL,
        enable_profile_routes=False,
        allow_request_profile=False,
        config_path=None,
        settings_overrides=None,
        calibrator=None,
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
            and cuda_graph == "lazy"
            and configured_cuda_graph is None
            and not defer_warmup
            and base_model == DEFAULT_BASE_MODEL
            and not enable_profile_routes
            and not allow_request_profile
            and config_path is None
            and settings_overrides is None
            and calibrator is None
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
                defer_warmup=defer_warmup,
                base_model=base_model,
                enable_profile_routes=enable_profile_routes,
                allow_request_profile=allow_request_profile,
                config_path=config_path,
                settings_overrides=settings_overrides,
                calibrator=calibrator,
            )

    @property
    def model(self):
        return self.native.model

    def predict(self, payload, *, profile=None, include_profile_meta=False):
        kwargs = {}
        if profile is not None:
            kwargs["profile"] = profile
        if include_profile_meta:
            kwargs["include_profile_meta"] = True
        return self.native.predict(payload, **kwargs)


def load_model(
    model_dir,
    device="auto",
    batch_token_budget=None,
    *,
    processor_path=None,
    profile="raw",
    fast_kernels=True,
    cuda_graph="lazy",
    configured_cuda_graph=None,
    defer_warmup=False,
    base_model=DEFAULT_BASE_MODEL,
    enable_profile_routes=False,
    allow_request_profile=False,
    config_path=None,
    settings_overrides=None,
    calibrator=None,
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
        defer_warmup=defer_warmup,
        base_model=base_model,
        enable_profile_routes=enable_profile_routes,
        allow_request_profile=allow_request_profile,
        config_path=config_path,
        settings_overrides=settings_overrides,
        calibrator=calibrator,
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
        "--no-fast-kernels",
        "--no_fast_kernels",
        dest="no_fast_kernels",
        action="store_true",
        help="Disable FLA autotuner cache seeding and fused BF16 prefill kernels",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    explicit_cli_profile = args.profile if getattr(args, "_explicit_profile", False) else None
    try:
        payload = (
            json.load(sys.stdin)
            if args.input == Path("-")
            else json.loads(args.input.read_text(encoding="utf-8"))
        )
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
            enable_profile_routes=args.enable_profile_routes,
            allow_request_profile=args.allow_request_profile,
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
