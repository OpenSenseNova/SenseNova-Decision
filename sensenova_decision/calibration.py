"""Output post-processing profiles and shared route resolution for SenseNova-Decision."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import threading
from types import MappingProxyType
from typing import Any, Mapping

from . import InputValidationError

DEFAULT_BASE_MODEL = "SenseNova-Decision"

PROFILE_ALIASES: dict[str, str] = {
    "raw": "raw",
    "default": "raw",
    "decisive": "decisive",
}

NOUL_RULE_ALIASES: dict[str, str] = {
    "binary_threshold_v1": "binary_threshold_v1",
    "floor": "binary_threshold_v1",
    "piecewise_smooth_v1": "piecewise_smooth_v1",
    "smooth": "piecewise_smooth_v1",
    "smooth_deadzone": "piecewise_smooth_v1",
}

DEFAULT_CONFIG_PATH = Path(__file__).with_name("profile_decisive.json")
BOX_PROB_EPS: float = 1e-6
RAW_PROFILE_SHA256: str = hashlib.sha256(
    b'{"box_confidence_rule":"identity","noul_rule":"identity","profile":"raw","schema_version":1}'
).hexdigest()


def normalize_profile(profile: Any, *, allow_none: bool = False) -> str | None:
    """Resolve a profile name to 'raw' or 'decisive'."""
    if profile is None:
        if allow_none:
            return None
        raise InputValidationError("Profile name must be a string, got null/None")
    if isinstance(profile, bool) or not isinstance(profile, str):
        raise InputValidationError(f"Profile name must be a string, got {type(profile).__name__}")
    key = profile.strip().lower()
    canonical = PROFILE_ALIASES.get(key)
    if canonical is None:
        allowed = ", ".join(sorted(PROFILE_ALIASES))
        raise InputValidationError(f"Unsupported profile {profile!r}; expected one of: {allowed}")
    return canonical


def rating_stats(probabilities: Mapping[str, float], mode: str) -> tuple[float, float]:
    """Compute the expected rating level and concentration around the modal level."""
    levels = [(int(key), float(weight)) for key, weight in probabilities.items()]
    center = int(mode)
    n = len(levels)
    mean = math.fsum(level * weight for level, weight in levels)
    if n == 1:
        return mean, 1.0
    distance = math.fsum(weight * abs(level - center) for level, weight in levels)
    midpoint = (n - 1) / 2.0
    uniform = math.fsum(abs(level - midpoint) for level in range(n)) / n
    return mean, max(0.0, 1.0 - distance / uniform)


def _strict_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, got {type(value).__name__}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return fv


def _strict_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean, got {type(value).__name__}")
    return value


def _stable_sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _validate_box_logit_scale(spec: Any) -> dict[str, float] | None:
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError("box_logit_scale must be a JSON object with numeric 'a' and 'b' fields or null")
    if "a" not in spec and "b" not in spec:
        raise ValueError("box_logit_scale must specify 'a' and/or 'b'")
    a = _strict_float(spec["a"], "box_logit_scale.a") if "a" in spec else 1.0
    b = _strict_float(spec["b"], "box_logit_scale.b") if "b" in spec else 0.0
    if a <= 0.0:
        raise ValueError(f"box_logit_scale requires finite a > 0, got a={a!r}")
    return {"a": a, "b": b}


def rescale_box_confidence(
    confidence: Any,
    *,
    a: float = 2.0,
    b: float = 0.0,
    eps: float = BOX_PROB_EPS,
) -> tuple[Any, bool]:
    """Rescale scalar box confidence in logit space without altering coordinates."""
    a_val = _strict_float(a, "a")
    b_val = _strict_float(b, "b")
    eps_val = _strict_float(eps, "eps")
    if a_val <= 0.0 or not (0.0 < eps_val < 0.5):
        raise ValueError("Expected a > 0 and 0 < eps < 0.5")

    if confidence is None or isinstance(confidence, bool):
        return confidence, False
    try:
        p = float(confidence)
    except (TypeError, ValueError):
        return confidence, False
    if not math.isfinite(p):
        return confidence, False
    if a_val == 1.0 and b_val == 0.0:
        return p, False

    p_clamped = min(max(p, eps_val), 1.0 - eps_val)
    logit_p = math.log(p_clamped / (1.0 - p_clamped))
    p_scaled = _stable_sigmoid(a_val * logit_p + b_val)
    return p_scaled, True


_KNOWN_DECISIVE_KEYS = frozenset(
    {
        "profile",
        "schema_version",
        "description",
        "temperature_by_type",
        "noul_rule",
        "noul_mode",
        "threshold",
        "tie_breaks_true",
        "decisive_floor",
        "noul_floor",
        "smooth_gamma",
        "smooth_margin",
        "box_confidence_rule",
        "box_logit_scale",
        "box_calibration",
        "box_logit_scale_path",
        "box_calibrator_path",
    }
)

_LEGACY_KEY_PAIRS: tuple[tuple[str, str], ...] = (
    ("decisive_floor", "noul_floor"),
    ("noul_rule", "noul_mode"),
    ("box_logit_scale", "box_calibration"),
    ("box_logit_scale_path", "box_calibrator_path"),
)


def _validate_settings_layer(layer: Mapping[str, Any], source_label: str) -> dict[str, Any]:
    if not isinstance(layer, Mapping):
        raise ValueError(f"{source_label} must be a JSON object")
    out = dict(layer)
    unknown = sorted(set(out) - _KNOWN_DECISIVE_KEYS)
    if unknown:
        raise ValueError(f"Unknown decisive profile setting(s) in {source_label}: {', '.join(unknown)}")
    for canonical_key, legacy_key in _LEGACY_KEY_PAIRS:
        if canonical_key in out and legacy_key in out:
            raise ValueError(
                f"Conflicting {canonical_key!r} and legacy {legacy_key!r} in {source_label}; specify only one"
            )
    has_inline_box = ("box_logit_scale" in out and out["box_logit_scale"] is not None) or (
        "box_calibration" in out and out["box_calibration"] is not None
    )
    has_path_box = ("box_logit_scale_path" in out and out["box_logit_scale_path"] is not None) or (
        "box_calibrator_path" in out and out["box_calibrator_path"] is not None
    )
    if has_inline_box and has_path_box:
        raise ValueError(
            f"Specify either inline box_logit_scale or box_logit_scale_path in {source_label}, not both"
        )
    return out


def _canonical_sha256(data: Mapping[str, Any]) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_decisive_settings(
    config_path: str | Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load and validate ``decisive`` output profile settings."""
    base_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    raw_bytes = base_path.read_bytes()
    parsed_file = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(parsed_file, dict):
        raise ValueError("Profile settings file must contain a JSON object")
    raw = _validate_settings_layer(parsed_file, "profile settings file")

    has_overrides = overrides is not None and len(overrides) > 0
    if overrides is not None:
        ov_dict = _validate_settings_layer(overrides, "overrides")
        for canonical_key, legacy_key in _LEGACY_KEY_PAIRS:
            if canonical_key in ov_dict:
                raw.pop(legacy_key, None)
            elif legacy_key in ov_dict:
                raw.pop(canonical_key, None)
        if "box_logit_scale_path" in ov_dict or "box_calibrator_path" in ov_dict:
            raw.pop("box_logit_scale", None)
            raw.pop("box_calibration", None)
            if "box_confidence_rule" not in ov_dict:
                raw.pop("box_confidence_rule", None)
        elif "box_logit_scale" in ov_dict or "box_calibration" in ov_dict:
            raw.pop("box_logit_scale_path", None)
            raw.pop("box_calibrator_path", None)
            if "box_confidence_rule" not in ov_dict:
                raw.pop("box_confidence_rule", None)
        raw.update(ov_dict)

    if "profile" in raw:
        declared_profile = raw["profile"]
        if not isinstance(declared_profile, str) or declared_profile.strip().lower() != "decisive":
            raise ValueError(
                f"Decisive profile settings require profile='decisive', got {declared_profile!r}"
            )
    if "schema_version" in raw:
        sv = raw["schema_version"]
        if isinstance(sv, bool) or not isinstance(sv, int) or sv != 1:
            raise ValueError(f"Unsupported decisive profile schema_version {sv!r}; expected integer 1")

    temps = raw.get("temperature_by_type")
    if not isinstance(temps, dict) or set(temps) != {"choice", "noul", "score"}:
        raise ValueError("temperature_by_type must specify choice, noul, and score")
    parsed_temps: dict[str, float] = {}
    for key, val in temps.items():
        fv = _strict_float(val, f"temperature_by_type.{key}")
        if fv <= 0.0:
            raise ValueError(f"Invalid temperature for {key}: {val!r}")
        parsed_temps[key] = fv

    floor_raw = raw["decisive_floor"] if "decisive_floor" in raw else raw.get("noul_floor", 0.801)
    floor = _strict_float(floor_raw, "decisive_floor")
    if not (0.5 < floor < 1.0):
        raise ValueError(f"decisive_floor must lie in (0.5, 1.0), got {floor!r}")

    low_ceiling = round(1.0 - floor, 12)
    threshold = _strict_float(raw.get("threshold", 0.5), "threshold")
    if not (low_ceiling < threshold < floor):
        raise ValueError(
            f"threshold must lie inside ({low_ceiling}, {floor}), got {threshold!r}"
        )
    tie_breaks_true = _strict_bool(raw.get("tie_breaks_true", True), "tie_breaks_true")

    rule_raw = raw["noul_rule"] if "noul_rule" in raw else raw.get("noul_mode", "binary_threshold_v1")
    if not isinstance(rule_raw, str):
        raise ValueError("noul_rule must be a string")
    noul_rule = NOUL_RULE_ALIASES.get(rule_raw.strip().lower())
    if noul_rule is None:
        allowed_rules = ", ".join(sorted(NOUL_RULE_ALIASES))
        raise ValueError(f"Unsupported noul_rule {rule_raw!r}; expected one of: {allowed_rules}")

    smooth_gamma = _strict_float(raw.get("smooth_gamma", 1.5), "smooth_gamma")
    if smooth_gamma <= 0.0:
        raise ValueError(f"smooth_gamma must be positive and finite, got {smooth_gamma!r}")

    max_margin = 0.99 * (1.0 - floor)
    raw_margin = _strict_float(raw.get("smooth_margin", 0.004), "smooth_margin")
    if raw_margin <= 0.0:
        raise ValueError(f"smooth_margin must be positive and finite, got {raw_margin!r}")
    smooth_margin = min(raw_margin, max_margin)

    box_path = raw.get("box_logit_scale_path", raw.get("box_calibrator_path"))
    if box_path is not None and not isinstance(box_path, (str, Path)):
        raise ValueError("box_logit_scale_path must be a string path or null")
    if box_path:
        resolved_box = Path(box_path)
        if not resolved_box.is_absolute():
            resolved_box = (base_path.parent / resolved_box).resolve()
        box_logit_scale = _validate_box_logit_scale(
            json.loads(resolved_box.read_text(encoding="utf-8"))
        )
        has_overrides = True
    elif "box_logit_scale" in raw:
        box_logit_scale = _validate_box_logit_scale(raw.get("box_logit_scale"))
    elif "box_calibration" in raw:
        box_logit_scale = _validate_box_logit_scale(raw.get("box_calibration"))
    else:
        box_logit_scale = None

    is_identity_box = (
        box_logit_scale is None
        or (box_logit_scale["a"] == 1.0 and box_logit_scale["b"] == 0.0)
    )
    box_rule = "identity" if is_identity_box else "logit_scale_v1"
    if "box_confidence_rule" in raw:
        declared_box_rule = raw["box_confidence_rule"]
        if not isinstance(declared_box_rule, str) or declared_box_rule not in ("identity", "logit_scale_v1"):
            raise ValueError(
                f"box_confidence_rule must be 'identity' or 'logit_scale_v1', got {declared_box_rule!r}"
            )
        if declared_box_rule != box_rule:
            raise ValueError(
                f"Declared box_confidence_rule={declared_box_rule!r} conflicts with "
                f"effective box_logit_scale ({box_logit_scale!r} -> {box_rule!r})"
            )

    normalized = {
        "profile": "decisive",
        "schema_version": 1,
        "temperature_by_type": parsed_temps,
        "noul_rule": noul_rule,
        "threshold": threshold,
        "tie_breaks_true": tie_breaks_true,
        "decisive_floor": floor,
        "smooth_gamma": smooth_gamma,
        "smooth_margin": smooth_margin,
        "box_confidence_rule": box_rule,
        "box_logit_scale": None if is_identity_box else box_logit_scale,
    }
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    canonical_sha256 = _canonical_sha256(normalized)
    sha256_source = "canonical_json" if has_overrides else "file_bytes"
    config_sha256 = canonical_sha256 if has_overrides else file_sha256
    normalized["file_sha256"] = file_sha256
    normalized["canonical_sha256"] = canonical_sha256
    normalized["sha256_source"] = sha256_source
    normalized["config_sha256"] = config_sha256
    return normalized


def _scale_probabilities(probabilities: Mapping[str, float], temperature: float) -> dict[str, float]:
    if temperature == 1.0:
        return {k: float(v) for k, v in probabilities.items()}
    inverse = 1.0 / temperature
    powered = {k: max(0.0, float(v)) ** inverse for k, v in probabilities.items()}
    total = math.fsum(powered.values())
    if total <= 0.0 or not math.isfinite(total):
        n = len(probabilities)
        uniform = 1.0 / max(1, n)
        return {k: uniform for k in probabilities}
    return {k: v / total for k, v in powered.items()}


def apply_noul_rule(
    p_true: float,
    *,
    temperature: float = 1.0,
    decisive_floor: float = 0.801,
    threshold: float = 0.5,
    tie_breaks_true: bool = True,
    noul_rule: str = "binary_threshold_v1",
    smooth_gamma: float = 1.5,
    smooth_margin: float = 0.004,
) -> tuple[float, bool]:
    """Apply the configured Noul post-readout decision rule."""
    raw_p = _strict_float(p_true, "noul")
    temp = _strict_float(temperature, "temperature")
    floor = _strict_float(decisive_floor, "decisive_floor")
    thresh = _strict_float(threshold, "threshold")
    ties_true = _strict_bool(tie_breaks_true, "tie_breaks_true")
    gamma = _strict_float(smooth_gamma, "smooth_gamma")
    margin = _strict_float(smooth_margin, "smooth_margin")

    if temp <= 0.0 or not (0.5 < floor < 1.0) or gamma <= 0.0 or margin <= 0.0:
        raise ValueError("Invalid Noul rule numeric parameters")
    low_ceiling = round(1.0 - floor, 12)
    if not (low_ceiling < thresh < floor):
        raise ValueError(f"threshold must lie in ({low_ceiling}, {floor})")

    canonical_rule = NOUL_RULE_ALIASES.get(str(noul_rule).strip().lower())
    if canonical_rule is None:
        raise ValueError(f"Unsupported noul_rule {noul_rule!r}")

    p_clamped = min(1.0, max(0.0, raw_p))
    if temp != 1.0:
        scaled = _scale_probabilities({"true": p_clamped, "false": 1.0 - p_clamped}, temp)
        p_work = scaled["true"]
    else:
        p_work = p_clamped

    if p_work >= floor or p_work <= low_ceiling:
        return p_work, (p_work != raw_p)

    go_upper = (p_work > thresh) or (ties_true and p_work == thresh)
    if canonical_rule == "binary_threshold_v1":
        p_out = floor if go_upper else low_ceiling
    else:
        upper_span = floor - thresh
        lower_span = thresh - low_ceiling
        if floor > 0.80:
            max_ramp = 0.8 * (floor - 0.80)
        else:
            max_ramp = 0.25 * min(upper_span, lower_span)
        ramp = min(margin, max_ramp)
        if go_upper:
            rel = max(0.0, (p_work - thresh) / upper_span) ** gamma
            p_out = (floor - ramp) + ramp * rel
        else:
            rel = max(0.0, (thresh - p_work) / lower_span) ** gamma
            p_out = (low_ceiling + ramp) - ramp * rel
        p_out = min(1.0, max(0.0, p_out))

    return p_out, (p_out != raw_p)


@dataclass(frozen=True)
class ResolvedRoute:
    clean_payload: dict[str, Any]
    response_model: str
    effective_profile: str
    explicit_override: bool
    route_locked_profile: str | None


def build_model_routes(
    base_model: str = DEFAULT_BASE_MODEL,
    *,
    default_profile: str = "raw",
    enable_profile_routes: bool = False,
) -> dict[str, tuple[str, str | None]]:
    """Map exposed model route names to (default_profile, locked_profile)."""
    if not isinstance(base_model, str) or not base_model.strip():
        raise ValueError("base_model must be a non-empty string")
    canonical_default = normalize_profile(default_profile, allow_none=False)
    assert canonical_default is not None
    routes: dict[str, tuple[str, str | None]] = {
        base_model: (canonical_default, None),
    }
    if enable_profile_routes:
        routes[f"{base_model}-raw"] = ("raw", "raw")
        routes[f"{base_model}-decisive"] = ("decisive", "decisive")
    return routes


def format_accepted_models_error(routes: Mapping[str, Any]) -> str:
    names = list(routes.keys())
    if len(names) == 1:
        return f"model must be {names[0]} or omitted"
    joined = ", ".join(names)
    return f"model must be one of {joined}, or omitted"


def resolve_profile_and_route(
    payload: Any,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    default_profile: str = "raw",
    enable_profile_routes: bool = False,
    allow_payload_profile: bool = False,
    explicit_profile: Any = None,
    internal_encode_model: str = DEFAULT_BASE_MODEL,
) -> ResolvedRoute:
    """Validate and resolve the request model route and output profile."""
    if not isinstance(payload, dict):
        raise TypeError("Expected a JSON object with state and questions")

    canonical_default = normalize_profile(default_profile, allow_none=False)
    assert canonical_default is not None
    routes = build_model_routes(
        base_model,
        default_profile=canonical_default,
        enable_profile_routes=enable_profile_routes,
    )

    call_profile = normalize_profile(explicit_profile, allow_none=True)

    payload_profile: str | None = None
    if "profile" in payload:
        if not allow_payload_profile:
            raise InputValidationError(
                "Request 'profile' field is disabled; enable --allow-request-profile "
                "or configure the profile at startup"
            )
        payload_profile = normalize_profile(payload["profile"], allow_none=False)

    if (
        call_profile is not None
        and payload_profile is not None
        and call_profile != payload_profile
    ):
        raise InputValidationError(
            f"Conflicting explicit profile={call_profile!r} and request profile={payload_profile!r}"
        )
    override_profile = call_profile if call_profile is not None else payload_profile

    has_explicit_model = "model" in payload
    if has_explicit_model:
        req_model = payload["model"]
        if not isinstance(req_model, str) or req_model not in routes:
            msg = format_accepted_models_error(routes)
            if (
                isinstance(req_model, str)
                and not enable_profile_routes
                and req_model in (f"{base_model}-raw", f"{base_model}-decisive")
            ):
                msg += " (pass --enable-profile-routes to expose -raw and -decisive routes)"
            raise InputValidationError(msg)
        route_default, locked_profile = routes[req_model]
        if (
            locked_profile is not None
            and override_profile is not None
            and override_profile != locked_profile
        ):
            raise InputValidationError(
                f"Model route {req_model!r} locks profile={locked_profile!r} and "
                f"conflicts with explicit profile={override_profile!r}"
            )
        response_model = req_model
    else:
        route_default = canonical_default
        locked_profile = None
        response_model = base_model

    effective_profile = override_profile if override_profile is not None else route_default
    clean_payload = {k: v for k, v in payload.items() if k != "profile"}
    if has_explicit_model and clean_payload.get("model") != internal_encode_model:
        clean_payload["model"] = internal_encode_model

    return ResolvedRoute(
        clean_payload=clean_payload,
        response_model=response_model,
        effective_profile=effective_profile,
        explicit_override=(override_profile is not None),
        route_locked_profile=locked_profile,
    )


def _freeze_settings(settings: Mapping[str, Any]) -> Mapping[str, Any]:
    frozen = dict(settings)
    if isinstance(frozen.get("temperature_by_type"), Mapping):
        frozen["temperature_by_type"] = MappingProxyType(dict(frozen["temperature_by_type"]))
    if isinstance(frozen.get("box_logit_scale"), Mapping):
        frozen["box_logit_scale"] = MappingProxyType(dict(frozen["box_logit_scale"]))
    return MappingProxyType(frozen)


def headers_from_profile_meta(meta: Mapping[str, Any]) -> dict[str, str]:
    """Build HTTP response headers from an atomic ``profile_meta`` dictionary."""
    headers = {
        "X-SenseNova-Profile": str(meta["profile"]),
        "X-SenseNova-Profile-Config-Sha256": str(meta["config_sha256"]),
    }
    if meta["profile"] == "decisive":
        headers["X-SenseNova-Noul-Rule"] = str(meta["noul_rule"])
        if meta.get("box_confidence_rule") and meta["box_confidence_rule"] != "identity":
            headers["X-SenseNova-Box-Confidence-Rule"] = str(meta["box_confidence_rule"])
    return headers


class ProfileCalibrator:
    """Thread-safe post-readout adapter backed by an immutable startup configuration snapshot."""

    def __init__(
        self,
        profile: str = "raw",
        *,
        config_path: str | Path | None = None,
        settings_overrides: Mapping[str, Any] | None = None,
        preload_decisive: bool = True,
    ) -> None:
        resolved = normalize_profile(profile, allow_none=False)
        assert resolved is not None
        self.profile = resolved
        self._config_path = config_path
        self._overrides = dict(settings_overrides) if settings_overrides else None
        self._settings_lock = threading.Lock()
        self._decisive_settings: Mapping[str, Any] | None = None
        if self.profile == "decisive" or preload_decisive or self._overrides is not None:
            self._decisive_settings = _freeze_settings(
                load_decisive_settings(self._config_path, overrides=self._overrides)
            )

    def _get_decisive_settings(self) -> Mapping[str, Any]:
        cached = self._decisive_settings
        if cached is not None:
            return cached
        with self._settings_lock:
            if self._decisive_settings is None:
                self._decisive_settings = _freeze_settings(
                    load_decisive_settings(self._config_path, overrides=self._overrides)
                )
            return self._decisive_settings

    @staticmethod
    def _meta_from_snapshot(
        active_profile: str,
        settings: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        if active_profile == "raw":
            return {
                "profile": "raw",
                "config_sha256": RAW_PROFILE_SHA256,
                "canonical_sha256": RAW_PROFILE_SHA256,
                "sha256_source": "canonical_json",
                "noul_rule": "identity",
                "box_confidence_rule": "identity",
            }
        assert settings is not None
        return {
            "profile": "decisive",
            "config_sha256": settings["config_sha256"],
            "file_sha256": settings["file_sha256"],
            "canonical_sha256": settings["canonical_sha256"],
            "sha256_source": settings["sha256_source"],
            "noul_rule": settings["noul_rule"],
            "threshold": settings["threshold"],
            "tie_breaks_true": settings["tie_breaks_true"],
            "decisive_floor": settings["decisive_floor"],
            "box_confidence_rule": settings["box_confidence_rule"],
        }

    def describe_profile(self, profile: str | None = None) -> dict[str, Any]:
        """Return auditable metadata and config SHA-256 for ``profile``."""
        active = self.profile if profile is None else normalize_profile(profile, allow_none=False)
        assert active is not None
        settings = None if active == "raw" else self._get_decisive_settings()
        return self._meta_from_snapshot(active, settings)

    def response_headers(self, profile: str | None = None) -> dict[str, str]:
        """Return HTTP response headers describing the effective profile without mutating v1 JSON."""
        return headers_from_profile_meta(self.describe_profile(profile))

    def _apply_answer_with_settings(
        self,
        answer: Mapping[str, Any],
        settings: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        if settings is None:
            return dict(answer)
        temps = settings["temperature_by_type"]
        kind = answer.get("type")

        if kind == "noul":
            raw_p = _strict_float(answer["noul"], "noul")
            p_out, _ = apply_noul_rule(
                raw_p,
                temperature=temps["noul"],
                decisive_floor=settings["decisive_floor"],
                threshold=settings["threshold"],
                tie_breaks_true=settings["tie_breaks_true"],
                noul_rule=settings["noul_rule"],
                smooth_gamma=settings["smooth_gamma"],
                smooth_margin=settings["smooth_margin"],
            )
            out = dict(answer)
            out["noul"] = p_out
            out["raw_noul"] = raw_p
            out["noul_rule"] = settings["noul_rule"]
            out["threshold"] = settings["threshold"]
            out["tie_breaks_true"] = settings["tie_breaks_true"]
            out["decisive_floor"] = settings["decisive_floor"]
            return out

        if kind in ("choice", "score"):
            temp = temps[kind]
            if temp == 1.0:
                return dict(answer)
            probs = _scale_probabilities(answer["probabilities"], temp)
            mode = max(probs, key=probs.get)
            out = dict(answer)
            out["raw_probabilities"] = {k: float(v) for k, v in answer["probabilities"].items()}
            out["probabilities"] = probs
            if kind == "choice":
                n = len(probs)
                out["choice"] = mode
                out["confidence"] = 1.0 if n == 1 else max(0.0, (n * probs[mode] - 1.0) / (n - 1.0))
            else:
                score_val, conf = rating_stats(probs, mode)
                out["score"] = score_val
                out["confidence"] = conf
            return out

        if kind in ("bbox", "box"):
            box_spec = settings.get("box_logit_scale")
            if box_spec is None:
                return dict(answer)
            raw_conf = answer.get("confidence")
            scaled_conf, applied = rescale_box_confidence(
                raw_conf,
                a=box_spec["a"],
                b=box_spec["b"],
            )
            out = dict(answer)
            if applied:
                out["confidence"] = scaled_conf
                out["raw_confidence"] = float(raw_conf)
                out["confidence_type"] = "logit_scaled_iou"
                out["confidence_rule"] = settings["box_confidence_rule"]
            return out

        return dict(answer)

    def apply_answer(
        self,
        answer: Mapping[str, Any],
        *,
        profile: str | None = None,
    ) -> dict[str, Any]:
        active = self.profile if profile is None else normalize_profile(profile, allow_none=False)
        assert active is not None
        settings = None if active == "raw" else self._get_decisive_settings()
        return self._apply_answer_with_settings(answer, settings)

    def apply_answers_with_meta(
        self,
        answers: Mapping[str, Mapping[str, Any]],
        *,
        profile: str | None = None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        """Atomically apply ``profile`` and return ``(transformed_answers, profile_meta)`` from one snapshot."""
        active = self.profile if profile is None else normalize_profile(profile, allow_none=False)
        assert active is not None
        settings = None if active == "raw" else self._get_decisive_settings()
        meta = self._meta_from_snapshot(active, settings)
        if settings is None:
            return {qid: dict(ans) for qid, ans in answers.items()}, meta
        return {qid: self._apply_answer_with_settings(ans, settings) for qid, ans in answers.items()}, meta

    def apply_answers(
        self,
        answers: Mapping[str, Mapping[str, Any]],
        *,
        profile: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        transformed, _ = self.apply_answers_with_meta(answers, profile=profile)
        return transformed
