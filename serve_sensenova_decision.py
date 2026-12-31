#!/usr/bin/env python3
"""Serve local SenseNova-Decision GGUF or Safetensors weights over HTTP."""
import argparse
import base64
import binascii
from email import message_from_bytes, policy
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
import zlib

from decision_openapi import IMAGE_HEADER, MODEL, build_spec
from sensenova_decision import (
    DeviceUnavailableError,
    InferenceMemoryError,
    InputValidationError,
    is_unrecoverable_device_error,
)
from sensenova_decision.calibration import (
    PROFILE_ALIASES,
    ProfileCalibrator,
    build_model_routes,
    headers_from_profile_meta,
    normalize_profile,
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
    WARMUP_GRAPH_BUCKETS,
    resolve_block_bidirectional_mode,
    resolve_cuda_graph_mode,
    resolve_quantization_mode,
)
from sensenova_decision.structured import image_reference, is_structured

ROOT = Path(__file__).absolute().parent.resolve()
ENDPOINTS = ("/v1/decisions", "/v1/systemone", "/v1/decide")
SAFETENSORS_MODEL = "sensenova-decision-4b"
LAUNCH = ["cmd.exe", "/d", "/c", "run.cmd"] if os.name == "nt" else [str(ROOT / "run.sh")]
logger = logging.getLogger("sensenova_decision")
_OOM_HTTP_DETAIL = (
    "Out of memory during inference. Shorten the input or reduce the media size. "
    "Lower SENSENOVA_DECISION_MAX_CTX before loading the model to reject oversized requests earlier."
)


class _TrackExplicitAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_explicit_{self.dest}", True)


class RequestError(Exception):
    def __init__(self, status, message, *, request_id=None):
        super().__init__(message)
        self.status = status
        self.request_id = request_id


def finite_number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Expected finite JSON numbers")
    return result


def check_nesting(value, depth=0):
    if isinstance(value, (dict, list)):
        if depth >= 64:
            raise ValueError("Structured requests allow at most 64 nesting levels")
        for item in value.values() if isinstance(value, dict) else value:
            check_nesting(item, depth + 1)


def local_media(source, kind, root, limit):
    """Allow only regular media files under the selected directory, after resolving links."""
    path = source.get("path") if isinstance(source, dict) else source
    if not isinstance(path, str) or path.startswith("data:"):
        return source
    formats = {"image": (".jpg", ".jpeg", ".png", ".webp"), "video": (".mp4", ".mov", ".webm", ".mkv")}
    if ":" in path and not (os.name == "nt" and re.match(r"^[A-Za-z]:[\\/]", path)):
        raise ValueError("Remote media URLs are not supported")
    if Path(path).suffix.lower() not in formats[kind]:
        raise ValueError("Unsupported media file type")
    try:
        base = root or ROOT
        allowed = root or (ROOT / "examples/assets")
        resolved = (base / path).resolve(strict=True)
        resolved.relative_to(allowed)
        if not resolved.is_file():
            raise ValueError
        with resolved.open("rb") as stream:
            data = stream.read(limit + 1)
    except (ValueError, OSError, RuntimeError) as error:
        raise ValueError("Media path must be a readable file in the configured media directory") from error
    if len(data) > limit:
        raise RequestError(413, "Media file too large")
    result = dict(source) if isinstance(source, dict) else {}
    result.pop("path", None)
    result.update(data_base64=base64.b64encode(data).decode("ascii"), format=resolved.suffix[1:].lower())
    return result


def _media_url_and_size(source, kind, parts):
    if isinstance(source, dict):
        raw_fmt = source.get("format")
        if raw_fmt is not None and not isinstance(raw_fmt, str):
            raise ValueError("Invalid media format")
        fmt = raw_fmt or ("png" if kind == "image" else "mp4")
        if "part" in source:
            name = source["part"]
            if not isinstance(name, str) or name not in parts:
                raise ValueError("Missing multipart media field")
            data = base64.b64encode(parts[name]).decode("ascii")
        elif "data_base64" in source or "base64" in source:
            data = source.get("data_base64", source.get("base64"))
        else:
            data = None
        if data is not None:
            if not isinstance(data, str):
                raise ValueError("Expected Base64 text")
            source = data if data.startswith("data:") else f"data:{kind}/{fmt};base64,{data}"
        else:
            source = source.get("data", source.get("url", source.get("image_url")))
            if isinstance(source, dict):
                source = source.get("url")
    if not isinstance(source, str) or not source.startswith(f"data:{kind}/"):
        raise ValueError(f"Expected an inline {kind} data URL or a multipart upload")
    header, _, data = source.partition(",")
    if not header.endswith(";base64") or not data:
        raise ValueError(f"Invalid {kind} data URL")
    try:
        size = len(base64.b64decode(data, validate=True))
    except binascii.Error as error:
        raise ValueError(f"Invalid {kind} Base64 data") from error
    return source, size


def media_url(source, kind, parts):
    return _media_url_and_size(source, kind, parts)[0]


def video_input(source, parts):
    if isinstance(source, dict):
        if any(k in source for k in ("start", "end", "crop", "start_time", "end_time")):
            raise ValueError("Expected the complete video")
        if "frames" in source:
            if any(k in source for k in ("data", "part", "data_base64", "base64")):
                raise ValueError("Supply only one video source")
            frames, stamps = source["frames"], source.get("timestamps")
            if (not isinstance(frames, list) or not isinstance(stamps, list)
                    or type(source.get("duration")) not in (float, int)
                    or not all(type(t) in (int, float) for t in stamps)):
                raise ValueError("Expected frames, timestamps and duration")
            return {"frames": [media_url(frame, "image", parts) for frame in frames],
                    "timestamps": stamps, "duration": source["duration"]}
    video = {"data": media_url(source, "video", parts)}
    if isinstance(source, dict) and "duration" in source:
        if type(source["duration"]) not in (int, float):
            raise ValueError("Video duration must be a number")
        video["duration"] = source["duration"]
    return video


def asset_inputs(state, assets):
    if not isinstance(assets, dict) or not all(isinstance(v, dict) for v in assets.values()):
        raise ValueError("Expected assets keyed by ID")
    order = []
    videos = [v for v in assets.values() if v.get("type") == "video"]

    def replace(match):
        key = match.group(1)
        if key not in assets:
            raise ValueError("Unknown asset ID")
        if assets[key].get("type") == "video":
            return ""
        if key in order:
            return image_reference(order.index(key) + 1)
        order.append(key)
        return "<image>"

    if isinstance(state, str):
        state = re.sub(r"<(?:asset|image|video):([^>]+)>", replace, state)
    remaining = [k for k, v in assets.items() if v.get("type") != "video" and k not in order]
    if order and remaining:
        state += "\n<image>" * len(remaining)
    return state, [assets[k] for k in order + remaining], videos


_IMAGE_TAG_RE = re.compile(r"<image:(\d+)>")
_VIDEO_TAG_RE = re.compile(r"<video:(\d+)>")


def _check_native_media_aliases(value, image_count, video_count):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    for match in _IMAGE_TAG_RE.finditer(text):
        if not 1 <= int(match[1]) <= image_count:
            raise ValueError("Image index outside the supplied images")
    for match in _VIDEO_TAG_RE.finditer(text):
        if not 1 <= int(match[1]) <= video_count:
            raise ValueError("Video index outside the supplied videos")


def questions_for(payload, legacy):
    raw = payload.get("questions")
    shorthand = legacy or "questions" not in payload
    if shorthand:
        options = payload.get("options")
        if (
            not isinstance(options, list)
            or not 2 <= len(options) <= 255
            or not all(isinstance(opt, str) for opt in options)
        ):
            raise ValueError("Provide questions or at least two options")
        for field in ("question", "instructions"):
            if field in payload and payload[field] is not None and not isinstance(payload[field], str):
                raise ValueError(f"{field} must be a string")
        raw = {"q0": {"type": "choice", "instructions": payload.get("question") or payload.get("instructions") or "",
                      "criteria": {f"option_{i}": value for i, value in enumerate(options)}}}
    if not isinstance(raw, (list, dict)) or not raw:
        raise ValueError("Expected a nonempty questions object or array")
    normalized = {}
    box_ids = set()
    for key, item in (raw.items() if isinstance(raw, dict) else enumerate(raw)):
        if not isinstance(item, dict):
            raise ValueError("Each question must be an object")
        if isinstance(raw, list):
            raw_id = item.get("name") if item.get("name") is not None else item.get("id")
            if raw_id is not None and not isinstance(raw_id, str):
                raise ValueError("Question IDs must be strings")
            key = raw_id or f"q{key}"
        if not isinstance(key, str) or not key or key in normalized:
            raise ValueError("Question IDs must be nonempty and unique")
        q = dict(item)
        kind = q.get("type")
        if not isinstance(kind, str) or not kind:
            raise ValueError("Question type must be a nonempty string")
        if "instructions" in q and q["instructions"] is not None and not isinstance(q["instructions"], (str, dict, list)):
            raise ValueError("instructions must be a string, object, array or null")
        if kind == "predicate":
            q["type"] = "noul"
        elif kind == "box":
            q["type"] = "bbox"
            box_ids.add(key)
        elif kind == "choice":
            for alias in ("criteria", "options", "choices"):
                if alias in q and q[alias] is not None and not isinstance(q[alias], (dict, list)):
                    raise ValueError(f"choice {alias} must be an object or array")
            criteria = q.get("criteria") or q.get("options") or q.get("choices")
            if isinstance(criteria, list):
                choices = {}
                for i, entry in enumerate(criteria):
                    label, value = str(i), entry
                    if isinstance(entry, dict):
                        raw_label = entry.get("value", entry.get("label", i))
                        if not isinstance(raw_label, (str, int)) or isinstance(raw_label, bool):
                            raise ValueError("Choice option label must be a string or integer")
                        label = str(raw_label)
                        desc = entry.get("description")
                        if desc is not None and not isinstance(desc, (str, dict, list)):
                            raise ValueError("Invalid choice option description")
                        value = desc or label
                    elif not isinstance(entry, (str, dict, list)):
                        raise ValueError("Invalid choice option")
                    if not label or label in choices:
                        raise ValueError("Duplicate choice label")
                    choices[label] = value
                criteria = choices
            q["criteria"] = criteria
        elif kind == "score" and "criteria" not in q:
            levels = q.get("levels")
            if levels is not None and not isinstance(levels, list):
                raise ValueError("score levels must be an array")
            if isinstance(levels, list):
                parsed = []
                for i, v in enumerate(levels):
                    if isinstance(v, dict):
                        desc = v.get("description", v.get("label", str(i)))
                        if not isinstance(desc, (str, dict, list)):
                            raise ValueError("Invalid score level")
                        parsed.append(desc)
                    elif isinstance(v, (str, dict, list)):
                        parsed.append(v)
                    else:
                        raise ValueError("Invalid score level")
                q["criteria"] = parsed
        normalized[key] = q
    return normalized, shorthand, box_ids


def normalize(payload, parts, legacy=False, media_root=None, limit=256 << 20):
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")
    if payload.keys() & {"audio", "files"}:
        raise ValueError("Unsupported media field")
    if "image" in payload and "images" in payload:
        raise ValueError("Use image or images separately")
    questions, shorthand, box_ids = questions_for(payload, legacy)
    state = payload.get("state", payload.get("input", ""))
    if not isinstance(state, (str, dict, list)):
        raise ValueError("state must be a string, object or array")
    images = payload.get("images", [payload["image"]] if "image" in payload else [])
    videos = payload.get("videos", [])
    if "assets" in payload:
        assets = payload["assets"]
        if not isinstance(assets, dict) or not assets:
            raise ValueError("Expected assets keyed by ID")
        if images or videos:
            raise ValueError("Use assets or images/videos separately")
        state, images, videos = asset_inputs(state, assets)
        # Preserve the original asset-only box convention. Mixed requests
        # explicitly choose a coordinate format for each question.
        if not box_ids:
            box_ids = {key for key, q in questions.items() if q.get("type") == "bbox"}
    if not isinstance(images, list) or not isinstance(videos, list) or (images and videos):
        raise ValueError("Use one of the images or videos arrays")
    if len(videos) > 1:
        raise RequestError(422, "At most one video per request")
    _check_native_media_aliases(state, len(images), len(videos))
    for q in questions.values():
        if "instructions" in q and q["instructions"] is not None:
            _check_native_media_aliases(q["instructions"], len(images), len(videos))
        if "criteria" in q and q["criteria"] is not None:
            _check_native_media_aliases(q["criteria"], len(images), len(videos))
    request = {"state": state, "questions": questions}
    if images or "images" in payload:
        remaining = limit
        request["images"] = []
        for item in images:
            source = local_media(item, "image", media_root, remaining)
            url, size = _media_url_and_size(source, "image", parts)
            remaining -= size
            if remaining < 0:
                raise RequestError(413, "Combined image data exceeds the request size limit")
            request["images"].append(url)
    if videos or "videos" in payload:
        request["videos"] = [video_input(local_media(item, "video", media_root, limit), parts)
                             for item in videos]
    if "image_max_pixels" in payload:
        request["image_max_pixels"] = validate_image_max_pixels(payload["image_max_pixels"])
    if "coarse_to_fine" in payload:
        if parse_coarse_to_fine_config(payload["coarse_to_fine"], allow_none=False).enabled:
            validate_c2f_compatibility(request)
        request["coarse_to_fine"] = payload["coarse_to_fine"]
    return request, shorthand, box_ids


def structured_request(payload, parts):
    """Resolve uploads once. The inference backend binds image references per question."""
    if any(k in payload for k in ("images", "image", "videos")):
        raise ValueError("Use assets or native media separately.")
    if "image_max_pixels" in payload:
        validate_image_max_pixels(payload["image_max_pixels"])
    if "coarse_to_fine" in payload and parse_coarse_to_fine_config(payload["coarse_to_fine"], allow_none=False).enabled:
        validate_c2f_compatibility(payload)
    if "assets" not in payload:
        if parts:
            raise ValueError("Unexpected multipart file")
        return payload
    assets = payload["assets"]
    if not isinstance(assets, dict) or not assets:
        raise ValueError("Expected a nonempty assets object")
    remaining = dict(parts)
    resolved = {}
    for key, item in assets.items():
        if not isinstance(item, dict):
            raise ValueError("Expected image asset objects")
        if "part" in item:
            item = dict(item)
            name = item.pop("part")
            if not isinstance(name, str) or name not in remaining:
                raise ValueError("Missing or reused multipart image")
            data = remaining.pop(name)
            item.setdefault("format", "png" if data.startswith(b"\x89PNG") else "jpeg")
            item["data_base64"] = base64.b64encode(data).decode("ascii")
        resolved[key] = item
    if remaining:
        raise ValueError("Unreferenced multipart image")
    return dict(payload, assets=resolved)


def format_result(result, model, elapsed, shorthand, box_ids, legacy):
    result["model"] = model
    result["wall_ms"] = round(elapsed * 1000, 3)
    for key, answer in result["answers"].items():
        if key in box_ids and answer["type"] == "bbox":
            coords = answer.pop("bbox")
            answer.pop("coordinate_format", None)
            answer.update(type="box", box=dict(left=coords["x1"], top=coords["y1"],
                                               right=coords["x2"], bottom=coords["y2"]))
        if answer["type"] == "temporal_grounding":
            start, end = answer["segment"]
            answer.update(start_time=start, end_time=end, time_segment=dict(start=start, end=end, unit="seconds"))
    if shorthand:
        answer = result["answers"]["q0"]
        probs = answer["probabilities"]
        result.update(choice=answer["choice"], choice_index=list(probs).index(answer["choice"]),
                      probabilities=list(probs.values()))
    if legacy:
        del result["answers"]
    return result


# Keep the public sample independent of any local edits to request.json.
ROUTING_EXAMPLE = {
    "state": "包裹外包装完好，条码可正常读取。订单收件城市为杭州，面单上的收件城市为苏州。",
    "questions": {
        "route": {
            "type": "choice",
            "instructions": "包裹破损时需重新包装。包装完好时，若面单与订单的收件城市不一致，需人工复核，否则正常分拣。这个包裹应如何处理？",
            "criteria": {
                "sort": "正常分拣",
                "review": "人工复核",
                "repack": "重新包装"
            }
        }
    }
}


def is_http_structured_request(payload, *, legacy=False):
    structured = is_structured(payload) and not legacy
    if structured and "assets" not in payload:
        questions = payload.get("questions")
        structured = isinstance(questions, dict) and not any(
            isinstance(q, dict) and (
                q.get("type") == "predicate"
                or (q.get("type") == "choice" and
                    (isinstance(q.get("criteria"), list) or "options" in q or "choices" in q))
                or (q.get("type") == "score" and "levels" in q)
            ) for q in questions.values()
        )
    return structured


class Backend:
    def __init__(self, args):
        self.name = args.model_name
        self.primary_model = self.name
        self.media_root = args.media_root
        self.limit = args.max_request_mib << 20
        self.lock = threading.Lock()
        self.model_routes = build_model_routes(
            self.primary_model,
            default_profile="raw",
            enable_profile_routes=False,
        )
        self.allowed_models = set(self.model_routes)
        self.calibrator = ProfileCalibrator("raw")

    def models_payload(self):
        return [{"name": self.name}]

    def available(self):
        return True

    def health_payload(self):
        return {"status": "ok"}

    def warmup(self):
        self.predict(ROUTING_EXAMPLE, {})

    def resolve_route(self, payload):
        return resolve_profile_and_route(
            payload,
            base_model=self.primary_model,
            default_profile="raw",
            enable_profile_routes=False,
            allow_payload_profile=False,
            internal_encode_model=MODEL,
        )

    def predict_with_headers(self, payload, parts, legacy=False, *, resolved=None):
        try:
            if resolved is None:
                resolved = self.resolve_route(payload)
            clean_payload = resolved.clean_payload
            if clean_payload.keys() & {"image_max_pixels", "coarse_to_fine"}:
                raise InputValidationError("image_max_pixels and coarse_to_fine require the --safetensors backend")
            structured = is_http_structured_request(clean_payload, legacy=legacy)
            if structured:
                request = structured_request(clean_payload, parts)
            else:
                request, shorthand, box_ids = normalize(
                    clean_payload, parts, legacy, self.media_root, self.limit
                )
        except RequestError:
            raise
        except (InputValidationError, ValueError, RecursionError) as error:
            raise RequestError(400, str(error)[:512]) from error
        start = time.perf_counter()
        try:
            with self.lock:
                result = self.infer(request)
        except InputValidationError as error:
            raise RequestError(400, str(error)[:512]) from error
        if structured:
            if resolved.response_model != MODEL:
                result = dict(result, model=resolved.response_model)
            return result, self.calibrator.response_headers("raw")
        formatted = format_result(
            result,
            resolved.response_model,
            time.perf_counter() - start,
            shorthand,
            box_ids,
            legacy,
        )
        return formatted, self.calibrator.response_headers("raw")

    def response_headers_for(self, payload):
        resolved = self.resolve_route(payload)
        return self.calibrator.response_headers(resolved.effective_profile)

    def predict(self, payload, parts, legacy=False):
        result, _ = self.predict_with_headers(payload, parts, legacy=legacy)
        return result


class SafetensorsWorker(Backend):
    def __init__(self, args):
        super().__init__(args)
        from sensenova_decision import load_model
        from sensenova_decision.fast_runtime.executor import (
            SingleThreadInferenceExecutor,
            resolve_target_device,
        )

        resolved_profile = normalize_profile(getattr(args, "profile", "raw"), allow_none=False)
        assert resolved_profile is not None
        self.profile = resolved_profile
        raw_graph_arg = getattr(args, "cuda_graph", None)
        effective_raw_graph = "auto" if raw_graph_arg is None else raw_graph_arg
        self.configured_cuda_graph = resolve_cuda_graph_mode(effective_raw_graph, env={})
        self.cuda_graph = resolve_cuda_graph_mode(effective_raw_graph)
        if hasattr(args, "_explicit_cuda_graph"):
            self._cli_explicit_cuda_graph = bool(getattr(args, "_explicit_cuda_graph", False))
        else:
            self._cli_explicit_cuda_graph = raw_graph_arg not in (None, "auto")
        raw_quant_arg = getattr(args, "quantization", DEFAULT_QUANTIZATION_MODE)
        self.configured_quantization = resolve_quantization_mode(raw_quant_arg, env={})
        self.quantization = resolve_quantization_mode(raw_quant_arg)
        raw_bb_arg = getattr(args, "block_bidirectional", "auto")
        self.configured_block_bidirectional = resolve_block_bidirectional_mode(raw_bb_arg, env={})
        self.block_bidirectional = resolve_block_bidirectional_mode(raw_bb_arg)
        self.fast_kernels = not bool(getattr(args, "no_fast_kernels", False))
        self.enable_profile_routes = bool(getattr(args, "enable_profile_routes", False))
        self.allow_request_profile = bool(getattr(args, "allow_request_profile", False))
        self.image_max_pixels = validate_image_max_pixels(getattr(args, "image_max_pixels", None), allow_none=True)
        self.coarse_to_fine_enabled = bool(getattr(args, "coarse_to_fine", False))
        self.max_forward_passes = validate_max_forward_passes(
            getattr(args, "max_forward_passes", None), allow_none=True
        )
        self.primary_model = getattr(args, "model_name", MODEL) or MODEL
        self.name = self.primary_model

        self.model_routes = build_model_routes(
            self.primary_model,
            default_profile=self.profile,
            enable_profile_routes=self.enable_profile_routes,
        )
        self.allowed_models = set(self.model_routes)
        shared_calibrator = ProfileCalibrator(
            self.profile,
            config_path=getattr(args, "profile_config", None),
            preload_decisive=True,
        )
        self.calibrator = shared_calibrator

        logger.info("Startup [1/4]: resolving target device (requested=%s).", getattr(args, "device", "auto"))
        target_device = resolve_target_device(getattr(args, "device", "auto"))
        self._health_lock = threading.Lock()
        self._runtime_snapshot = {}
        self._fatal_fault = None
        self.model = None
        logger.info("Startup [2/4]: initializing inference executor (device=%s).", target_device)
        self.executor = SingleThreadInferenceExecutor(
            device=target_device,
            use_cuda_stream=(target_device.type == "cuda"),
        )
        try:
            logger.info("Startup [3/4]: loading Safetensors checkpoint on worker thread.")
            self.model = self.executor.submit(
                self._load_and_snapshot,
                load_model,
                args,
                target_device,
                shared_calibrator,
            )
            if isinstance(getattr(self.model, "calibrator", None), ProfileCalibrator):
                self.calibrator = self.model.calibrator
        except BaseException:
            self.executor.close()
            raise

    def _refresh_snapshot_on_worker_thread(self):
        status_fn = getattr(getattr(self, "model", None), "runtime_status", None)
        if callable(status_fn):
            snap = status_fn()
            with self._health_lock:
                self._runtime_snapshot = dict(snap)

    def _load_and_snapshot(self, load_model_fn, args, target_device, shared_calibrator):
        dev_arg = getattr(target_device, "type", str(target_device))
        if getattr(target_device, "index", None) is not None:
            dev_arg = f"{dev_arg}:{target_device.index}"
        cuda_graph_arg = (
            None
            if (self.quantization != DEFAULT_QUANTIZATION_MODE and not self._cli_explicit_cuda_graph)
            else self.cuda_graph
        )
        loaded = load_model_fn(
            args.safetensors,
            dev_arg,
            args.processor_path,
            profile=self.profile,
            fast_kernels=self.fast_kernels,
            cuda_graph=cuda_graph_arg,
            configured_cuda_graph=self.configured_cuda_graph,
            block_bidirectional=self.block_bidirectional,
            configured_block_bidirectional=self.configured_block_bidirectional,
            quantization=self.quantization,
            configured_quantization=self.configured_quantization,
            defer_warmup=True,
            base_model=self.primary_model,
            enable_profile_routes=self.enable_profile_routes,
            allow_request_profile=self.allow_request_profile,
            calibrator=shared_calibrator,
            image_max_pixels=self.image_max_pixels,
            coarse_to_fine=self.coarse_to_fine_enabled,
            max_forward_passes=self.max_forward_passes,
        )
        status_fn = getattr(loaded, "runtime_status", None)
        if callable(status_fn):
            snap = status_fn()
            with self._health_lock:
                self._runtime_snapshot = dict(snap)
            # Sync resolved CUDA Graph modes when quantization deferred graph selection
            # (covers active quantization defaulting to "off", env-only SENSENOVA_CUDA_GRAPH
            # overrides keeping configured_mode="off", and BF16 fallback preserving "auto").
            if cuda_graph_arg is None:
                cg_snap = snap.get("cuda_graph")
                if isinstance(cg_snap, dict):
                    if cg_snap.get("mode"):
                        self.cuda_graph = str(cg_snap["mode"])
                    if cg_snap.get("configured_mode"):
                        self.configured_cuda_graph = str(cg_snap["configured_mode"])
            bb_info = snap.get("block_bidirectional")
            if isinstance(bb_info, dict):
                summary_line = (
                    "Block-bidirectional runtime: "
                    f"configured={bb_info.get('configured_mode', self.configured_block_bidirectional)} "
                    f"effective={bb_info.get('mode', self.block_bidirectional)} "
                    f"enabled={bool(bb_info.get('enabled', False))} "
                    f"reason={bb_info.get('reason', 'unknown')} "
                    f"source={bb_info.get('capability_source', 'model_config')}."
                )
                logger.info("%s", summary_line)
                print(summary_line, file=sys.stderr, flush=True)
                if bb_info.get("reason") == "enabled_opt_in":
                    logger.warning(
                        "Block-bidirectional attention is forced 'on' for N>=2 multi-question "
                        "requests on a non-causal checkpoint (state tokens no longer attend to "
                        "question tokens on Full-Attention layers; N=1 stays on the native path)."
                    )
        return loaded

    def available(self):
        return (
            self._fatal_fault is None
            and self.model is not None
            and bool(getattr(self.executor, "is_alive", False))
        )

    def models_payload(self):
        if not self.enable_profile_routes and self.profile == "raw":
            return [{"name": self.primary_model}]
        return [
            {"name": route_name, "profile": route_profile}
            for route_name, (route_profile, _) in self.model_routes.items()
        ]

    def health_payload(self):
        if not self.available():
            raise RuntimeError(self._fatal_fault or "worker_unavailable")
        with self._health_lock:
            runtime = dict(self._runtime_snapshot)
        cuda_graph_info = dict(
            runtime.get(
                "cuda_graph",
                {
                    "mode": self.cuda_graph,
                    "configured_mode": self.configured_cuda_graph,
                    "enabled": False,
                },
            )
        )
        cuda_graph_info["configured_mode"] = cuda_graph_info.get(
            "configured_mode", self.configured_cuda_graph
        )
        cuda_graph_info["executor_alive"] = bool(getattr(self.executor, "is_alive", False))
        cuda_graph_info["executor_tasks"] = self.executor.tasks_executed
        fla_info = {
            k: v
            for k, v in dict(runtime.get("fla_fast_path", {})).items()
            if k != "probe_error"
        }
        return {
            "status": "ok",
            "default_profile": self.profile,
            "enable_profile_routes": self.enable_profile_routes,
            "allow_request_profile": self.allow_request_profile,
            "models": self.models_payload(),
            "fla_fast_path": fla_info,
            "prefill_fusion": dict(runtime.get("prefill_fusion", {})),
            "quantization": dict(
                runtime.get(
                    "quantization",
                    {
                        "requested_mode": self.quantization,
                        "configured_mode": self.configured_quantization,
                        "active_mode": "none",
                        "enabled": False,
                    },
                )
            ),
            "cuda_graph": cuda_graph_info,
            "block_bidirectional": dict(
                runtime.get(
                    "block_bidirectional",
                    {
                        "mode": self.block_bidirectional,
                        "configured_mode": self.configured_block_bidirectional,
                        "enabled": False,
                    },
                )
            ),
            "fp32_heads": dict(runtime.get("fp32_heads", {})),
            "readout_precision": dict(runtime.get("readout_precision", {})),
            "image_max_pixels": runtime.get("image_max_pixels", self.image_max_pixels or DEFAULT_IMAGE_MAX_PIXELS),
            "coarse_to_fine": dict(
                runtime.get(
                    "coarse_to_fine",
                    parse_coarse_to_fine_config(
                        self.coarse_to_fine_enabled,
                        default_coarse_max_pixels=self.image_max_pixels or DEFAULT_IMAGE_MAX_PIXELS,
                    ).to_dict(),
                )
            ),
            "max_forward_passes": runtime.get("max_forward_passes", self.max_forward_passes),
        }

    def warmup(self):
        logger.info("Startup [4/4]: running initial routing warmup and CUDA Graph pre-capture.")
        super().warmup()
        if self.cuda_graph == "auto":
            warmup_fn = getattr(self.model, "warmup_cuda_graphs", None)
            if callable(warmup_fn):
                def _warm():
                    res = warmup_fn(WARMUP_GRAPH_BUCKETS)
                    self._refresh_snapshot_on_worker_thread()
                    return res

                self.executor.submit(_warm)
        else:
            self.executor.submit(self._refresh_snapshot_on_worker_thread)

    def resolve_route(self, payload):
        return resolve_profile_and_route(
            payload,
            base_model=self.primary_model,
            default_profile=self.profile,
            enable_profile_routes=self.enable_profile_routes,
            allow_payload_profile=self.allow_request_profile,
            internal_encode_model=MODEL,
        )

    def infer(self, request, *, resolved=None, structured=False):
        if not self.available():
            raise RequestError(503, "Inference worker unavailable")

        def _call():
            predict_meta_fn = getattr(self.model, "predict_with_meta", None)
            if callable(predict_meta_fn):
                out, meta = predict_meta_fn(request, resolved=resolved)
            else:
                eff_profile = resolved.effective_profile if resolved is not None else None
                raw_out = self.model.predict(
                    request,
                    profile=eff_profile,
                    include_profile_meta=True,
                )
                out = dict(raw_out)
                meta = out.pop("profile_meta", None)
                if meta is None:
                    meta = self.calibrator.describe_profile(eff_profile)
            self._refresh_snapshot_on_worker_thread()
            return out, meta

        try:
            return self.executor.submit(_call)
        except RequestError:
            raise
        except InputValidationError as error:
            message = str(error)
            if not structured and any(
                term in message for term in ("exceed", "too many", "supports at most")
            ):
                raise RequestError(422, message) from error
            raise RequestError(400, message[:512]) from error
        except InferenceMemoryError as error:
            req_id = uuid.uuid4().hex[:12]
            print(f"Request {req_id} exhausted memory: {error}", file=sys.stderr)
            raise RequestError(500, _OOM_HTTP_DETAIL, request_id=req_id) from error
        except Exception as error:
            if type(error).__name__ == "UnidentifiedImageError":
                raise RequestError(400, "Invalid image data") from error
            if is_unrecoverable_device_error(error):
                self._fatal_fault = "unrecoverable_device_error"
            req_id = uuid.uuid4().hex[:12]
            print(
                f"Request {req_id} failed ({type(error).__name__}): {error}",
                file=sys.stderr,
            )
            raise RequestError(500, "Internal server error", request_id=req_id) from error

    def predict_with_headers(self, payload, parts, legacy=False, *, resolved=None):
        if not self.available():
            raise RequestError(503, "Inference worker unavailable")
        try:
            if resolved is None:
                resolved = self.resolve_route(payload)
            clean_payload = resolved.clean_payload
            response_model = resolved.response_model

            structured = is_http_structured_request(clean_payload, legacy=legacy)
            if structured:
                request = structured_request(clean_payload, parts)
            else:
                request, shorthand, box_ids = normalize(
                    clean_payload, parts, legacy, self.media_root, self.limit
                )
        except RequestError:
            raise
        except (InputValidationError, ValueError, RecursionError) as error:
            raise RequestError(400, str(error)[:512]) from error
        start = time.perf_counter()
        with self.lock:
            result, profile_meta = self.infer(
                request,
                resolved=resolved,
                structured=structured,
            )
        headers = headers_from_profile_meta(profile_meta)
        if structured:
            result = dict(result)
            result["model"] = response_model
            return result, headers
        formatted = format_result(
            result,
            response_model,
            time.perf_counter() - start,
            shorthand,
            box_ids,
            legacy,
        )
        return formatted, headers

    def predict(self, payload, parts, legacy=False):
        result, _ = self.predict_with_headers(payload, parts, legacy=legacy)
        return result

    def close(self):
        with self.lock:
            model = self.model
            self.model = None
            if model is not None and callable(getattr(model, "close", None)):
                try:
                    self.executor.submit(model.close)
                except Exception as exc:
                    print(f"Warning: model cleanup raised {type(exc).__name__}: {exc}", file=sys.stderr)
        if getattr(self, "executor", None) is not None:
            try:
                self.executor.close()
            except Exception as exc:
                print(f"Warning: executor shutdown raised {type(exc).__name__}: {exc}", file=sys.stderr)


class Worker(Backend):
    """Keep one GGUF process. Serialize a complete write/read pair under the backend lock."""
    def __init__(self, args):
        super().__init__(args)
        env = os.environ.copy()
        if args.model_dir:
            env["SENSENOVA_DECISION_MODEL"] = str((args.model_dir / "model.gguf").resolve())
        elif env.get("SENSENOVA_DECISION_MODEL"):
            env["SENSENOVA_DECISION_MODEL"] = str(Path(env["SENSENOVA_DECISION_MODEL"]).resolve())
        self.process = subprocess.Popen(LAUNCH + ["--worker"], cwd=ROOT, env=env, text=True,
                                        encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RequestError(503, "Inference process exited. Check the server log.")
        try:
            return json.loads(line)
        except ValueError as error:
            req_id = uuid.uuid4().hex[:12]
            print(f"Request {req_id} invalid worker response: {error}", file=sys.stderr)
            raise RequestError(500, "Invalid inference response", request_id=req_id) from error

    def warmup(self):
        if not self.read().get("ready"):
            raise RuntimeError("Expected a ready signal from the inference process")
        super().warmup()

    def available(self):
        return self.process.poll() is None

    def infer(self, request):
        line = json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if not self.available():
            raise RequestError(503, "Inference process unavailable")
        try:
            self.process.stdin.write(line + "\n")
            self.process.stdin.flush()
            result = self.read()
        except BrokenPipeError as error:
            raise RequestError(503, "Inference process unavailable") from error
        if "error" in result:
            if result.get("status") != 400:
                req_id = uuid.uuid4().hex[:12]
                print(f"Request {req_id} worker error: {result['error']}", file=sys.stderr)
                if result.get("code") == "out_of_memory":
                    raise RequestError(500, _OOM_HTTP_DETAIL, request_id=req_id)
                raise RequestError(500, "Inference failed", request_id=req_id)
            message = result["error"]
            if not is_structured(request) and any(term in message for term in ("exceed", "too many", "supports at most")):
                raise RequestError(422, message)
            raise InputValidationError(message)
        return result

    def close(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


def openapi(worker=None):
    if isinstance(worker, Backend):
        routes = worker.model_routes
        allowed_models = tuple(routes) if routes else (MODEL,)
        return build_spec(
            ROUTING_EXAMPLE,
            ENDPOINTS,
            allowed_models=allowed_models,
            base_model=getattr(worker, "primary_model", allowed_models[0]),
            default_profile=getattr(worker, "profile", "raw"),
            enable_profile_routes=bool(getattr(worker, "enable_profile_routes", False)),
            allow_request_profile=bool(getattr(worker, "allow_request_profile", False)),
        )
    return build_spec(ROUTING_EXAMPLE, ENDPOINTS, allowed_models=(MODEL,))


class DecisionHTTPServer(ThreadingHTTPServer):
    request_queue_size = 64


class Handler(BaseHTTPRequestHandler):
    timeout = 60
    server_version = MODEL
    sys_version = ""

    def send_json(self, status, result, extra_headers=None):
        body = json.dumps(result, ensure_ascii=True, allow_nan=False).encode("ascii")
        self.close_connection = True
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            if status == 503:
                self.send_header("Retry-After", "1")
            if extra_headers:
                for hdr_key, hdr_val in extra_headers.items():
                    self.send_header(hdr_key, hdr_val)
            self.end_headers()
            self.wfile.write(body)
            if status in (413, 503) and self.command == "POST":
                # Keep a client still uploading from losing the error to a TCP reset.
                self.connection.shutdown(socket.SHUT_WR)
                self.connection.settimeout(0.25)
                deadline = time.monotonic() + 0.25
                while time.monotonic() < deadline and self.rfile.read1(65536):
                    pass
        except OSError:
            pass

    def read_body(self):
        limit = self.server.limit
        transfer = self.headers.get("Transfer-Encoding", "").lower()
        if transfer:
            if transfer != "chunked" or "Content-Length" in self.headers:
                raise ValueError("Invalid transfer encoding")
            data = bytearray()
            while True:
                line = self.rfile.readline(1024)
                if not line.endswith(b"\r\n"):
                    raise ValueError("Invalid chunk header")
                size = int(line.split(b";", 1)[0], 16)
                if size < 0:
                    raise ValueError("Invalid chunk length")
                if len(data) + size > limit:
                    raise RequestError(413, "Request too large")
                if size == 0:
                    break
                data.extend(self.rfile.read(size))
                if self.rfile.read(2) != b"\r\n":
                    raise ValueError("Incomplete chunk")
        else:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0:
                raise ValueError("Empty request body")
            if size > limit:
                raise RequestError(413, "Request too large")
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("Incomplete request body")
        encoded_length = len(data)
        encoding = self.headers.get("Content-Encoding", "identity").lower()
        if encoding == "zstd":
            try:
                import zstandard
            except ImportError as error:
                raise RequestError(415, "Install zstandard to read zstd requests") from error
            try:
                decompressor = zstandard.ZstdDecompressor(max_window_size=8192)
                with decompressor.stream_reader(data) as stream:
                    data = stream.read(limit + 1)
            except zstandard.ZstdError as error:
                raise ValueError("Invalid zstd payload") from error
            if len(data) > limit:
                raise RequestError(413, "Decompressed request too large")
        elif encoding in ("gzip", "x-gzip"):
            try:
                with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
                    data = stream.read(limit + 1)
            except (OSError, EOFError, zlib.error) as error:
                raise ValueError("Invalid gzip payload") from error
            if len(data) > limit:
                raise RequestError(413, "Decompressed request too large")
        elif encoding != "identity":
            raise RequestError(415, "Unsupported content encoding")
        size = max(encoded_length, len(data))
        parts = {}
        multipart_request_first = True
        if self.headers.get_content_type() == "multipart/form-data":
            header = self.headers["Content-Type"].encode("latin1")
            msg = message_from_bytes(b"Content-Type: " + header + b"\r\n\r\n" + data, policy=policy.default)
            data = b""
            for item in msg.iter_parts():
                key = item.get_param("name", header="content-disposition")
                value = item.get_payload(decode=True)
                if not key or not value or key in parts:
                    raise ValueError("Missing or duplicate multipart field")
                if key in ("request", "body", "json") and not data:
                    multipart_request_first = key == "request" and not parts
                    data = value
                else:
                    parts[key] = value
            if not data:
                raise ValueError("Missing multipart request field")
        elif "Content-Type" in self.headers and self.headers.get_content_type() != "application/json":
            raise RequestError(415, "Expected application/json or multipart/form-data")
        payload = json.loads(data.decode("utf-8"), parse_float=finite_number, parse_constant=finite_number)
        if not isinstance(payload, dict):
            raise RequestError(400, "Expected a JSON object")
        self._resolved_route = None
        check_payload = payload
        worker = getattr(self.server, "worker", None)
        if isinstance(worker, Backend):
            self._resolved_route = worker.resolve_route(payload)
            check_payload = self._resolved_route.clean_payload
        if is_structured(check_payload):
            if not multipart_request_first:
                raise ValueError("The first Structured multipart field must be named request")
            if size > 32 << 20:
                raise RequestError(413, "Structured request exceeds 32 MiB")
            check_nesting(payload)
            questions = payload.get("questions")
            box = isinstance(questions, dict) and any(
                isinstance(q, dict) and q.get("type") == "box" for q in questions.values())
            if box or "assets" in payload:
                # Existing clients may send the original opt-in header.
                values = self.headers.get_all(IMAGE_HEADER, []) + self.headers.get_all(
                    "TypeSafe-Danger-Zone-Images", [])
                if not values or any(value != "true" for value in values):
                    raise ValueError(f"Set {IMAGE_HEADER}: true for image assets and box questions")
        return payload, parts

    def do_GET(self):
        path = self.path.partition("?")[0].rstrip("/")
        worker = self.server.worker
        if path == "/health":
            if not worker.available():
                body = {"status": "unavailable"}
                reason = getattr(worker, "_fatal_fault", None)
                if reason:
                    body["reason"] = str(reason)
                return self.send_json(503, body)
            try:
                payload = worker.health_payload() if isinstance(worker, Backend) else {"status": "ok"}
            except RuntimeError:
                body = {"status": "unavailable"}
                reason = getattr(worker, "_fatal_fault", None)
                if reason:
                    body["reason"] = str(reason)
                return self.send_json(503, body)
            return self.send_json(200, payload)
        if path == "/v1/models":
            models = worker.models_payload() if isinstance(worker, Backend) else [{"name": worker.name}]
            return self.send_json(200, {"models": models})
        if path == "/docs":
            return self.send_json(200, openapi(worker))
        if path in ENDPOINTS:
            return self.send_json(405, {"detail": "Use POST"})
        self.send_json(404, {"detail": "Not found"})

    def do_POST(self):
        path = self.path.partition("?")[0].rstrip("/")
        if path not in ENDPOINTS:
            return self.send_json(404, {"detail": "Not found"})
        if not self.server.slots.acquire(blocking=False):
            return self.send_json(503, {"detail": "Request queue full"})
        try:
            try:
                payload, parts = self.read_body()
            except RequestError:
                raise
            except (ValueError, RecursionError) as error:
                raise RequestError(400, str(error)[:512]) from error
            worker = self.server.worker
            cached_route = getattr(self, "_resolved_route", None)
            if isinstance(worker, Backend) and "predict" not in getattr(worker, "__dict__", {}):
                result, resp_headers = worker.predict_with_headers(
                    payload,
                    parts,
                    legacy=path == "/v1/decide",
                    resolved=cached_route,
                )
            else:
                result = worker.predict(payload, parts, legacy=path == "/v1/decide")
                resp_headers = (
                    worker.calibrator.response_headers(cached_route.effective_profile)
                    if (isinstance(worker, Backend) and cached_route is not None)
                    else None
                )
            self.send_json(200, result, extra_headers=resp_headers)
        except RequestError as error:
            detail = str(error)
            if error.status == 422:
                detail = [{"loc": ["body"], "msg": detail, "type": "value_error"}]
            body = {"detail": detail}
            req_id = error.request_id
            if error.status >= 500 and error.status != 503 and not req_id:
                req_id = uuid.uuid4().hex[:12]
            extra = None
            if req_id:
                body["request_id"] = req_id
                extra = {"X-SenseNova-Request-Id": req_id}
            self.send_json(error.status, body, extra_headers=extra)
        except TimeoutError:
            self.send_json(408, {"detail": "Request timed out"})
        except Exception as error:
            req_id = uuid.uuid4().hex[:12]
            print(f"Request {req_id} failed ({type(error).__name__}): {error}", file=sys.stderr)
            self.send_json(
                500,
                {"detail": "Internal server error", "request_id": req_id},
                extra_headers={"X-SenseNova-Request-Id": req_id},
            )
        finally:
            self.server.slots.release()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--api", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18777)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--model-dir", type=Path, help="Directory containing model.gguf")
    weights.add_argument("--safetensors", type=Path, help="Use a local model.safetensors file or directory")
    parser.add_argument("--device", default="auto", help="Safetensors device, e.g. cuda, mps or cpu")
    parser.add_argument("--processor-path", type=Path, help="Local Safetensors processor directory")
    parser.add_argument(
        "--model-name",
        action=_TrackExplicitAction,
        default=MODEL,
        choices=[MODEL, SAFETENSORS_MODEL],
        help=f"Base served model name (default: {MODEL})",
    )
    parser.add_argument(
        "--profile",
        action=_TrackExplicitAction,
        default="raw",
        choices=sorted(PROFILE_ALIASES),
        help="Safetensors default output profile: raw (alias: default) or decisive (default: raw)",
    )
    parser.add_argument(
        "--enable-profile-routes",
        action="store_true",
        help="Also expose <model-name>-raw and <model-name>-decisive routes on Safetensors endpoints",
    )
    parser.add_argument(
        "--cuda-graph",
        action=_TrackExplicitAction,
        default="auto",
        choices=["auto", "lazy", "off"],
        help=(
            "Safetensors single-question CUDA Graph mode (default: auto for BF16, pre-warmed "
            "before binding the HTTP port; defaults to off when quantization is active unless explicitly set)"
        ),
    )
    parser.add_argument(
        "--block-bidirectional",
        action=_TrackExplicitAction,
        default="auto",
        choices=list(BLOCK_BIDIRECTIONAL_MODES),
        help=(
            "Safetensors block-bidirectional attention for N>=2 questions sharing a state prefix: "
            "auto, on, or off (default: auto; SENSENOVA_BLOCK_BIDIRECTIONAL overrides; "
            "auto stays off on stock unmasked non-causal checkpoints; N=1 always uses the "
            "native path; forcing 'on' applies shared-KV block-bidirectional attention to N>=2 requests)"
        ),
    )
    parser.add_argument(
        "--no-fast-kernels",
        action="store_true",
        help=(
            "Disable Safetensors FLA autotuner cache seeding, fused BF16 prefill kernels, and "
            "block-bidirectional attention for N>=2 shared-state questions "
            "(independent of single-question --cuda-graph)"
        ),
    )
    parser.add_argument(
        "--quantization",
        action=_TrackExplicitAction,
        default=DEFAULT_QUANTIZATION_MODE,
        choices=list(QUANTIZATION_MODES),
        help=(
            "Optional Safetensors GPU quantization mode: none (default BF16), auto, "
            "nvfp4_fp8down, nvfp4 (sm_120), or fp8 (sm_89+)"
        ),
    )
    parser.add_argument(
        "--allow-request-profile",
        action="store_true",
        help="Allow per-request 'profile' field override on Safetensors HTTP endpoints",
    )
    parser.add_argument(
        "--image-max-pixels",
        type=int,
        default=None,
        help=f"Safetensors default image pixel budget (default: {DEFAULT_IMAGE_MAX_PIXELS}; up to {HIGHRES_IMAGE_MAX_PIXELS})",
    )
    parser.add_argument(
        "--coarse-to-fine",
        action="store_true",
        help="Enable opt-in whole-image-first two-stage coarse-to-fine localization refinement by default",
    )
    parser.add_argument(
        "--max-forward-passes",
        type=int,
        default=None,
        help=(
            "Optional hard cap on total forward passes per request across all questions and refinement "
            f"passes (unset by default: keeps 1 base pass per question and caps optional refinement at {DEFAULT_MAX_EXTRA_FORWARD_PASSES} extra passes)"
        ),
    )
    parser.add_argument("--media-root", type=Path, help="Restrict server-side media paths to this directory")
    parser.add_argument("--max-request-mib", type=int, default=256)
    parser.add_argument("--max-inflight", type=int, default=64)
    parser.add_argument("--ready-file", type=Path, help="Write readiness metadata after warmup")
    args = parser.parse_args(argv)
    explicit_profile = bool(getattr(args, "_explicit_profile", False))
    explicit_cuda_graph = bool(getattr(args, "_explicit_cuda_graph", False))
    explicit_block_bidirectional = bool(getattr(args, "_explicit_block_bidirectional", False))
    explicit_quantization = bool(getattr(args, "_explicit_quantization", False))
    # A standalone Safetensors snapshot ships without the GGUF launcher.
    if (args.safetensors is None and args.model_dir is None
            and not (ROOT / Path(LAUNCH[-1]).name).exists() and (ROOT / "model.safetensors").is_file()):
        args.safetensors = ROOT
    if not args.safetensors and (args.processor_path or args.device != "auto"):
        parser.error("--processor-path and --device require --safetensors")
    if not args.safetensors and (
        explicit_profile
        or explicit_cuda_graph
        or explicit_block_bidirectional
        or explicit_quantization
        or args.profile != "raw"
        or args.quantization != DEFAULT_QUANTIZATION_MODE
        or args.enable_profile_routes
        or args.no_fast_kernels
        or args.allow_request_profile
        or args.image_max_pixels is not None
        or args.coarse_to_fine
        or args.max_forward_passes is not None
        or args.model_name != MODEL
    ):
        parser.error(
            "--profile, --enable-profile-routes, --cuda-graph, --block-bidirectional, --no-fast-kernels, --quantization, "
            "--allow-request-profile, --image-max-pixels, --coarse-to-fine, --max-forward-passes "
            "and non-default --model-name require --safetensors"
        )
    if args.safetensors:
        try:
            resolve_block_bidirectional_mode(args.block_bidirectional)
        except InputValidationError as exc:
            parser.error(str(exc))
    if args.image_max_pixels is not None:
        try:
            validate_image_max_pixels(args.image_max_pixels)
        except ValueError as error:
            parser.error(str(error))
    if args.max_forward_passes is not None:
        try:
            validate_max_forward_passes(args.max_forward_passes)
        except ValueError as error:
            parser.error(str(error))
    if not 0 <= args.port <= 65535 or args.max_request_mib < 1 or args.max_inflight < 1:
        parser.error("Expected a valid port and positive request limits")
    if args.media_root:
        args.media_root = args.media_root.resolve()
        if not args.media_root.is_dir():
            parser.error("Expected a directory for --media-root")
    return args


def create_worker(args):
    return SafetensorsWorker(args) if args.safetensors else Worker(args)


def main():
    args = parse_args()
    if args.ready_file:
        try:
            args.ready_file.unlink(missing_ok=True)
        except OSError:
            pass
    worker = create_worker(args)
    try:
        worker.warmup()
        with DecisionHTTPServer((args.host, args.port), Handler) as server:
            server.slots = threading.BoundedSemaphore(args.max_inflight)
            server.worker = worker
            server.limit = worker.limit
            ready = {
                "event": "ready",
                "host": args.host,
                "port": server.server_port,
                "model": getattr(worker, "primary_model", args.model_name),
                "pid": os.getpid(),
            }
            if args.ready_file:
                args.ready_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = args.ready_file.with_name(f".{args.ready_file.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(ready) + "\n", encoding="utf-8")
                os.replace(tmp, args.ready_file)
            print(json.dumps(ready), flush=True)

            def stop(*_):
                threading.Thread(target=server.shutdown, daemon=True).start()

            signal.signal(signal.SIGINT, stop)
            signal.signal(signal.SIGTERM, stop)
            server.serve_forever()
    finally:
        worker.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (DeviceUnavailableError, OSError, RequestError, RuntimeError, ValueError) as error:
        sys.exit(f"Cannot start service: {error}")
