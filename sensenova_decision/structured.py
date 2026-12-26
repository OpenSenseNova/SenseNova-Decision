"""SenseNova-Decision structured JSON conversion shared by local entry points. No model dependencies."""

from __future__ import annotations

import base64
import binascii
from copy import deepcopy
import math
import re

from . import InputValidationError

_MIB = 1 << 20
_CONTENT = (str, dict, list)


MODEL = "SenseNova-Decision"


def image_reference(number: int) -> str:
    """Render the one-based position of an image already present in the prompt."""
    return f"[Image {number} above]"


def question_map(payload: dict) -> dict:
    """Require named questions at the shared JSON boundary."""
    entries = payload.get("questions")
    if isinstance(entries, dict) and entries:
        return entries
    raise InputValidationError("questions must be a nonempty object")


def is_structured(payload) -> bool:
    """Use structured JSON by default and preserve native media requests."""
    if not isinstance(payload, dict):
        return False
    if payload.get("model", MODEL) != MODEL:
        raise InputValidationError(f"model must be {MODEL} or omitted")
    if payload.keys() & {"images", "image", "videos", "files", "audio"}:
        return False
    questions = payload.get("questions")
    if isinstance(questions, dict):
        questions = questions.values()
    elif not isinstance(questions, list):
        return True
    return not any(isinstance(q, dict) and q.get("type") in ("bbox", "temporal_grounding")
                   for q in questions)


def _check_png(raw):
    # Pillow can decode a truncated PNG without checking every chunk CRC or IEND.
    data = memoryview(raw)
    start = 8
    while start + 12 <= len(data):
        length = int.from_bytes(data[start : start + 4], "big")
        kind = data[start + 4 : start + 8]
        end = start + 8 + length
        if end + 4 > len(data) or binascii.crc32(data[start + 4 : end]) != int.from_bytes(
            data[end : end + 4], "big"
        ):
            raise InputValidationError("Damaged PNG image chunk")
        if kind == b"acTL":
            raise InputValidationError("Structured assets require still images")
        if kind == b"IEND" and length == 0:
            return
        start = end + 4
    raise InputValidationError("Missing PNG image end marker")


def _image(asset):
    if not isinstance(asset, dict) or asset.get("type", "image") != "image":
        raise InputValidationError("Structured assets must be image objects")
    if "part" in asset:
        raise InputValidationError("Multipart assets require HTTP. Use data_base64 and format for JSON")
    fmt, data = asset.get("format"), asset.get("data_base64")
    if fmt not in ("png", "jpg", "jpeg") or not isinstance(data, str) or not data:
        raise InputValidationError("Image assets require data_base64 and a png, jpg or jpeg format")
    if len(data) % 4:
        raise InputValidationError("Invalid image data_base64 padding")
    if len(data) > 4 * ((16 * _MIB + 2) // 3):
        raise InputValidationError("Image asset exceeds 16 MiB")
    try:
        raw = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise InputValidationError("Invalid image data_base64") from exc
    if len(raw) > 16 * _MIB:
        raise InputValidationError("Image asset exceeds 16 MiB")
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        _check_png(raw)
        mime = "png"
    elif raw.startswith(b"\xff\xd8\xff"):
        if b"\xff\xd9" not in raw:
            raise InputValidationError("Missing JPEG image end marker")
        mime = "jpeg"
    else:
        raise InputValidationError("Expected PNG or JPEG image bytes")
    return f"data:image/{mime};base64,{data}", len(raw)


class _Assets:
    """Expand literal references in JSON values in the order read by the model."""

    def __init__(self, assets, context_limit):
        self.context_limit = context_limit
        self.sources = {}
        self.used = set()
        self.expanded_bytes = 0
        key_bytes = total = 0
        for key, asset in assets.items():
            if not isinstance(key, str) or not key.strip() or len(key.encode()) > 1024:
                raise InputValidationError("Asset IDs must be nonblank and at most 1024 UTF-8 bytes")
            key_bytes += len(key.encode())
            if key_bytes > 65536:
                raise InputValidationError("Asset IDs exceed 65536 UTF-8 bytes in total")
            self.sources[key] = _image(asset)
            total += self.sources[key][1]
            if total > 32 * _MIB:
                raise InputValidationError("Image assets exceed 32 MiB in total")
        # Longest match at the leftmost position also gives exact values precedence.
        keys = sorted(assets, key=len, reverse=True)
        self.pattern = re.compile("|".join(map(re.escape, keys))) if keys else None

    def expand(self, value, images, depth=0):
        if depth > 64:
            raise InputValidationError("Structured content exceeds 64 nesting levels")
        if isinstance(value, dict):
            if not all(isinstance(k, str) for k in value):
                raise InputValidationError("Structured object keys must be strings")
            return {k: self.expand(v, images, depth + 1) for k, v in value.items()}
        if isinstance(value, list):
            return [self.expand(v, images, depth + 1) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            raise InputValidationError("Structured content requires finite numbers")
        if not isinstance(value, str):
            return value

        # Only matched references can insert a model image slot. Keep literal
        # native tags in the user's text distinct from generated placeholders.
        parts = []
        start = 0
        if self.pattern:
            for match in self.pattern.finditer(value):
                key = match[0]
                source, size = self.sources[key]
                self.expanded_bytes += size
                if self.expanded_bytes > 32 * _MIB:
                    raise InputValidationError("Expanded image assets exceed 32 MiB")
                if self.context_limit is not None and len(images) >= self.context_limit:
                    raise InputValidationError("Image references exceed the context limit")
                images.append(source)
                self.used.add(key)
                parts.append(value[start : match.start()].replace("<image>", "＜image＞"))
                parts.append("<image>")
                start = match.end()
        parts.append(value[start:].replace("<image>", "＜image＞"))
        return "".join(parts)


def _question(q, assets, images):
    if not isinstance(q, dict):
        raise InputValidationError("Each structured question must be an object")
    kind = q.get("type")
    query = q.get("instructions")
    if query is not None and not isinstance(query, _CONTENT):
        raise InputValidationError("instructions must be a string, object, array or null")
    query = assets.expand(query if query is not None else "", images)
    criteria = q.get("criteria")
    if kind == "box":
        if "criteria" in q:
            raise InputValidationError("box does not accept criteria")
        if len(images) != 1:
            raise InputValidationError("box requires exactly one image reference in state or instructions")
        if isinstance(query, str) and not query.strip():
            query = "Locate the target object."
        return {"type": "bbox", "instructions": query, "image": 0}
    if kind == "choice":
        if not isinstance(criteria, dict) or not 1 <= len(criteria) <= 255:
            raise InputValidationError("choice requires an object with 1..255 options")
    elif kind == "score":
        if not isinstance(criteria, list) or not 1 <= len(criteria) <= 10:
            raise InputValidationError("score requires an array of 1..10 levels")
    elif kind == "noul":
        if criteria is None:
            criteria = {}
        if not isinstance(criteria, dict) or criteria.keys() - {"true", "false"}:
            raise InputValidationError("noul criteria may only contain true and false")
    else:
        raise InputValidationError("Structured question type must be choice, score, noul or box")

    values = criteria.values() if isinstance(criteria, dict) else criteria
    if any(not isinstance(v, _CONTENT) and (v is not None or kind == "score") for v in values):
        raise InputValidationError(f"Invalid {kind} criteria description")
    criteria = assets.expand(criteria, images)
    if kind == "noul":
        # Defaults are not part of the user's text and cannot reference assets.
        criteria.setdefault("true", "Yes")
        criteria.setdefault("false", "No")
    return {"type": kind, "instructions": query, "criteria": criteria}


def normalize_request(payload: dict, *, context_limit=None) -> dict:
    """Translate structured JSON to native types with a separate image list on each question.

    State is expanded once. Question-local images follow the shared ones, and
    every occurrence owns a slot including repeated references to the same file.
    """
    if not isinstance(payload, dict):
        raise TypeError("Expected a JSON object with state and questions")
    if not is_structured(payload):
        if "assets" in payload:
            raise InputValidationError("Do not mix assets with native media or localization questions")
        return payload
    if not isinstance(payload.get("state"), _CONTENT):
        raise InputValidationError("Structured state must be a string, object or array")
    questions = question_map(payload)
    if "assets" in payload and (not isinstance(payload["assets"], dict) or not payload["assets"]):
        raise InputValidationError("assets must be a nonempty object")
    assets = _Assets(payload.get("assets", {}), context_limit)
    shared = []
    state = assets.expand(payload["state"], shared)
    normalized = {}
    for key, q in questions.items():
        if not isinstance(key, str):
            raise InputValidationError("Structured question names must be strings")
        images = shared.copy()
        question = _question(q, assets, images)
        if images:
            question["images"] = images
        normalized[key] = question
    if assets.sources.keys() - assets.used:
        raise InputValidationError("Unreferenced asset in structured request")
    return {"state": state, "questions": normalized}


def format_response(payload: dict, result: dict) -> dict:
    """Restore wire-level coordinates and the original, unexpanded score legend."""
    if not is_structured(payload):
        return result
    answers = {}
    for key, q in payload["questions"].items():
        answer = result["answers"][key]
        kind = q["type"]
        if kind == "box":
            box = answer["bbox"]
            answers[key] = {
                "type": "box",
                "box": {"top": box["y1"], "bottom": box["y2"], "left": box["x1"], "right": box["x2"]},
                "confidence": answer.get("confidence"),
            }
            if "raw_confidence" in answer:
                answers[key]["raw_confidence"] = answer["raw_confidence"]
            if "confidence_rule" in answer:
                answers[key]["confidence_type"] = answer.get("confidence_type", "logit_scaled_iou")
                answers[key]["confidence_rule"] = answer["confidence_rule"]
        elif kind == "noul":
            answers[key] = {"type": "noul", "noul": answer["noul"]}
            for meta_key in ("raw_noul", "noul_rule", "threshold", "tie_breaks_true", "decisive_floor"):
                if meta_key in answer:
                    answers[key][meta_key] = answer[meta_key]
        else:
            answers[key] = {name: answer[name] for name in ("type", kind, "probabilities", "confidence")}
            if kind == "score":
                answers[key]["legend"] = {str(i): deepcopy(v) for i, v in enumerate(q["criteria"])}
            if "raw_probabilities" in answer:
                answers[key]["raw_probabilities"] = dict(answer["raw_probabilities"])
    return {
        "model": MODEL,
        "answers": answers,
        "usage": {name: result["usage"][name] for name in ("input_tokens", "output_tokens")},
    }
