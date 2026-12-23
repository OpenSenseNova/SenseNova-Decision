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
import zlib

from decision_openapi import IMAGE_HEADER, MODEL, build_spec
from sensenova_decision import InferenceMemoryError
from sensenova_decision.structured import image_reference, is_structured

ROOT = Path(__file__).absolute().parent.resolve()
ENDPOINTS = ("/v1/decisions", "/v1/systemone", "/v1/decide")
LAUNCH = ["cmd.exe", "/d", "/c", "run.cmd"] if os.name == "nt" else [str(ROOT / "run.sh")]


class RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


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
        fmt = source.get("format") or ("png" if kind == "image" else "mp4")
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
                    or not isinstance(source.get("duration"), (float, int))
                    or not all(isinstance(t, (int, float)) for t in stamps)):
                raise ValueError("Expected frames, timestamps and duration")
            return {"frames": [media_url(frame, "image", parts) for frame in frames],
                    "timestamps": stamps, "duration": source["duration"]}
    video = {"data": media_url(source, "video", parts)}
    if isinstance(source, dict) and "duration" in source:
        if not isinstance(source["duration"], (int, float)):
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


def questions_for(payload, legacy):
    raw = payload.get("questions")
    shorthand = legacy or "questions" not in payload
    if shorthand:
        options = payload.get("options")
        if not isinstance(options, list) or len(options) < 2:
            raise ValueError("Provide questions or at least two options")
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
            key = str(item.get("name") or item.get("id") or f"q{key}")
        if not key or key in normalized:
            raise ValueError("Question IDs must be nonempty and unique")
        q = dict(item)
        kind = q.get("type")
        if kind == "predicate":
            q["type"] = "noul"
        elif kind == "box":
            q["type"] = "bbox"
            box_ids.add(key)
        elif kind == "choice":
            criteria = q.get("criteria") or q.get("options") or q.get("choices")
            if isinstance(criteria, list):
                choices = {}
                for i, entry in enumerate(criteria):
                    label, value = str(i), entry
                    if isinstance(entry, dict):
                        label = str(entry.get("value", entry.get("label", i)))
                        value = entry.get("description") or label
                    if label in choices:
                        raise ValueError("Duplicate choice label")
                    choices[label] = value
                criteria = choices
            q["criteria"] = criteria
        elif kind == "score" and "criteria" not in q:
            levels = q.get("levels")
            if isinstance(levels, list):
                q["criteria"] = [v.get("description", v.get("label", str(i))) if isinstance(v, dict)
                                 else v for i, v in enumerate(levels)]
        normalized[key] = q
    return normalized, shorthand, box_ids


def normalize(payload, parts, legacy=False, media_root=None, limit=256 << 20):
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")
    questions, shorthand, box_ids = questions_for(payload, legacy)
    state = payload.get("state", payload.get("input", ""))
    images = payload.get("images", [payload["image"]] if "image" in payload else [])
    videos = payload.get("videos", [])
    assets = payload.get("assets")
    if assets:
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
    return request, shorthand, box_ids


def structured_request(payload, parts):
    """Resolve uploads once. The inference backend binds image references per question."""
    if any(k in payload for k in ("images", "image", "videos")):
        raise ValueError("Use assets or native media separately.")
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


class Backend:
    def __init__(self, args):
        self.name = args.model_name
        self.media_root = args.media_root
        self.limit = args.max_request_mib << 20
        self.lock = threading.Lock()

    def warmup(self):
        self.predict(ROUTING_EXAMPLE, {})

    def predict(self, payload, parts, legacy=False):
        structured = is_structured(payload) and not legacy
        if structured and "assets" not in payload:
            # Keep older HTTP aliases and shorthand available to existing clients.
            questions = payload.get("questions")
            structured = isinstance(questions, dict) and not any(
                isinstance(q, dict) and (
                    q.get("type") == "predicate"
                    or (q.get("type") == "choice" and
                        (isinstance(q.get("criteria"), list) or "options" in q or "choices" in q))
                    or (q.get("type") == "score" and "levels" in q)
                ) for q in questions.values()
            )
        if structured:
            request = structured_request(payload, parts)
        else:
            request, shorthand, box_ids = normalize(payload, parts, legacy, self.media_root, self.limit)
        start = time.perf_counter()
        with self.lock:
            result = self.infer(request)
        if structured:
            return result
        return format_result(result, self.name, time.perf_counter() - start, shorthand, box_ids, legacy)


class SafetensorsWorker(Backend):
    def __init__(self, args):
        super().__init__(args)
        from sensenova_decision import load_model

        self.model = load_model(args.safetensors, args.device, args.processor_path)

    def available(self):
        return self.model is not None

    def infer(self, request):
        try:
            return self.model.predict(request)
        except InferenceMemoryError as error:
            raise RequestError(500, str(error)) from error
        except (OSError, TypeError) as error:
            raise ValueError("Invalid media or question data") from error

    def close(self):
        with self.lock:
            self.model = None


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
            raise RequestError(500, "Invalid inference response") from error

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
                if result.get("code") == "out_of_memory":
                    raise RequestError(500, result["error"])
                print(result["error"], file=sys.stderr)
                raise RequestError(500, "Inference failed")
            message = result["error"]
            if not is_structured(request) and any(term in message for term in ("exceed", "too many", "supports at most")):
                raise RequestError(422, message)
            raise ValueError(message)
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


def openapi():
    return build_spec(ROUTING_EXAMPLE, ENDPOINTS)


class Handler(BaseHTTPRequestHandler):
    timeout = 60
    server_version = MODEL
    sys_version = ""

    def send_json(self, status, result):
        body = json.dumps(result, ensure_ascii=True, allow_nan=False).encode("ascii")
        self.close_connection = True
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            if status == 503:
                self.send_header("Retry-After", "1")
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
        if is_structured(payload):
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
                return self.send_json(503, {"status": "unavailable"})
            return self.send_json(200, {"status": "ok"})
        if path == "/v1/models":
            return self.send_json(200, {"models": [{"name": worker.name}]})
        if path == "/docs":
            return self.send_json(200, openapi())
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
            payload, parts = self.read_body()
            result = self.server.worker.predict(payload, parts, legacy=path == "/v1/decide")
            self.send_json(200, result)
        except RequestError as error:
            detail = str(error)
            if error.status == 422:
                detail = [{"loc": ["body"], "msg": detail, "type": "value_error"}]
            self.send_json(error.status, {"detail": detail})
        except (ValueError, RecursionError) as error:
            self.send_json(400, {"detail": str(error)[:512]})
        except TimeoutError:
            self.send_json(408, {"detail": "Request timed out"})
        except Exception as error:
            print(f"Request failed: {error}", file=sys.stderr)
            self.send_json(500, {"detail": "Internal server error"})
        finally:
            self.server.slots.release()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18777)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--model-dir", type=Path, help="Directory containing model.gguf")
    weights.add_argument("--safetensors", type=Path, help="Use a local model.safetensors file or directory")
    parser.add_argument("--device", default="auto", help="Safetensors device, e.g. cuda, mps or cpu")
    parser.add_argument("--processor-path", type=Path, help="Local Safetensors processor directory")
    parser.add_argument("--model-name", default=MODEL, choices=[MODEL])
    parser.add_argument("--media-root", type=Path, help="Restrict server-side media paths to this directory")
    parser.add_argument("--max-request-mib", type=int, default=256)
    parser.add_argument("--max-inflight", type=int, default=64)
    parser.add_argument("--ready-file", type=Path, help="Write readiness metadata after warmup")
    args = parser.parse_args(argv)
    # A standalone Safetensors snapshot ships without the GGUF launcher.
    if (args.safetensors is None and args.model_dir is None
            and not (ROOT / Path(LAUNCH[-1]).name).exists() and (ROOT / "model.safetensors").is_file()):
        args.safetensors = ROOT
    if not args.safetensors and (args.processor_path or args.device != "auto"):
        parser.error("--processor-path and --device require --safetensors")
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
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.slots = threading.BoundedSemaphore(args.max_inflight)
        server.worker = create_worker(args)
        server.limit = server.worker.limit
        try:
            server.worker.warmup()
            ready = {"event": "ready", "host": args.host, "port": server.server_port,
                     "model": args.model_name, "pid": os.getpid()}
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
            server.worker.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RequestError, RuntimeError, ValueError) as error:
        sys.exit(f"Cannot start service: {error}")
