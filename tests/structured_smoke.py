"""Replay the local OpenAPI examples and check one local inference backend."""
import argparse
import base64
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import http.client
import json
import math
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

if __package__:
    from .smoke import LAUNCH, ROOT, check_answer, require
else:
    from smoke import LAUNCH, ROOT, check_answer, require

sys.path.insert(0, str(ROOT))
from decision_openapi import IMAGE_HEADER, MODEL


def cases(spec, video):
    operation = spec["paths"]["/v1/decisions"]["post"]
    examples = operation["requestBody"]["content"]["application/json"]["examples"]
    for kind in ("noul", "choice", "score", "box"):
        yield "openapi_" + kind, examples[kind]["value"]

    folder = ROOT / "examples"
    yield "structured", json.loads((folder / "structured/text.json").read_bytes())
    yield "singletons", {
        "state": ["Order accepted", {"loaded": False}],
        "questions": {
            "only": {"type": "choice", "criteria": {"accepted": None}},
            "level": {"type": "score", "criteria": [["Accepted", "Confirmed"]]},
            "one_sided": {"type": "noul", "criteria": {"false": "Not loaded"}},
        },
    }

    # Compare identical position questions with and without a real 960 x 540 JPEG.
    questions = json.loads((folder / "image.json").read_bytes())["questions"]
    ref = "d74ab4d8-parcels"
    asset = {"type": "image", "format": "jpeg",
             "data_base64": base64.b64encode((folder / "assets/parcels.jpg").read_bytes()).decode("ascii")}
    control = {"model": MODEL, "state": {"photo": ref}, "questions": {"position": questions["position"]}}
    image = dict(control, assets={ref: asset})
    box = {"type": "box", "instructions": questions["parcel"]["instructions"]}
    yield "text_control", control
    yield "image", image
    yield "mixed_image", dict(image, questions=dict(image["questions"], parcel=box))
    yield "invalid_image", dict(image, assets={ref: dict(asset, data_base64="!!!")})
    yield "unused_image", dict(image, state="Inspect the parcel.")

    if video:  # Native extension. A worker cannot read a local video path.
        request = json.loads((folder / "video.json").read_bytes())
        source = request["videos"][0]
        data = (ROOT / source.pop("path")).read_bytes()
        source["data"] = "data:video/mp4;base64," + base64.b64encode(data).decode("ascii")
        yield "native_video", request


def check_structured_answer(answer, question):
    kind = question["type"]
    require(answer["type"] == kind, "Wrong answer type")
    if kind == "noul":
        require("confidence" not in answer, "Unexpected Noul confidence")
        require(type(answer["noul"]) in (int, float), "Expected numeric Noul")
    elif kind == "box":
        b = answer["box"]
        require(all(type(b[k]) in (int, float) for k in ("left", "top", "right", "bottom")),
                "Expected numeric box coordinates")
        require(0 <= b["left"] < b["right"] <= 1 and 0 <= b["top"] < b["bottom"] <= 1, "Invalid box")
        confidence = answer["confidence"]
        require(confidence is None or (type(confidence) in (float, int) and 0 <= confidence <= 1),
                "Invalid Box confidence")
        return
    else:
        require(type(answer["confidence"]) in (int, float), "Expected numeric confidence")

    # This verifies the selection, normalized probabilities, score mean, original
    # structured legend, or (for the native video extension) time coordinates.
    check_answer(answer, question)
    if kind not in ("choice", "score"):
        return
    p = answer["probabilities"]
    n = len(p)
    if kind == "score":
        require(type(answer["score"]) in (int, float), "Expected numeric score")
    if n == 1:
        expected = 1.0  # Both confidence formulas divide by zero for a single level or choice.
    elif kind == "choice":
        expected = (max(p.values()) - 1 / n) / (1 - 1 / n)
    else:
        levels = [p[str(i)] for i in range(n)]
        mode = levels.index(max(levels))
        spread = sum(prob * abs(i - mode) for i, prob in enumerate(levels))
        baseline = sum(abs(i - (n - 1) / 2) for i in range(n)) / n
        expected = max(0, 1 - spread / baseline)
    require(math.isclose(answer["confidence"], expected, abs_tol=1e-5), f"Incorrect {kind} confidence")


def check_result(request, result):
    require(result["model"] == MODEL, "Unexpected model name")
    if "videos" not in request:
        require(set(result) == {"model", "answers", "usage"}, "Unexpected structured response fields")
    usage = result["usage"]
    for key in ("input_tokens", "output_tokens"):
        require(type(usage[key]) is int and usage[key] >= 0, f"Invalid {key}")
    answers = result["answers"]
    require(answers.keys() == request["questions"].keys(), "Question IDs do not match")
    for key, question in request["questions"].items():
        check_structured_answer(answers[key], question)


def summary(result):
    # Avoid persisting paths, request echoes or media from backend-specific fields.
    fields = ("type", "choice", "noul", "score", "legend", "probabilities", "box", "confidence",
              "segment", "normalized_segment", "duration", "unit")
    return {
        "model": Path(result["model"]).name,
        "usage": {key: result["usage"][key] for key in ("input_tokens", "output_tokens")},
        "answers": {key: {k: a[k] for k in fields if k in a} for key, a in result["answers"].items()},
    }


def check_fixture(name, result, records):
    answers = result["answers"]
    if name in ("image", "mixed_image"):
        require(answers["position"]["choice"] == "left", "Incorrect red parcel location")
    if name == "image":
        control = records["text_control"]["usage"]["input_tokens"]
        require(result["usage"]["input_tokens"] > control, "Image did not add any input tokens")
    if name == "mixed_image":
        b = answers["parcel"]["box"]
        # Same annotated parcel and threshold as tests/smoke.py.
        overlap = max(0, min(b["right"], 0.345) - max(b["left"], 0.074)) * max(
            0, min(b["bottom"], 0.635) - max(b["top"], 0.158))
        area = (b["right"] - b["left"]) * (b["bottom"] - b["top"])
        iou = overlap / (area + (0.345 - 0.074) * (0.635 - 0.158) - overlap)
        require(iou >= 0.6, f"Red parcel IoU too low ({iou:.3f})")
        records[name]["iou"] = iou
    if name == "native_video":
        require(answers["sequence"]["choice"] == "blue_red_yellow", "Incorrect parcel order")
        event = answers["red_parcel"]
        start, end = event["segment"]
        require(abs(event["duration"] - 8) < 0.1 and abs(start - 2) < 1 and abs(end - 6) < 1,
                "Red parcel should be visible near 2–6 seconds")


def api_request(url, method, path, payload=None):
    # Use direct connections only, with no proxy or redirect to a remote host.
    endpoint = urlsplit(url)
    require(endpoint.scheme in ("http", "https") and endpoint.hostname in ("127.0.0.1", "::1", "localhost")
            and endpoint.path.rstrip("/") in ("", "/v1/systemone", "/v1/decisions"), "Expected a loopback service URL")
    connect = http.client.HTTPSConnection if endpoint.scheme == "https" else http.client.HTTPConnection

    headers = {}
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        if "assets" in payload or any(q["type"] == "box" for q in payload["questions"].values()):
            headers[IMAGE_HEADER] = "true"
        body = json.dumps(payload).encode()
    conn = connect(endpoint.hostname, endpoint.port, timeout=180)
    try:
        conn.request(method, path, body, headers)
        with conn.getresponse() as response:
            return response.status, json.load(response)
    finally:
        conn.close()


@contextmanager
def backend(args):
    if args.api:
        yield lambda payload: api_request(args.api, "POST", "/v1/decisions", payload)
    elif args.safetensors:
        from sensenova_decision import load_model
        model = load_model(args.safetensors)

        def predict(payload):
            try:
                return 200, model.predict(payload)
            except ValueError as error:
                # Normalize the Python validation exception for the shared check.
                return 400, {"detail": str(error)}

        yield predict
    else:
        with subprocess.Popen(LAUNCH + ["--worker"], cwd=ROOT, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, encoding="utf-8") as worker:
            require(json.loads(worker.stdout.readline()).get("ready"), "GGUF worker did not start")

            def predict(payload):
                worker.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                worker.stdin.flush()
                result = json.loads(worker.stdout.readline())
                return result.get("status", 200), result

            yield predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--api", help="Loopback API base URL, e.g. http://127.0.0.1:18777")
    group.add_argument("--safetensors", type=Path, help="Local checkpoint directory")
    group.add_argument("--gguf", action="store_true", help="Launch one local GGUF worker")
    parser.add_argument("--video", action="store_true", help="Also check the native video extension")
    parser.add_argument("--output", type=Path, help="Save a JSON report without media or request bodies")
    args = parser.parse_args()
    if args.api:
        status, spec = api_request(args.api, "GET", "/docs")
        require(status == 200, f"Unable to read the service OpenAPI document, HTTP {status}")
    else:
        from serve_sensenova_decision import openapi
        spec = openapi()
    raw = json.dumps(spec, ensure_ascii=False, sort_keys=True).encode()
    records = {}
    report = {"backend": "api" if args.api else "gguf" if args.gguf else "safetensors",
              "openapi_sha256": hashlib.sha256(raw).hexdigest(), "cases": records}
    with backend(args) as predict:
        for name, request in cases(spec, args.video):
            canonical = json.dumps(request, ensure_ascii=False, sort_keys=True).encode()
            record = records[name] = {"input_sha256_sorted": hashlib.sha256(canonical).hexdigest()}
            try:
                status, result = predict(deepcopy(request))
                if args.api:
                    record["http"] = status
                elif args.safetensors:
                    record["python"] = "ValueError" if status == 400 else "ok"
                else:
                    record["worker_status"] = status
                if name in ("invalid_image", "unused_image"):
                    require(status == 400, f"Expected invalid image rejection, got {status}")
                else:
                    require(status == 200, f"Expected successful inference, got {status}")
                    check_result(request, result)
                    record.update(summary(result))
                    check_fixture(name, result, records)
                record["passed"] = True
                print(f"OK    {name}", flush=True)
            except (KeyError, ValueError, TypeError, AttributeError, OSError, RuntimeError) as error:
                record.update(passed=False, error=f"{type(error).__name__}: {str(error)[:160]}")
                print(f"FAIL  {name}  {record['error']}", flush=True)
    report["passed"] = sum(r["passed"] for r in records.values())
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['passed']}/{len(records)} cases passed")
    return int(report["passed"] != len(records))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, ValueError, TypeError, OSError, RuntimeError) as error:
        sys.exit(f"FAIL  {error}")
