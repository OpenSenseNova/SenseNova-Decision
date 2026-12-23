"""Verify bundled examples using the local launcher or a running HTTP service."""
import argparse
import base64
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).absolute().parents[1].resolve()
LAUNCH = [str(ROOT / "run.sh")] if os.name != "nt" else ["cmd.exe", "/d", "/c", "run.cmd"]
MODEL = "SenseNova-Decision"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def probabilities(answer, keys):
    p = answer["probabilities"]
    require(set(p) == set(keys), f"Unexpected options {list(p)}")
    require(all(type(value) in (int, float) and 0 <= value <= 1 for value in p.values()),
            f"Invalid probabilities {p}")
    require(math.isclose(sum(p.values()), 1.0, abs_tol=1e-5), f"Not normalized {p}")
    return p


def check_answer(answer, question):
    kind = question["type"]
    require(answer["type"] == kind, f"Expected {kind}, got {answer['type']}")
    if kind != "noul":
        require(0 <= answer["confidence"] <= 1, "Invalid confidence")
    if kind == "choice":
        p = probabilities(answer, question["criteria"])
        selected = answer["choice"]
        require(selected in p and all(p[selected] >= value for value in p.values()),
                "Choice disagrees with probabilities")
    elif kind == "noul":
        require(0 <= answer["noul"] <= 1, "Invalid true probability")
    elif kind == "score":
        levels = {str(i): name for i, name in enumerate(question["criteria"])}
        require(answer["legend"] == levels, "Score levels out of order")
        p = probabilities(answer, levels)
        mean = sum(int(key) * value for key, value in p.items())
        require(math.isclose(answer["score"], mean, abs_tol=1e-5), "Unexpected score")
    elif kind == "bbox":
        b = answer["bbox"]
        require(answer["coordinate_format"] == "normalized_xyxy", "Unexpected bbox format")
        require(0 <= b["x1"] < b["x2"] <= 1 and 0 <= b["y1"] < b["y2"] <= 1, "Invalid box")
    elif kind == "temporal_grounding":
        start, end = answer["segment"]
        duration = answer["duration"]
        require(answer["unit"] == "seconds" and 0 <= start < end <= duration, "Invalid interval")
        lo, hi = answer["normalized_segment"]
        require(math.isclose(start, lo * duration, abs_tol=1e-5) and
                math.isclose(end, hi * duration, abs_tol=1e-5), "Inconsistent intervals")
    else:
        raise ValueError(f"Unsupported type {kind}")


def call_api(url, request):
    for video in request.get("videos", []):
        data = (ROOT / video.pop("path")).read_bytes()
        video["data"] = "data:video/mp4;base64," + base64.b64encode(data).decode("ascii")
    req = Request(url.rstrip("/") + "/v1/decisions", data=json.dumps(request).encode("utf-8"),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as response:
        result = json.load(response)
    require(result["model"] == MODEL, "Unexpected model name")
    if "images" in request or "videos" in request:
        require(result["wall_ms"] >= 0, "Missing native service timing")
    else:
        require(set(result) == {"model", "answers", "usage"}, "Unexpected structured response fields")
    return result


def run_case(filename, key, expected, api, lang="zh"):
    path = Path("examples/en") / Path(filename).name if lang == "en" else Path(filename)
    args = [] if path == Path("request.json") else [str(path)]
    request = json.loads((ROOT / path).read_text(encoding="utf-8"))
    if api:
        result = call_api(api, request)
    else:
        proc = subprocess.run(LAUNCH + args, cwd=ROOT, stdout=subprocess.PIPE, check=True)
        result = json.loads(proc.stdout)
    answers = result["answers"]
    require(result["usage"]["input_tokens"] > 0, "Empty input")
    require(answers.keys() == request["questions"].keys(), "Mismatched question IDs")
    for name, question in request["questions"].items():
        check_answer(answers[name], question)
    require(answers[key]["choice"] == expected, f"Expected {expected} for {key}")
    if key == "route":
        require(result["usage"]["input_tokens"] == (254 if lang == "en" else 242), "Unexpected routing input length")
    if filename == "examples/text.json":
        require(answers["loaded"]["noul"] < 0.5, "No loading confirmation was recorded")
        require(answers["verification"]["score"] > 1.5, "The corrected label was verified")
    if filename == "examples/image.json":
        box = answers["parcel"]["bbox"]
        # Normalized bounds of the red parcel projected into the scene.
        x1, y1, x2, y2 = 0.074, 0.158, 0.345, 0.635
        overlap = max(0, min(box["x2"], x2) - max(box["x1"], x1)) * max(
            0, min(box["y2"], y2) - max(box["y1"], y1))
        area = (box["x2"] - box["x1"]) * (box["y2"] - box["y1"])
        union = area + (x2 - x1) * (y2 - y1) - overlap
        require(overlap / union >= 0.6, "Predicted box missed the red parcel")
    if filename == "examples/video.json":
        event = answers["red_parcel"]
        start, end = event["segment"]
        if api:
            require([event["start_time"], event["end_time"]] == [start, end], "Inconsistent API timestamps")
        require(abs(event["duration"] - 8) < 0.1 and abs(start - 2) < 1 and abs(end - 6) < 1,
                "Red parcel should be visible near 2–6 seconds")
    print(f"OK  {path}  {expected}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Example language (default: zh)")
    parser.add_argument("--api", metavar="URL", help="Send requests to a running service, e.g. http://127.0.0.1:18777")
    parser.add_argument("--video", action="store_true", help="Also test video with ffmpeg and ffprobe")
    args = parser.parse_args()
    if args.video and not args.api:
        missing = [name for name in ("ffmpeg", "ffprobe") if not shutil.which(name)]
        require(not missing, "Video tools missing from PATH: " + ", ".join(missing) + ". See docs/build.md.")
    cases = [
        ("request.json", "route", "review"),
        ("examples/matched.json", "route", "sort"),
        ("examples/email.json", "category", "phishing"),
        ("examples/support.json", "intent", "freeze_card"),
        ("examples/tool_review.json", "decision", "block"),
        ("examples/text.json", "issue", "address"),
        ("examples/image.json", "position", "left"),
    ]
    if args.video:
        cases.append(("examples/video.json", "sequence", "blue_red_yellow"))
    for filename, key, expected in cases:
        run_case(filename, key, expected, args.api, args.lang)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, TypeError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"FAIL  {error}")
