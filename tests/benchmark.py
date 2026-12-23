"""Measure single-client HTTP latency for the bundled decision request."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import time
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:18777", help="Base URL of the running API")
    parser.add_argument("--requests", type=int, default=30, help="Number of timed requests (minimum 20)")
    args = parser.parse_args()
    if args.requests < 20:
        parser.error("--requests must be at least 20 for a P95 estimate")
    data = (Path(__file__).resolve().parents[1] / "request.json").read_bytes()
    payload = json.loads(data)
    url = args.api.rstrip("/") + "/v1/decisions"

    def send():
        request = Request(url, data=data, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            result = json.load(response)
        if result["answers"].keys() != payload["questions"].keys():
            raise ValueError("Unexpected question IDs in the response")
        return result

    warmup = send()
    elapsed = []
    for _ in range(args.requests):
        start = time.perf_counter()
        result = send()
        elapsed.append(time.perf_counter() - start)
        if (result["model"], result["usage"]) != (warmup["model"], warmup["usage"]):
            raise ValueError("Model or token counts changed between requests")

    elapsed.sort()
    print(json.dumps({
        "model": warmup["model"], "input_tokens": warmup["usage"]["input_tokens"],
        "questions": len(payload["questions"]), "concurrency": 1, "requests": len(elapsed),
        "median_ms": round(median(elapsed) * 1000, 2),
        "p95_ms": round(elapsed[math.ceil(0.95 * len(elapsed)) - 1] * 1000, 2),
        "requests_per_second": round(len(elapsed) / sum(elapsed), 2),
    }, indent=2))


if __name__ == "__main__":
    main()
