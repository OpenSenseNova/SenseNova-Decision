"""Shared HTTP client for the SenseNova-Decision examples (standard library only)."""
import base64
import json
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).absolute().parent.resolve()
DEFAULT_API = "http://127.0.0.1:18777"
PROFILE_RESPONSE_HEADERS = (
    "X-SenseNova-Profile",
    "X-SenseNova-Profile-Config-Sha256",
    "X-SenseNova-Noul-Rule",
    "X-SenseNova-Box-Confidence-Rule",
)


def predict(payload, api=DEFAULT_API, *, return_headers=False):
    """Send a decision request and return the JSON response (or ``(result, profile_headers)`` when requested)."""
    headers = {"Content-Type": "application/json"}
    if "assets" in payload:
        headers["SenseNova-Danger-Zone-Images"] = "true"
    request = Request(
        api.rstrip("/") + "/v1/decisions",
        data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
        headers=headers,
    )
    profile_headers = {}
    try:
        with urlopen(request, timeout=180) as response:
            for header_name in PROFILE_RESPONSE_HEADERS:
                header_val = response.headers.get(header_name)
                if header_val is not None:
                    profile_headers[header_name] = header_val
            result = json.load(response)
    except HTTPError as error:
        with error:
            try:
                detail = json.load(error).get("detail", error.reason)
            except (ValueError, AttributeError):
                detail = error.reason
        raise ValueError(f"HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise ValueError(f"Cannot reach {api}: {error.reason}. Check --api and the server status.") from error
    if not isinstance(result, dict) or not isinstance(result.get("answers"), dict):
        raise ValueError("Expected an API response with an answers object.")
    if return_headers:
        return result, profile_headers
    return result


def video_data(path):
    """Embed an MP4 so a remote service does not need access to client files."""
    if path.suffix.lower() != ".mp4":
        raise ValueError("Use an MP4 video.")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:video/mp4;base64,{data}"


def load_example(name, lang="zh"):
    """Load a runnable request shared by the CLI, API examples and Gradio."""
    folder = HERE / "en" if lang == "en" else HERE
    if lang == "zh" and name == "request.json":
        folder = HERE.parent
    return json.loads((folder / name).read_text(encoding="utf-8"))


def run(parser, build_request):
    """Add shared options and print the model response as UTF-8 JSON."""
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Example language (default: zh)")
    parser.add_argument("--api", default=DEFAULT_API, help="Service base URL (default: %(default)s)")
    args = parser.parse_args()
    try:
        result = predict(build_request(args), args.api)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.buffer.write((json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
