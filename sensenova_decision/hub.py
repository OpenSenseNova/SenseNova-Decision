"""Resolve Hub media references while keeping the bundled examples offline."""

from pathlib import Path
from urllib.parse import unquote, urlsplit

from huggingface_hub import hf_hub_download, parse_hf_uri

from . import InputValidationError

_ROOT = Path(__file__).absolute().parents[1].resolve()
_REPO = "sensenova/SenseNova-Decision-4B"
_EXAMPLES = {"examples/assets/parcels.jpg", "examples/assets/conveyor.mp4"}


def _file(value):
    if not isinstance(value, str) or value.startswith("data:"):
        return value
    url = urlsplit(value)
    if not url.scheme and not url.netloc and not value.startswith(("//", "\\\\")):
        return value
    if len(url.scheme) == 1 and not url.netloc and value[1:3] in (":\\", ":/"):
        return value  # Windows drive path
    if not (value.startswith("hf://") or (url.scheme == "https" and url.netloc == "huggingface.co")):
        raise InputValidationError("Expected a local file, Data URL or Hugging Face file URL")

    try:
        uri = parse_hf_uri(value)
    except ValueError as exc:
        raise InputValidationError("Invalid Hugging Face file URI") from exc
    filename = uri.path_in_repo
    if uri.type not in {"model", "dataset", "space"} or not filename:
        raise InputValidationError("Specify a file inside a Hugging Face repository")
    for part in (uri.id, uri.revision or "main", filename):
        path = unquote(part)
        if any(c in path for c in "\\\x00:") or any(p in {"", ".", ".."} for p in path.split("/")):
            raise InputValidationError("Invalid Hugging Face file path")

    if uri.type == "model" and uri.id == _REPO and uri.revision in (None, "main") and filename in _EXAMPLES:
        local = (_ROOT / filename).resolve()
        # Hub cache snapshots use symlinks into the repository's sibling blobs directory.
        cached = _ROOT.parent.name == "snapshots" and local.parent == _ROOT.parent.parent / "blobs"
        if (local.is_relative_to(_ROOT) or cached) and local.is_file():
            return str(local)
    return hf_hub_download(
        repo_id=uri.id,
        repo_type=uri.type,
        revision=uri.revision,
        filename=filename,
        endpoint="https://huggingface.co",
    )


def _source(value, *, video=False):
    if not isinstance(value, dict):
        return _file(value)
    keys = value.keys() & {"path", "url", "data", "frames"}
    if len(keys) != 1:
        raise InputValidationError("Specify exactly one media source")
    key = keys.pop()
    if key == "frames":
        if not video or not isinstance(value[key], list):
            raise InputValidationError("Video frames must be an image list")
        return {**value, key: [_source(frame) for frame in value[key]]}
    return {**value, key: _file(value[key])}


def resolve_media(payload: dict) -> dict:
    """Resolve Hub images, videos and extracted frames without changing the caller's request."""
    result = payload.copy()
    for field in ("images", "videos"):
        if field in payload:
            if not isinstance(payload[field], list):
                raise InputValidationError(f"{field} must be a list")
            result[field] = [_source(item, video=field == "videos") for item in payload[field]]
    return result
