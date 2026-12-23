"""Create one native localization request. No Python dependencies."""
import argparse
import base64
import json
from pathlib import Path


def image_data(path):
    data = path.read_bytes()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    else:
        raise ValueError("Use a PNG or JPEG image.")
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def make_request(path, target, video=False):
    if not path.is_file():
        raise ValueError(f"Cannot read {path}")
    if not target.strip():
        raise ValueError("Describe the object or event to locate.")
    if video:
        return {
            "state": "Locate the requested event in the video.",
            "videos": [{"path": str(path.resolve())}],
            "questions": {
                "event": {"type": "temporal_grounding", "video": 0, "instructions": target}
            },
        }
    return {
        "state": "Locate the requested object in the image.",
        "questions": {"object": {"type": "bbox", "image": 0, "instructions": target}},
        "images": [image_data(path)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="PNG or JPEG file")
    source.add_argument("--video", type=Path, help="Video file readable by FFmpeg")
    parser.add_argument("target", help="Description of the object or event")
    args = parser.parse_args()
    try:
        request = make_request(args.image or args.video, args.target, video=args.video is not None)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    # ASCII escapes keep non-ASCII filenames intact through Windows pipelines.
    print(json.dumps(request, ensure_ascii=True))


if __name__ == "__main__":
    main()
