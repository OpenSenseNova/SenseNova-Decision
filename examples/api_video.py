"""Predict the parcel order and time interval, or locate an event in your own video."""
import argparse
from pathlib import Path

from api_client import HERE, load_example, run, video_data
from locate import make_request


def build_request(args):
    if args.target is not None:
        payload = make_request(args.video or HERE / "assets/conveyor.mp4", args.target, video=True)
    elif args.video:
        raise ValueError("Describe the event to locate with --target.")
    else:
        payload = load_example("video.json", args.lang)

    video = payload["videos"][0]
    video["data"] = video_data(HERE.parent / video.pop("path"))
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="Local MP4 file")
    parser.add_argument("--target", help="Event to locate instead of running both example questions")
    run(parser, build_request)
