"""Predict the parcel position and bounding box, or locate a target in your own image."""
import argparse
from pathlib import Path

from api_client import HERE, load_example, run
from locate import make_request


def build_request(args):
    if args.target is not None:
        return make_request(args.image or HERE / "assets/parcels.jpg", args.target)
    if args.image:
        raise ValueError("Describe the object to locate with --target.")
    # The bundled JSON already contains the JPEG as a Base64 data URL.
    return load_example("image.json", args.lang)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Local JPEG or PNG file")
    parser.add_argument("--target", help="Object to locate instead of running both example questions")
    run(parser, build_request)
