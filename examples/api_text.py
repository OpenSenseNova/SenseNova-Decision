"""Classify a message or ask several questions about one text in a single API call."""
import argparse

from api_client import load_example, run

CASES = {
    "email": "email.json",
    "support": "support.json",
    "tool_review": "tool_review.json",
    "text": "text.json",
    "route": "request.json",
    "matched": "matched.json",
}


def build_request(args):
    payload = load_example(CASES[args.case], args.lang)
    if args.state is not None:
        if not args.state.strip():
            raise ValueError("Provide nonempty text for --state.")
        payload["state"] = args.state
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=CASES, default="text", help="Request template (default: text)")
    parser.add_argument("--state", help="Replace the input text and keep the questions and labels")
    run(parser, build_request)
