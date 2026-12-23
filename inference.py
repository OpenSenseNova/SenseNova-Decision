"""Run a native SenseNova-Decision or structured JSON request locally with PyTorch."""

import argparse
import json
import sys
from pathlib import Path

from sensenova_decision import InferenceMemoryError, load_model as _load_model


class SenseNovaDecisionModel:
    """Keep the original Hugging Face entry point for existing callers."""

    def __init__(self, model_dir, device="auto", batch_token_budget=None, *, processor_path=None):
        if batch_token_budget is not None:
            import warnings

            warnings.warn("batch_token_budget is deprecated. Questions now run individually.",
                          DeprecationWarning, stacklevel=2)
        # Hub snapshots symlink model.safetensors to an extensionless blob.
        # Keep the snapshot path so native/ is found next to the weights.
        self.model_dir = Path(model_dir).expanduser().absolute()
        self.native = _load_model(self.model_dir, device, processor_path)

    @property
    def model(self):
        return self.native.model

    def predict(self, payload):
        return self.native.predict(payload)


def load_model(model_dir, device="auto", batch_token_budget=None, *, processor_path=None):
    return SenseNovaDecisionModel(model_dir, device, batch_token_budget, processor_path=processor_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_path",
        "--model-path",
        "--model",
        default=Path(__file__).absolute().parent,
        type=Path,
        help="Local checkpoint directory or .safetensors file (default: this script's directory)",
    )
    parser.add_argument(
        "--input", type=Path, default=Path("request.json"), help="Request JSON file, or - for stdin"
    )
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout")
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, mps or cpu")
    parser.add_argument(
        "--processor_path",
        "--processor-path",
        type=Path,
        help="Local tokenizer and processor directory for offline use",
    )
    args = parser.parse_args()
    try:
        payload = (
            json.load(sys.stdin)
            if args.input == Path("-")
            else json.loads(args.input.read_text(encoding="utf-8"))
        )
        model = load_model(args.model_path, args.device, processor_path=args.processor_path)
        result = json.dumps(model.predict(payload), indent=2, ensure_ascii=False, allow_nan=False)
        if args.output:
            args.output.write_text(result + "\n", encoding="utf-8")
        else:
            print(result)
    except (OSError, ValueError, TypeError, InferenceMemoryError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
