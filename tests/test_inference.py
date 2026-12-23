"""Check Decision readouts offline. Set SENSENOVA_SAFETENSORS for a full model run."""

import importlib.util
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = os.getenv("SENSENOVA_SAFETENSORS")
DEPS = ("torch", "torchvision", "transformers", "safetensors", "PIL")
AVAILABLE = all(importlib.util.find_spec(name) is not None for name in DEPS)


@unittest.skipUnless(AVAILABLE, "Requires Safetensors inference dependencies")
class InferenceTests(unittest.TestCase):
    def test_huggingface_entry_point(self):
        from inference import load_model

        with patch("inference._load_model") as load, self.assertWarns(DeprecationWarning):
            predictor = load_model(model_dir=".", batch_token_budget=65536)
            load.assert_called_once_with(Path.cwd(), "auto", None)
            self.assertIs(predictor.model, load.return_value.model)
            self.assertIs(predictor.predict({}), load.return_value.predict.return_value)

    def test_hub_checkpoint_symlink(self):
        from inference import load_model

        with TemporaryDirectory() as folder, patch("inference._load_model") as load:
            root = Path(folder)
            blob = root / "blobs" / "abcd"
            blob.parent.mkdir()
            blob.touch()
            weights = root / "snapshots" / "rev" / "model.safetensors"
            weights.parent.mkdir(parents=True)
            try:
                weights.symlink_to(blob)
            except (OSError, NotImplementedError):
                self.skipTest("Creating symlinks is unavailable")
            load_model(weights)
            load.assert_called_once_with(weights, "auto", None)

    def test_local_files_before_download(self):
        from sensenova_decision.inference import _processor_path, load_model

        with (
            TemporaryDirectory() as folder,
            patch("sensenova_decision.inference.snapshot_download") as download,
        ):
            path = Path(folder)
            with self.assertRaises(FileNotFoundError):
                load_model(path)
            native = path / "native"
            native.mkdir()
            (native / "tokenizer.json").touch()
            self.assertEqual(_processor_path(path, None), native)
            with self.assertRaises(FileNotFoundError):
                _processor_path(path, path / "missing")
            download.assert_not_called()

    def test_classification(self):
        import torch

        from sensenova_decision.model import _classification

        logits = torch.tensor([0.0, 0.0])
        choice = _classification("choice", ["yes", "no"], logits, None)
        self.assertEqual(choice["probabilities"], {"yes": 0.5, "no": 0.5})
        self.assertEqual(choice["confidence"], 0)
        score = _classification("score", ["0", "1"], logits, ["low", "high"])
        self.assertEqual(score["score"], 0.5)
        self.assertEqual(score["legend"], {"0": "low", "1": "high"})
        noul = _classification("noul", ["true", "false"], torch.tensor([2.0, 1.0]), None)
        self.assertAlmostEqual(noul["noul"], 0.7310586)
        with self.assertRaises(ValueError):
            _classification("choice", ["a", "b"], torch.tensor([0.0, float("nan")]), None)

    def test_localization(self):
        import torch

        from sensenova_decision.model import _localization

        box = _localization(torch.tensor([0.75, 1.0, 0.25, 0.0]), 0.8, None)
        self.assertEqual(box["bbox"], {"x1": 0.25, "y1": 0.0, "x2": 0.75, "y2": 1.0})
        self.assertEqual(box["confidence_type"], "predicted_iou")
        event = _localization(torch.tensor([0.75, 0.25]), 0.9, 8.0)
        self.assertEqual(event["segment"], [2.0, 6.0])
        self.assertEqual(event["normalized_segment"], [0.25, 0.75])
        self.assertEqual(event["confidence_type"], "predicted_temporal_iou")

    @unittest.skipUnless(WEIGHTS, "Set SENSENOVA_SAFETENSORS to a local checkpoint")
    def test_release_examples(self):
        from sensenova_decision import load_model

        predictor = load_model(WEIGHTS)
        for lang in ("", "en"):
            folder = ROOT / "examples" / lang
            for name in ("request", "matched", "text", "image", "video"):
                with self.subTest(lang=lang, name=name):
                    path = (ROOT if not lang and name == "request" else folder) / f"{name}.json"
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    if name == "video":
                        payload["videos"][0]["path"] = ROOT / payload["videos"][0]["path"]
                    result = predictor.predict(payload)
                    answers = result["answers"]
                    self.assertEqual(list(answers), list(payload["questions"]))
                    self.assertGreater(result["usage"]["input_tokens"], 0)
                    if name in ("request", "matched"):
                        self.assertEqual(
                            answers["route"]["choice"], "review" if name == "request" else "sort"
                        )
                    elif name == "text":
                        self.assertEqual(answers["issue"]["choice"], "address")
                        self.assertLess(answers["loaded"]["noul"], 0.1)
                        self.assertGreater(answers["verification"]["score"], 1.9)
                    elif name == "image":
                        self.assertEqual(answers["position"]["choice"], "left")
                        box = answers["parcel"]["bbox"]
                        self.assertTrue(0 <= box["x1"] < box["x2"] < 0.5)
                    elif name == "video":
                        self.assertEqual(answers["sequence"]["choice"], "blue_red_yellow")
                        start, end = answers["red_parcel"]["segment"]
                        self.assertTrue(0 < start < 3 < end < 8)
