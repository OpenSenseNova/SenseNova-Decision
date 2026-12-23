"""Structured wire compatibility. The protocol tests run without model dependencies."""
import base64
from copy import deepcopy
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from sensenova_decision.structured import format_response, is_structured, normalize_request

ROOT = Path(__file__).resolve().parents[1]
JPEG = (ROOT / "examples/assets/parcels.jpg").read_bytes()
ASSET = {"format": "jpeg", "data_base64": base64.b64encode(JPEG).decode()}
PHOTO = "data:image/jpeg;base64," + ASSET["data_base64"]
DEPS = ("torch", "transformers", "torchvision", "tokenizers", "PIL", "safetensors")
AVAILABLE = all(importlib.util.find_spec(n) for n in DEPS)


def request(question, **fields):
    return {"model": "SenseNova-Decision", "state": "Review the parcel.", "questions": {"q": question}, **fields}


class StructuredProtocolTests(unittest.TestCase):
    def test_no_runtime_import(self):
        subprocess.run(
            [sys.executable, "-B", "-S", "-c", "import sensenova_decision.structured"],
            cwd=ROOT,
            check=True,
        )

    def test_native_and_structured_are_distinct(self):
        for name in ("image", "video"):
            payload = json.loads((ROOT / "examples" / f"{name}.json").read_bytes())
            self.assertFalse(is_structured(payload))
            self.assertEqual(normalize_request(payload), payload)
            self.assertFalse(is_structured(dict(payload, model="SenseNova-Decision")))
        payload = json.loads((ROOT / "examples" / "text.json").read_bytes())
        self.assertTrue(is_structured(payload))
        self.assertEqual(normalize_request(payload), normalize_request(dict(payload, model="SenseNova-Decision")))
        for key in ("images", "image", "videos", "audio", "files"):
            self.assertFalse(is_structured(dict(payload, **{key: []})))
        for kind in ("bbox", "temporal_grounding"):
            self.assertFalse(is_structured(dict(payload, questions={"q": {"type": kind}})))
        for invalid in ("other", "sensenova-decision", "", None, 1):
            with self.assertRaisesRegex(ValueError, "model must be SenseNova-Decision or omitted"):
                normalize_request(dict(payload, model=invalid))
        with self.assertRaisesRegex(ValueError, "state"):
            normalize_request({"assets": {"ref": ASSET}, "questions": {"q": {"type": "noul"}}})

    def test_literal_image_references_are_local_to_each_question(self):
        # Distinct strings that decode to valid JPEGs, with one ID a regex-like prefix.
        other = {"format": "jpg", "data_base64": base64.b64encode(JPEG + b"\n").decode()}
        second = "data:image/jpeg;base64," + other["data_base64"]
        payload = {
            "model": "SenseNova-Decision",
            "state": {"[ref]": [{"photo": "[ref]-2"}]},
            "assets": {"[ref]": ASSET, "[ref]-2": other},
            "questions": {
                "box": {"type": "box", "instructions": None},
                "[ref]": {
                    "type": "choice",
                    "instructions": {"look": "Here: [ref] and [ref]-2"},
                    "criteria": {"[ref]": None, "pair": ["[ref]"]},
                },
                "again": {"type": "noul", "criteria": {"false": {"contains": "[ref]"}}},
            },
        }
        before = deepcopy(payload)
        prepared = normalize_request(payload)
        self.assertEqual(payload, before)
        self.assertEqual(prepared["state"], {"[ref]": [{"photo": "<image>"}]})
        box, choice, noul = prepared["questions"].values()
        self.assertEqual(box["type"], "bbox")
        self.assertTrue(box["instructions"])
        self.assertEqual(box["images"], [second])
        self.assertEqual(choice["images"], [second, PHOTO, second, PHOTO])
        self.assertEqual(choice["instructions"], {"look": "Here: <image> and <image>"})
        self.assertEqual(choice["criteria"], {"[ref]": None, "pair": ["<image>"]})
        self.assertEqual(noul["images"], [second, PHOTO])
        self.assertEqual(list(noul["criteria"]), ["false", "true"])
        self.assertEqual(noul["criteria"]["true"], "Yes")

    def test_only_user_values_reference_assets(self):
        for value in ("Yes", "No", "x"):
            q = {"type": "noul", "instructions": {value: None}}
            with self.assertRaisesRegex(ValueError, "Unreferenced"):
                normalize_request(request(q, state={}, assets={value: ASSET}))
        prepared = normalize_request(request({"type": "box", "instructions": "locate ref"}, assets={"ref": ASSET}))
        self.assertEqual(prepared["questions"]["q"]["images"], [PHOTO])

    def test_reject_invalid_media_and_multiple_box_images(self):
        for asset in (None, {"format": "jpeg"}, {"part": "img"}, dict(ASSET, type="video"),
                      dict(ASSET, format="gif"), dict(ASSET, data_base64="!"),
                      dict(ASSET, data_base64="Zm9v")):
            with self.assertRaises(ValueError):
                normalize_request(request({"type": "box"}, state="ref", assets={"ref": asset}))
        with self.assertRaisesRegex(ValueError, "image reference"):
            normalize_request(request({"type": "box"}, state="ref ref", assets={"ref": ASSET}))

    def test_shared_and_local_image_references(self):
        q = {"type": "choice", "instructions": "ref ref", "criteria": {"yes": "ref", "no": None}}
        payload = request(q, state="ref ref ref", assets={"ref": ASSET})
        result = normalize_request(payload)
        self.assertEqual(result["questions"]["q"]["images"], [PHOTO] * 6)
        with self.assertRaisesRegex(ValueError, "context limit"):
            normalize_request(payload, context_limit=5)

    def test_reject_invalid_structured_shape(self):
        for q in ({"type": "choice", "criteria": {}}, {"type": "choice", "criteria": {"a": 1}},
                  {"type": "score", "criteria": ["x"] * 11}, {"type": "score", "criteria": {"0": "x"}},
                  {"type": "noul", "criteria": {"yes": "x"}}, {"type": "box"}):
            with self.assertRaises(ValueError):
                normalize_request(request(q))
        for change in ({"assets": {}}, {"state": 0}, {"state": None}, {"images": [PHOTO], "assets": {"ref": ASSET}},
                       {"videos": [], "assets": {"ref": ASSET}}, {"questions": {}}, {"questions": []}):
            with self.assertRaises(ValueError):
                normalize_request(request({"type": "noul"}, **change))

    def test_box_and_score_wire_fields(self):
        payload = {
            "model": "SenseNova-Decision", "state": {},
            "assets": {"ref": ASSET},
            "questions": {
                "level": {"type": "score", "criteria": [{"example": "ref"}, ["other"]]},
                "target": {"type": "box", "instructions": "red parcel in ref"},
            },
        }
        native = normalize_request(payload)
        self.assertEqual(native["questions"]["level"]["criteria"][0], {"example": "<image>"})
        result = {
            "model": "/tmp/model.gguf", "usage": {"input_tokens": 12, "output_tokens": 0}, "wall_ms": 4,
            "answers": {
                "target": {"type": "bbox", "bbox": {"x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4},
                           "image": 0, "confidence_type": "predicted_iou"},
                "level": {"type": "score", "score": 0.25, "probabilities": {"0": 0.75, "1": 0.25},
                          "confidence": 0.5, "legend": {}},
            },
        }
        wire = format_response(payload, result)
        self.assertEqual(set(wire), {"model", "usage", "answers"})
        self.assertEqual(wire["model"], "SenseNova-Decision")
        self.assertEqual(list(wire["answers"]), ["level", "target"])
        self.assertEqual(wire["answers"]["level"]["legend"], {"0": {"example": "ref"}, "1": ["other"]})
        self.assertEqual(wire["answers"]["target"], {
            "type": "box", "box": {"left": 0.1, "top": 0.2, "right": 0.3, "bottom": 0.4}, "confidence": None,
        })
        self.assertEqual(result["answers"]["target"]["type"], "bbox")


@unittest.skipUnless(AVAILABLE, "Requires Safetensors inference dependencies")
class StructuredEncodingTests(unittest.TestCase):
    def test_decode_rejects_oversize_and_damaged_images(self):
        from PIL import Image
        from sensenova_decision.processing import _structured_image

        for width in (16, 1568, 1569):
            with BytesIO() as stream:
                Image.new("RGB", (width, 16)).save(stream, format="PNG")
                url = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
            if width > 1568:
                with self.assertRaisesRegex(ValueError, "1568"):
                    _structured_image(url)
            else:
                self.assertEqual(_structured_image(url).size, (width, 16))
        for corrupt in (b"\x89PNG\r\n\x1a\n" + b"x" * 16, JPEG[:128]):
            with self.assertRaisesRegex(ValueError, "image"):
                _structured_image("data:image/jpeg;base64," + base64.b64encode(corrupt).decode())

    def test_asset_integrity_before_decoding(self):
        from PIL import Image

        image = Image.new("RGB", (16, 16))
        with BytesIO() as stream:
            image.save(stream, format="PNG")
            png = stream.getvalue()
        with BytesIO() as stream:
            image.save(stream, format="PNG", save_all=True, append_images=[Image.new("RGB", (16, 16), "red")])
            animated = stream.getvalue()
        for invalid in (png[:-12], png[:-1] + bytes([png[-1] ^ 1]), animated, JPEG[:-2]):
            asset = {"format": "png", "data_base64": base64.b64encode(invalid).decode()}
            with self.assertRaises(ValueError):
                normalize_request(request({"type": "box"}, state="ref", assets={"ref": asset}))

    def test_single_class_readouts(self):
        import torch
        from sensenova_decision.model import _classification

        for kind, key, criteria in (("score", "0", ["only"]), ("choice", "only", {"only": None})):
            answer = _classification(kind, [key], torch.tensor([-1.0]), criteria)
            self.assertEqual(answer["probabilities"], {key: 1.0})
            self.assertEqual(answer["confidence"], 1.0)
            self.assertEqual(answer[kind], 0.0 if kind == "score" else "only")

    def test_per_question_slots_and_native_limits(self):
        if __package__:
            from .test_processing import ProcessingTests
        else:
            from test_processing import ProcessingTests

        fixture = ProcessingTests()
        fixture.setUp()
        payload = {
            "model": "SenseNova-Decision", "state": {},
            "assets": {"ref": ASSET},
            "questions": {
                "q": {"type": "choice", "instructions": "Compare ref", "criteria": {"a": "ref", "b": None}},
                "plain": {"type": "noul", "criteria": {"true": "confirmed"}},
                "box": {"type": "box", "instructions": {"<image>": "the red parcel in ref"}},
                "score": {"type": "score", "instructions": None, "criteria": [{"level": "ref"}]},
            },
        }
        with patch.object(fixture.tokenizer, "encode", wraps=fixture.tokenizer.encode) as encode:
            questions = dict(fixture.encoder.encode(payload))
        prompt = encode.call_args_list[0].args[0]
        self.assertIn("Compare <|vision_start|>", prompt)
        self.assertIn("A: a: <|vision_start|>", prompt)
        self.assertEqual(len(questions["q"].inputs["image_grid_thw"]), 2)
        self.assertNotIn("pixel_values", questions["plain"].inputs)
        self.assertEqual(questions["box"].kind, "bbox")
        self.assertEqual(questions["score"].keys, ["0"])
        with self.assertRaisesRegex(ValueError, "2..10"):
            list(fixture.encoder.encode({"images": [], "questions": {"only": {"type": "score", "criteria": ["single"]}}}))
