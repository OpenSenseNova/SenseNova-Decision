"""Opt-in GGUF integration tests. Set SENSENOVA_DECISION_TEST_BINARY and SENSENOVA_DECISION_MODEL."""
import base64
import json
import os
from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
BINARY = os.environ.get("SENSENOVA_DECISION_TEST_BINARY")
MODEL = os.environ.get("SENSENOVA_DECISION_MODEL", ROOT / "model_gguf/model.gguf")
MODEL_NAME = "SenseNova-Decision"
# A small lossless image for checking the worker's image decoding.
PNG = {"format": "png", "data_base64": (
    "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAHElEQVR4nGP4TyJgoKcGBgbs"
    "aFQDfTUQB4aDBgDAen2fpitsVAAAAABJRU5ErkJggg=="
)}
NOUL = {"type": "noul", "instructions": "Is there a red object?"}


@unittest.skipUnless(BINARY, "Set SENSENOVA_DECISION_TEST_BINARY to run the GGUF worker")
class StructuredWorker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = (ROOT / "examples/assets/parcels.jpg").read_bytes()
        cls.jpeg = {"format": "jpeg", "data_base64": base64.b64encode(data).decode()}
        cls.worker = subprocess.Popen([BINARY, str(MODEL), "--worker"], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, encoding="utf-8")
        cls.addClassCleanup(cls.close_worker)
        if json.loads(cls.worker.stdout.readline()) != {"ready": True}:
            raise RuntimeError("GGUF worker did not become ready")

    @classmethod
    def close_worker(cls):
        cls.worker.stdin.close()
        cls.worker.stdout.close()
        cls.worker.wait(timeout=30)

    def request(self, request):
        self.worker.stdin.write(json.dumps(request) + "\n")
        self.worker.stdin.flush()
        return json.loads(self.worker.stdout.readline())

    def predict(self, request, status=200):
        result = self.request(request)
        self.assertEqual(result.get("status", 200), status, result)
        if status == 200:
            self.assertEqual(result["model"], MODEL_NAME)
            if not ("images" in request or "videos" in request):
                self.assertEqual(set(result), {"model", "answers", "usage"})
        return result

    def test_repeated_overlapping_ids_match_native_image_order(self):
        questions = {"n": NOUL}
        structured = self.predict({"model": MODEL_NAME, "questions": questions, "state": "pic-2, pic, pic-2",
                            "assets": {"pic": PNG, "pic-2": self.jpeg}})
        images = ["data:image/" + x["format"] + ";base64," + x["data_base64"]
                  for x in (self.jpeg, PNG, self.jpeg)]
        native = self.predict({"questions": questions, "images": images, "state": "<image>, <image>, <image>"})
        self.assertEqual(structured["usage"], native["usage"])
        self.assertAlmostEqual(structured["answers"]["n"]["noul"], native["answers"]["n"]["noul"], delta=1e-5)

    def test_many_image_references(self):
        images = ["data:image/png;base64," + PNG["data_base64"]] * 9
        state = " ".join(["ref"] * len(images))
        questions = {"q": NOUL}
        structured = self.predict({"state": state, "questions": questions, "assets": {"ref": PNG}})
        native = self.predict({"state": state.replace("ref", "<image>"), "questions": questions, "images": images})
        self.assertEqual(structured["usage"], native["usage"])
        self.assertEqual(structured["answers"], native["answers"])
        self.predict({"state": "", "images": images, "questions": {
            "q": {"type": "bbox", "image": 0, "instructions": "The parcel"}}}, 400)

    def test_assets_belong_to_the_referencing_question(self):
        score = {"type": "score", "instructions": {"view": ["Photo ref-A"]},
                 "criteria": [{"samples": ["ref-A", "ref-A"]}, "Absent"]}
        shared = {"model": MODEL_NAME, "state": {"ref-A": "Only values are expanded"}}
        image = dict(shared, assets={"ref-A": self.jpeg})
        together = self.predict(dict(image, questions={"n": NOUL, "s": score}))
        single = self.predict(dict(image, questions={"s": score}))
        text = self.predict(dict(shared, questions={"n": NOUL}))
        self.assertEqual(together["usage"]["input_tokens"],
                         single["usage"]["input_tokens"] + text["usage"]["input_tokens"])
        self.assertEqual(together["answers"]["s"]["legend"], {"0": score["criteria"][0], "1": "Absent"})
        self.assertEqual(together["answers"]["n"], text["answers"]["n"])
        self.assertGreater(single["usage"]["input_tokens"], text["usage"]["input_tokens"])

    def test_worker_batch_keeps_native_requests_independent(self):
        blue = (
            "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAFUlEQVR4nGNgYPhPIhrVMKph2GoA"
            "AJLb/wFh5Z4RAAAAAElFTkSuQmCC"
        )
        native = {"state": "", "questions": {"q": NOUL}}
        red_request = dict(native, images=["data:image/png;base64," + PNG["data_base64"]])
        blue_request = dict(native, images=["data:image/png;base64," + blue])
        longer = dict(red_request, state="Answer for this picture only.")
        structured = {"state": "ref", "questions": {"q": NOUL}, "assets": {"ref": PNG}}
        inputs = [red_request, blue_request, longer, structured]
        singles = [self.predict(request) for request in inputs]
        self.assertEqual(singles[0]["usage"], singles[1]["usage"])
        self.assertGreater(abs(singles[0]["answers"]["q"]["noul"] - singles[1]["answers"]["q"]["noul"]), 0.1)
        invalid = {"model": "wrong-model", **native}
        outputs = self.request([red_request, invalid, blue_request, longer, structured])
        self.assertEqual(len(outputs), 5)
        self.assertEqual(outputs[1]["status"], 400)
        for expected, actual in zip(singles, outputs[:1] + outputs[2:], strict=True):
            self.assertEqual(expected["usage"], actual["usage"])
            self.assertAlmostEqual(expected["answers"]["q"]["noul"], actual["answers"]["q"]["noul"], delta=0.02)
        self.assertEqual(self.predict(red_request), singles[0])

    def test_worker_rejects_out_of_range_batch_sizes(self):
        self.assertEqual(self.request([])["status"], 400)
        self.assertEqual(self.request([{}] * 9)["status"], 400)

    def test_invalid_assets_and_native_constraints_do_not_break_worker(self):
        box = {"model": MODEL_NAME, "state": "pic", "assets": {"pic": PNG}, "questions": {"q": {"type": "box"}}}
        truncated = base64.b64decode(PNG["data_base64"])[:-12]
        damaged = dict(PNG, data_base64=base64.b64encode(truncated).decode())
        self.predict(dict(box, assets={"pic": damaged}), 400)
        self.predict(dict(box, model="native"), 400)
        self.predict(dict(box, state="pic pic"), 400)
        self.predict(dict(box, state={"pic": "text"}, questions={"pic": NOUL}), 400)
        single = {"state": "", "questions": {"one": {"type": "choice", "criteria": {"a": None}}}}
        self.assertEqual(self.predict(single)["answers"]["one"]["probabilities"], {"a": 1})
        self.predict(dict(single, images=[]), 400)
        result = self.predict(dict(box, state="Look", questions={"q": {"type": "box", "instructions": ["pic"]}}))
        self.assertEqual(set(result["answers"]["q"]), {"type", "confidence", "box"})


if __name__ == "__main__":
    unittest.main()
