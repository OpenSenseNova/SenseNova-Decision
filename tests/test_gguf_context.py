"""Linux GGUF lifetime tests. Build --target gguf-context-probe and set
SENSENOVA_DECISION_TEST_PROBE to its path and SENSENOVA_DECISION_MODEL to the GGUF.
"""
import json
import os
from pathlib import Path
import subprocess
import unittest


PROBE = os.environ.get("SENSENOVA_DECISION_TEST_PROBE")
MODEL = os.environ.get("SENSENOVA_DECISION_MODEL", Path(__file__).resolve().parents[1] / "model_gguf/model.gguf")
RETAIN = "SENSENOVA_DECISION_MAX_RETAINED_CTX"
LIMIT = "SENSENOVA_DECISION_MAX_CTX"
SHORT = {"state": "There is a red object.", "questions": {"q": {"type": "noul", "instructions": "Is there a red object?"}}}
CHECK = {"type": "noul", "instructions": "Was Alpha delivered before noon?", "criteria": {"true": "Yes", "false": "No"}}
# The template and question account for 193 tokens in this model. Verify via usage.
LONG = {"state": "Shipment Alpha was delivered before noon.\nFiller log:" + " parcel" * 3903,
        "questions": {"check": CHECK}}


@unittest.skipUnless(PROBE, "Set SENSENOVA_DECISION_TEST_PROBE to run the GGUF context probe")
class ContextLifetime(unittest.TestCase):
    def run_worker(self, requests, **settings):
        env = os.environ.copy()
        for key in (LIMIT, RETAIN, "FAIL_GROWTH", "FAIL_FORWARD"):
            env.pop(key, None)
        env.update(settings)
        return subprocess.run([PROBE, str(MODEL), "--worker"], env=env, timeout=180,
                              input="".join(json.dumps(r) + "\n" for r in requests),
                              capture_output=True, text=True)

    def check_worker(self, requests, events, **settings):
        proc = self.run_worker(requests, **settings)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        ready, *responses = map(json.loads, proc.stdout.splitlines())
        self.assertEqual(ready, {"ready": True})
        self.assertEqual(len(responses), len(requests))
        self.assertEqual([s[4:] for s in proc.stderr.splitlines() if s.startswith("ctx:")], events)
        return responses

    def test_invalid_retention_limit(self):
        for value in ("0", "-1", "+1", " 256", "4k", str(2**64)):
            with self.subTest(value=value):
                proc = self.run_worker([], **{RETAIN: value})
                self.assertEqual(proc.returncode, 1)
                self.assertIn("invalid " + RETAIN, proc.stderr)

    def test_default_reuses_padded_4k_then_releases_larger_context(self):
        larger = dict(LONG, state=LONG["state"] + " parcel" * 257)
        first, second, big, small = self.check_worker(
            [LONG, LONG, larger, SHORT],
            ["new 4352", "clear", "clear", "free", "new 4608", "clear", "free", "new 256", "clear", "free"])
        self.assertEqual(first["usage"]["input_tokens"], 4096)
        self.assertEqual(first, second)
        self.assertEqual(big["usage"]["input_tokens"], 4353)
        self.assertIn("q", small["answers"])

    def test_temporary_context_shared_only_within_request(self):
        multi = dict(LONG, questions={"check": CHECK, "again": CHECK})
        before, result, after = self.check_worker(
            [SHORT, multi, SHORT],
            ["new 256", "clear", "free", "new 4352", "clear", "clear", "free", "new 256", "clear", "free"],
            **{RETAIN: "4096"})
        self.assertEqual(result["usage"], {"input_tokens": 8192, "output_tokens": 0})
        self.assertEqual(set(result["answers"]), {"check", "again"})
        self.assertEqual(before, after)

    def test_retention_uses_aligned_size_even_when_admission_clips_batch(self):
        too_long = dict(LONG, state=LONG["state"] + " parcel parcel")
        first, second, error = self.check_worker(
            [LONG, LONG, too_long], ["new 4352", "clear", "free"] * 2,
            **{LIMIT: "4097", RETAIN: "4097"})
        self.assertEqual(first, second)
        self.assertEqual(error["status"], 400)
        self.assertIn(LIMIT, error["error"])

    def test_rebuild_after_growth_and_forward_failures(self):
        for flag, failure in (("FAIL_GROWTH", ["allocation_failed"]),
                              ("FAIL_FORWARD", ["new 4352", "clear", "forward_failed", "free"])):
            with self.subTest(flag=flag):
                short = ["new 256", "clear", "free"]
                before, error, after = self.check_worker([SHORT, LONG, SHORT], short + failure + short,
                                                         **{RETAIN: "4096", flag: "1"})
                self.assertEqual(error["status"], 500)
                if flag == "FAIL_GROWTH":
                    self.assertEqual(error["code"], "out_of_memory")
                self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
