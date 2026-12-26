"""Unit tests for output profiles, post-readout rules, shared route resolution, and quickstart examples."""

from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import re
import tempfile
import threading
import unittest

from sensenova_decision.calibration import (
    DEFAULT_CONFIG_PATH,
    ProfileCalibrator,
    apply_noul_rule,
    build_model_routes,
    load_decisive_settings,
    normalize_profile,
    rating_stats,
    rescale_box_confidence,
    resolve_profile_and_route,
)
from sensenova_decision.structured import MODEL, format_response

ROOT = Path(__file__).resolve().parents[1]


class OutputProfileRulesTests(unittest.TestCase):
    def test_default_raw_profile_preserves_readouts_and_labels(self):
        for alias in ("raw", "default", "RAW"):
            self.assertEqual(normalize_profile(alias), "raw")

        cal = ProfileCalibrator("raw")
        native_noul = {"type": "noul", "noul": 0.5}
        self.assertEqual(cal.apply_answer(native_noul), {"type": "noul", "noul": 0.5})

        native_bbox = {
            "type": "bbox",
            "image": 0,
            "coordinate_format": "normalized_xyxy",
            "bbox": {"x1": 0.1, "y1": 0.2, "x2": 0.4, "y2": 0.7},
            "confidence": 0.75,
            "confidence_type": "predicted_iou",
        }
        self.assertEqual(cal.apply_answer(native_bbox), native_bbox)

        structured_req = {
            "state": "photo",
            "questions": {
                "q_noul": {"type": "noul", "instructions": "Loaded?"},
                "q_box": {"type": "box", "instructions": "Find parcel"},
            },
        }
        formatted = format_response(
            structured_req,
            {
                "model": MODEL,
                "answers": {
                    "q_noul": cal.apply_answer(native_noul),
                    "q_box": cal.apply_answer(native_bbox),
                },
                "usage": {"input_tokens": 12, "output_tokens": 0},
            },
        )
        self.assertEqual(set(formatted), {"model", "answers", "usage"})
        self.assertEqual(formatted["answers"]["q_noul"], {"type": "noul", "noul": 0.5})
        self.assertEqual(
            formatted["answers"]["q_box"],
            {
                "type": "box",
                "box": {"top": 0.2, "bottom": 0.7, "left": 0.1, "right": 0.4},
                "confidence": 0.75,
            },
        )

    def test_decisive_noul_binary_threshold_boundaries_and_tie_direction(self):
        cal = ProfileCalibrator("decisive")
        expected_sha = hashlib.sha256(DEFAULT_CONFIG_PATH.read_bytes()).hexdigest()
        meta = cal.describe_profile("decisive")
        self.assertEqual(meta["config_sha256"], expected_sha)
        self.assertEqual(meta["noul_rule"], "binary_threshold_v1")

        cases = [
            (0.0, 0.0),
            (0.12, 0.12),
            (0.199, 0.199),
            (0.20, 0.199),
            (0.499999, 0.199),
            (0.5, 0.801),
            (0.62, 0.801),
            (0.80, 0.801),
            (0.801, 0.801),
            (0.93, 0.93),
            (1.0, 1.0),
        ]
        for raw_val, expected_val in cases:
            with self.subTest(raw_val=raw_val):
                out = cal.apply_answer({"type": "noul", "noul": raw_val})
                self.assertAlmostEqual(out["noul"], expected_val, places=12)
                self.assertEqual(out["raw_noul"], raw_val)
                self.assertEqual(out["noul_rule"], "binary_threshold_v1")
                self.assertEqual(out["threshold"], 0.5)
                self.assertTrue(out["tie_breaks_true"])
                self.assertEqual(out["decisive_floor"], 0.801)

        tie_false = ProfileCalibrator("decisive", settings_overrides={"tie_breaks_true": False})
        out_tie_false = tie_false.apply_answer({"type": "noul", "noul": 0.5})
        self.assertAlmostEqual(out_tie_false["noul"], 0.199, places=12)
        self.assertFalse(out_tie_false["tie_breaks_true"])

    def test_piecewise_smooth_noul_adjacent_floats_and_non_unit_temperature(self):
        cal_smooth = ProfileCalibrator(
            "decisive",
            settings_overrides={"noul_rule": "piecewise_smooth_v1"},
        )
        below_half = math.nextafter(0.5, 0.0)
        at_half = 0.5
        above_half = math.nextafter(0.5, 1.0)
        below_floor = math.nextafter(0.801, 0.0)

        samples = [
            0.0,
            0.199,
            math.nextafter(0.199, 1.0),
            0.25,
            0.40,
            below_half,
            at_half,
            above_half,
            0.65,
            below_floor,
            0.801,
            1.0,
        ]
        outputs = [cal_smooth.apply_answer({"type": "noul", "noul": x})["noul"] for x in samples]
        for idx in range(len(outputs) - 1):
            self.assertLessEqual(
                outputs[idx],
                outputs[idx + 1],
                f"Expected non-decreasing piecewise mapping at {samples[idx]} -> {samples[idx + 1]}",
            )
        self.assertLessEqual(
            cal_smooth.apply_answer({"type": "noul", "noul": below_half})["noul"],
            0.1998 + 1e-12,
        )
        self.assertGreaterEqual(
            cal_smooth.apply_answer({"type": "noul", "noul": at_half})["noul"],
            0.8002 - 1e-12,
        )

        cal_temp = ProfileCalibrator(
            "decisive",
            settings_overrides={"temperature_by_type": {"choice": 0.5, "noul": 0.5, "score": 0.5}},
        )
        scaled_high = cal_temp.apply_answer({"type": "noul", "noul": 0.9})
        self.assertGreater(scaled_high["noul"], 0.98)
        self.assertEqual(scaled_high["raw_noul"], 0.9)
        _, changed = apply_noul_rule(0.9, temperature=0.5)
        self.assertTrue(changed)

        scaled_choice = cal_temp.apply_answer(
            {
                "type": "choice",
                "choice": "a",
                "probabilities": {"a": 0.7, "b": 0.3},
                "confidence": 0.4,
            }
        )
        scaled_score = cal_temp.apply_answer(
            {
                "type": "score",
                "score": 0.7,
                "probabilities": {"0": 0.3, "1": 0.7},
                "confidence": 0.4,
                "legend": {"0": "Low", "1": "High"},
            }
        )
        structured_decisive = format_response(
            {
                "state": "s",
                "questions": {
                    "qn": {"type": "noul", "instructions": "ok?"},
                    "qc": {"type": "choice", "criteria": {"a": "A", "b": "B"}},
                    "qs": {"type": "score", "criteria": ["Low", "High"]},
                },
            },
            {
                "model": MODEL,
                "answers": {"qn": scaled_high, "qc": scaled_choice, "qs": scaled_score},
                "usage": {"input_tokens": 9, "output_tokens": 0},
            },
        )
        self.assertEqual(structured_decisive["answers"]["qn"]["threshold"], 0.5)
        self.assertTrue(structured_decisive["answers"]["qn"]["tie_breaks_true"])
        self.assertEqual(structured_decisive["answers"]["qn"]["decisive_floor"], 0.801)
        self.assertEqual(
            structured_decisive["answers"]["qc"]["raw_probabilities"],
            {"a": 0.7, "b": 0.3},
        )
        self.assertEqual(
            structured_decisive["answers"]["qs"]["raw_probabilities"],
            {"0": 0.3, "1": 0.7},
        )

    def test_decisive_box_logit_scale_and_label_consistency(self):
        cal = ProfileCalibrator("decisive")
        coords = {"x1": 0.125, "y1": 0.25, "x2": 0.625, "y2": 0.875}

        def make_native(conf):
            return {
                "type": "bbox",
                "image": 0,
                "coordinate_format": "normalized_xyxy",
                "bbox": dict(coords),
                "confidence": conf,
                "confidence_type": "predicted_iou",
            }

        structured_req = {"state": "img", "questions": {"b": {"type": "box"}}}

        for raw_conf, expected_conf in [
            (0.0, 1.0 / (1.0 + ((1.0 - 1e-6) / 1e-6) ** 2)),
            (0.5, 0.5),
            (0.75, 0.9),
            (1.0, 1.0 / (1.0 + (1e-6 / (1.0 - 1e-6)) ** 2)),
        ]:
            with self.subTest(raw_conf=raw_conf):
                native_out = cal.apply_answer(make_native(raw_conf))
                self.assertEqual(native_out["bbox"], coords)
                self.assertAlmostEqual(native_out["confidence"], expected_conf, places=12)
                self.assertEqual(native_out["raw_confidence"], raw_conf)
                self.assertEqual(native_out["confidence_type"], "logit_scaled_iou")
                self.assertEqual(native_out["confidence_rule"], "logit_scale_v1")

                structured_out = format_response(
                    structured_req,
                    {
                        "model": MODEL,
                        "answers": {"b": native_out},
                        "usage": {"input_tokens": 10, "output_tokens": 0},
                    },
                )["answers"]["b"]
                self.assertEqual(
                    structured_out["box"],
                    {"top": 0.25, "bottom": 0.875, "left": 0.125, "right": 0.625},
                )
                self.assertAlmostEqual(structured_out["confidence"], expected_conf, places=12)
                self.assertEqual(structured_out["raw_confidence"], raw_conf)
                self.assertEqual(structured_out["confidence_type"], "logit_scaled_iou")
                self.assertEqual(structured_out["confidence_rule"], "logit_scale_v1")

        none_out = cal.apply_answer(make_native(None))
        self.assertIsNone(none_out["confidence"])
        self.assertNotIn("raw_confidence", none_out)
        self.assertEqual(none_out["confidence_type"], "predicted_iou")

        for non_finite in (float("nan"), float("inf"), float("-inf")):
            val, applied = rescale_box_confidence(non_finite)
            self.assertFalse(applied)
            if math.isnan(non_finite):
                self.assertTrue(math.isnan(val))

        cal_identity = ProfileCalibrator(
            "decisive",
            settings_overrides={"box_logit_scale": {"a": 1.0, "b": 0.0}},
        )
        id_out = cal_identity.apply_answer(make_native(0.75))
        self.assertEqual(id_out["confidence"], 0.75)
        self.assertEqual(id_out["confidence_type"], "predicted_iou")
        self.assertNotIn("raw_confidence", id_out)

    def test_profile_validation_rejects_booleans_null_and_invalid_types(self):
        for bad_profile in (None, True, False, 1, ["raw"], {"profile": "raw"}, "unknown", "custom_profile"):
            with self.subTest(bad_profile=bad_profile):
                with self.assertRaises(ValueError):
                    normalize_profile(bad_profile)
        self.assertIsNone(normalize_profile(None, allow_none=True))

        bad_overrides = [
            {"decisive_floor": True},
            {"threshold": False},
            {"tie_breaks_true": 1},
            {"smooth_gamma": True},
            {"smooth_margin": False},
            {"temperature_by_type": {"choice": True, "noul": 1.0, "score": 1.0}},
            {"box_logit_scale": {"a": True, "b": 0.0}},
            {"box_logit_scale": {"a": 2.0, "b": False}},
            {"box_logit_scale": {"a": -1.0, "b": 0.0}},
            {"profile": "raw"},
            {"profile": True},
            {"schema_version": 33},
            {"schema_version": True},
            {"box_confidence_rule": "identity"},
            {"decisive_floor": 0.85, "noul_floor": 0.90},
            {"noul_rule": "binary_threshold_v1", "noul_mode": "piecewise_smooth_v1"},
            {"unknown_setting_key": 123},
        ]
        for ov in bad_overrides:
            with self.subTest(override=ov):
                with self.assertRaises(ValueError):
                    load_decisive_settings(overrides=ov)

        default_settings = load_decisive_settings()
        self.assertEqual(default_settings["sha256_source"], "file_bytes")
        self.assertEqual(default_settings["config_sha256"], default_settings["file_sha256"])
        self.assertEqual(len(default_settings["canonical_sha256"]), 64)

        legacy_override = load_decisive_settings(overrides={"noul_floor": 0.92})
        self.assertAlmostEqual(legacy_override["decisive_floor"], 0.92)
        self.assertEqual(legacy_override["sha256_source"], "canonical_json")
        self.assertEqual(legacy_override["config_sha256"], legacy_override["canonical_sha256"])
        self.assertEqual(legacy_override["file_sha256"], default_settings["file_sha256"])
        self.assertNotEqual(legacy_override["config_sha256"], default_settings["config_sha256"])

    def test_concurrent_lazy_settings_load_and_shared_rating_stats(self):
        cal = ProfileCalibrator("raw")
        results = []

        def worker():
            results.append(cal.apply_answer({"type": "noul", "noul": 0.5}, profile="decisive")["noul"])

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(results, [0.801] * 8)

        mean, conc = rating_stats({"0": 0.25, "1": 0.75}, "1")
        self.assertAlmostEqual(mean, 0.75)
        self.assertAlmostEqual(conc, 0.5)

    def test_gradio_render_answers_distinguishes_raw_probability_from_decisive_scores(self):
        import gradio_app as ui

        cal = ProfileCalibrator("decisive")
        questions = {
            "tie_q": {"type": "noul", "instructions": "Loaded?"},
            "high_q": {"type": "noul", "instructions": "Verified?"},
            "parcel": {"type": "bbox", "instructions": "Red parcel"},
        }
        raw_answers = {
            "tie_q": {"type": "noul", "noul": 0.5},
            "high_q": {"type": "noul", "noul": 0.9},
            "parcel": {
                "type": "bbox",
                "image": 0,
                "coordinate_format": "normalized_xyxy",
                "bbox": {"x1": 0.1, "y1": 0.2, "x2": 0.4, "y2": 0.6},
                "confidence": 0.75,
                "confidence_type": "predicted_iou",
            },
        }
        raw_resp = {"answers": raw_answers, "usage": {"input_tokens": 18}}
        zh_raw = ui.render_answers(raw_resp, questions, "zh")
        en_raw = ui.render_answers(raw_resp, questions, "en")
        self.assertIn("为真概率 · 50.00%", zh_raw)
        self.assertIn("P(true) · 50.00%", en_raw)
        self.assertIn("75.00%", zh_raw)

        dec_answers = cal.apply_answers(raw_answers, profile="decisive")
        dec_resp = {"answers": dec_answers, "usage": {"input_tokens": 18}}
        zh_dec = ui.render_answers(dec_resp, questions, "zh")
        en_dec = ui.render_answers(dec_resp, questions, "en")

        self.assertNotIn("80.10%", zh_dec)
        self.assertNotIn("80.10%", en_dec)
        self.assertNotIn("为真概率 · 80", zh_dec)
        self.assertNotIn("P(true) · 80", en_dec)

        self.assertIn("原始为真概率 · 50.00%", zh_dec)
        self.assertIn("阈值决策分数", zh_dec)
        self.assertIn("binary_threshold_v1", zh_dec)
        self.assertIn("0.801", zh_dec)
        self.assertIn("0.900", zh_dec)
        self.assertIn("原始预测 IoU", zh_dec)
        self.assertIn("75.00%", zh_dec)
        self.assertIn("变换定位分数 (logit_scale_v1)", zh_dec)

        self.assertIn("Raw P(true) · 50.00%", en_dec)
        self.assertIn("Threshold decision score", en_dec)
        self.assertIn("Raw predicted IoU", en_dec)
        self.assertIn("Scaled box score (logit_scale_v1)", en_dec)


class SharedRouteResolutionTests(unittest.TestCase):
    def test_route_discovery_defaults_to_single_base_model(self):
        default_routes = build_model_routes()
        self.assertEqual(list(default_routes), ["SenseNova-Decision"])

        enabled_routes = build_model_routes(enable_profile_routes=True)
        self.assertEqual(
            list(enabled_routes),
            [
                "SenseNova-Decision",
                "SenseNova-Decision-raw",
                "SenseNova-Decision-decisive",
            ],
        )

    def test_shared_route_resolver_matrix_and_conflict_rejection(self):
        base_req = {"state": "s", "questions": {"q": {"type": "noul"}}}

        with self.assertRaisesRegex(ValueError, "--enable-profile-routes"):
            resolve_profile_and_route(
                {**base_req, "model": "SenseNova-Decision-decisive"},
                enable_profile_routes=False,
            )

        for bad_model in (None, 123, True, ["SenseNova-Decision"], {"name": "SenseNova-Decision"}):
            with self.subTest(bad_model=bad_model):
                with self.assertRaises(ValueError):
                    resolve_profile_and_route({**base_req, "model": bad_model})

        with self.assertRaisesRegex(ValueError, "allow-request-profile"):
            resolve_profile_and_route({**base_req, "profile": "decisive"}, allow_payload_profile=False)
        with self.assertRaises(ValueError):
            resolve_profile_and_route({**base_req, "profile": None}, allow_payload_profile=True)

        for startup_default in ("raw", "decisive"):
            res_omitted = resolve_profile_and_route(
                base_req,
                default_profile=startup_default,
                enable_profile_routes=True,
                allow_payload_profile=True,
            )
            self.assertEqual(res_omitted.response_model, "SenseNova-Decision")
            self.assertEqual(res_omitted.effective_profile, startup_default)

            for suffix, expected in (("raw", "raw"), ("decisive", "decisive")):
                route_name = f"SenseNova-Decision-{suffix}"
                res_route = resolve_profile_and_route(
                    {**base_req, "model": route_name},
                    default_profile=startup_default,
                    enable_profile_routes=True,
                    allow_payload_profile=True,
                )
                self.assertEqual(res_route.response_model, route_name)
                self.assertEqual(res_route.effective_profile, expected)
                self.assertEqual(res_route.clean_payload["model"], MODEL)

                res_match = resolve_profile_and_route(
                    {**base_req, "model": route_name, "profile": expected},
                    default_profile=startup_default,
                    enable_profile_routes=True,
                    allow_payload_profile=True,
                    explicit_profile=expected,
                )
                self.assertEqual(res_match.effective_profile, expected)

                opposite = "decisive" if expected == "raw" else "raw"
                with self.assertRaisesRegex(ValueError, "locks profile"):
                    resolve_profile_and_route(
                        {**base_req, "model": route_name},
                        default_profile=startup_default,
                        enable_profile_routes=True,
                        explicit_profile=opposite,
                    )
                with self.assertRaisesRegex(ValueError, "locks profile"):
                    resolve_profile_and_route(
                        {**base_req, "model": route_name, "profile": opposite},
                        default_profile=startup_default,
                        enable_profile_routes=True,
                        allow_payload_profile=True,
                    )


class QuickstartDocumentationSnippetsTests(unittest.TestCase):
    def test_bilingual_quickstart_python_snippets_run_in_empty_namespace(self):
        pattern = re.compile(r"```python\n(.*?)```", re.DOTALL)

        class _StubPredictor:
            def predict(self, payload, *, profile=None, include_profile_meta=False):
                assert isinstance(payload, dict) and "questions" in payload
                out = {"model": MODEL, "answers": {}, "usage": {"input_tokens": 8, "output_tokens": 0}}
                if include_profile_meta:
                    out["profile_meta"] = {"profile": profile or "raw"}
                return out

        for doc_rel in ("docs/safetensors-quickstart.md", "docs/safetensors-quickstart_CN.md"):
            text = (ROOT / doc_rel).read_text(encoding="utf-8")
            blocks = pattern.findall(text)
            self.assertGreaterEqual(len(blocks), 2, f"Expected Python blocks in {doc_rel}")
            for idx, code in enumerate(blocks):
                with self.subTest(doc=doc_rel, block=idx):
                    compile(code, f"{doc_rel}#block{idx}", "exec")
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        if "load_model(" in code:
                            patched = code.replace(
                                "from sensenova_decision import load_model",
                                "load_model = _stub_load_model",
                            )
                            ns = {"_stub_load_model": lambda *a, **kw: _StubPredictor()}
                            exec(patched, ns)
                        else:
                            with tempfile.TemporaryDirectory():
                                ns = {}
                                exec(code, ns)
                            self.assertIn("0.801", buf.getvalue())
                            self.assertIn("logit_scaled_iou", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
