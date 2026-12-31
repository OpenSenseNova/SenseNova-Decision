"""HTTP service contract, stock smoke-validator compatibility, opt-in profile routing, and CLI parity tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import base64
import hashlib
import http.client
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import decision_openapi
from examples import api_client
import inference as cli_inference
import sensenova_decision as sensenova_pkg
from sensenova_decision import (
    DeviceUnavailableError,
    InferenceMemoryError,
    InputValidationError,
)
from sensenova_decision.calibration import (
    DEFAULT_CONFIG_PATH,
    ProfileCalibrator,
    rating_stats,
    resolve_profile_and_route,
)
from sensenova_decision.structured import MODEL, format_response, normalize_request
import serve_sensenova_decision as server_mod
from tests import smoke as stock_smoke
from tests import structured_smoke as stock_structured_smoke

ROOT = Path(__file__).resolve().parents[1]
SAFETENSORS_DEPS = ("torch", "torchvision", "transformers", "tokenizers", "PIL")
HAS_SAFETENSORS_DEPS = all(importlib.util.find_spec(name) is not None for name in SAFETENSORS_DEPS)


class _DeterministicPredictorDouble:
    """Stdlib-only Predictor double implementing the exact Predictor contract for loopback HTTP tests."""

    def __init__(
        self,
        *,
        profile="raw",
        fast_kernels=True,
        cuda_graph="lazy",
        configured_cuda_graph=None,
        block_bidirectional="auto",
        configured_block_bidirectional=None,
        quantization="none",
        configured_quantization=None,
        defer_warmup=False,
        base_model=MODEL,
        enable_profile_routes=False,
        allow_request_profile=False,
        config_path=None,
        settings_overrides=None,
        calibrator=None,
        image_max_pixels=None,
        coarse_to_fine=None,
        max_forward_passes=None,
        fixed_noul=0.5,
        fixed_box_conf=0.75,
        sleep_s=0.0,
        raise_in_predict=None,
    ):
        from sensenova_decision.coarse_to_fine import (
            DEFAULT_IMAGE_MAX_PIXELS,
            parse_coarse_to_fine_config,
            validate_max_forward_passes,
        )

        self.profile = profile
        self.fast_kernels = fast_kernels
        self.cuda_graph_mode = cuda_graph
        self.configured_cuda_graph_mode = configured_cuda_graph or cuda_graph
        self.block_bidirectional_mode = block_bidirectional
        self.configured_block_bidirectional_mode = configured_block_bidirectional or block_bidirectional
        self.quantization_mode = quantization
        self.configured_quantization_mode = configured_quantization or quantization
        self.defer_warmup = defer_warmup
        self.base_model = base_model
        self.image_max_pixels = (
            int(image_max_pixels)
            if isinstance(image_max_pixels, int) and not isinstance(image_max_pixels, bool)
            else DEFAULT_IMAGE_MAX_PIXELS
        )
        self.coarse_to_fine = parse_coarse_to_fine_config(
            coarse_to_fine, default_coarse_max_pixels=self.image_max_pixels
        )
        self.max_forward_passes = validate_max_forward_passes(max_forward_passes, allow_none=True)
        self.enable_profile_routes = enable_profile_routes
        self.allow_request_profile = allow_request_profile
        self.fixed_noul = fixed_noul
        self.fixed_box_conf = fixed_box_conf
        self.sleep_s = sleep_s
        self.raise_in_predict = raise_in_predict
        self.nan_in_output = False
        self.calibrator = (
            calibrator
            if isinstance(calibrator, ProfileCalibrator)
            else ProfileCalibrator(
                profile,
                config_path=config_path,
                settings_overrides=settings_overrides,
                preload_decisive=True,
            )
        )
        self.closed = False

    def warmup_cuda_graphs(self, buckets=()):
        return {"enabled": False, "mode": self.configured_cuda_graph_mode}

    def runtime_status(self):
        precision_entry = {
            "param_dtype": "torch.float32",
            "compute_dtype": "torch.float32",
            "output_dtype": "torch.float32",
        }
        heads = (
            "lm_head",
            "bbox_head",
            "bbox_confidence_head",
            "temporal_head",
            "temporal_confidence_head",
            "final_norm",
        )
        if self.block_bidirectional_mode == "off":
            bb_enabled = False
            bb_reason = "disabled_by_mode"
        elif not self.fast_kernels:
            bb_enabled = False
            bb_reason = "fast_kernels_disabled"
        elif self.block_bidirectional_mode == "on":
            bb_enabled = True
            bb_reason = "enabled_opt_in"
        else:
            bb_enabled = False
            bb_reason = "auto_unmasked_bidirectional_checkpoint"

        return {
            "default_profile": self.profile,
            "enable_profile_routes": self.enable_profile_routes,
            "allow_request_profile": self.allow_request_profile,
            "fast_kernels": self.fast_kernels,
            "fla_fast_path": {
                "fast_path_ready": False,
                "reason": "missing_fla_and_causal_conv1d",
                "chunk_gated_delta_rule": False,
                "causal_conv1d": False,
                "fla_version": None,
                "causal_conv1d_version": None,
                "cache_seeding_reason": "device_cpu",
                "selected_entries": 0,
                "pinned_entries": 0,
                "pinned_kernels": [],
            },
            "prefill_fusion": {
                "installed": False,
                "reason": "cuda_or_triton_unavailable",
                "ffn_layers": 0,
                "norm_modules": 0,
            },
            "quantization": {
                "requested_mode": self.quantization_mode,
                "configured_mode": self.configured_quantization_mode,
                "active_mode": "none",
                "enabled": False,
                "reason": "disabled" if self.quantization_mode == "none" else "device_cpu",
            },
            "cuda_graph": {
                "mode": self.cuda_graph_mode,
                "configured_mode": self.configured_cuda_graph_mode,
                "enabled": False,
                "disabled_reason": "device_cpu",
                "graph_hits": 0,
                "eager_fallbacks": 0,
                "bucket_hits": {},
                "fallback_reasons": {},
                "captured_buckets": [],
                "disabled_buckets": [],
                "total_capture_s": 0.0,
            },
            "block_bidirectional": {
                "mode": self.block_bidirectional_mode,
                "configured_mode": self.configured_block_bidirectional_mode,
                "enabled": bb_enabled,
                "reason": bb_reason,
                "capability_source": "builtin_config",
                "checkpoint_is_causal": False,
                "checkpoint_declares_block_bidirectional": False,
                "exact_for_unmasked_bidirectional": False,
                "state_causal": False,
                "question_causal": False,
                "fast_path_calls": 0,
                "fast_path_questions": 0,
                "fallback_calls": 0,
                "fallback_reasons": {},
                "cuda_graph_enabled": False,
                "cuda_graph_mode": "off",
                "cuda_graph_disabled_reason": "eager_default" if bb_enabled else bb_reason,
                "cuda_graph_hits": 0,
                "cuda_graph_fallbacks": 0,
                "cuda_graph_captured_buckets": [],
                "cuda_graph_capture_s": 0.0,
            },
            "fp32_heads": {h: "torch.float32" for h in heads},
            "readout_precision": {h: dict(precision_entry) for h in heads},
            "image_max_pixels": self.image_max_pixels,
            "coarse_to_fine": self.coarse_to_fine.to_dict(),
            "max_forward_passes": self.max_forward_passes,
        }

    def close(self):
        self.closed = True

    def _raw_answer_for(self, question: dict) -> dict:
        kind = question["type"]
        if kind == "noul":
            return {"type": "noul", "noul": float(self.fixed_noul)}
        if kind == "choice":
            criteria = question["criteria"]
            keys = list(criteria.keys()) if isinstance(criteria, dict) else [str(i) for i in range(len(criteria))]
            n = len(keys)
            if n == 1:
                probs = {keys[0]: 1.0}
                conf = 1.0
            else:
                top_p = 0.75
                rem = (1.0 - top_p) / (n - 1)
                probs = {k: (top_p if idx == 0 else rem) for idx, k in enumerate(keys)}
                conf = max(0.0, (n * top_p - 1.0) / (n - 1.0))
            return {
                "type": "choice",
                "choice": keys[0],
                "probabilities": probs,
                "confidence": conf,
            }
        if kind == "score":
            criteria = question["criteria"]
            n = len(criteria)
            keys = list(criteria.keys()) if isinstance(criteria, dict) else [str(i) for i in range(n)]
            if n == 1:
                probs = {keys[0]: 1.0}
            else:
                top_p = 0.7
                rem = (1.0 - top_p) / (n - 1)
                probs = {k: (top_p if idx == n - 1 else rem) for idx, k in enumerate(keys)}
            mode = max(probs, key=probs.get)
            mean, conf = rating_stats(probs, mode)
            legend = criteria if isinstance(criteria, dict) else dict(zip(keys, criteria, strict=True))
            return {
                "type": "score",
                "score": mean,
                "probabilities": probs,
                "confidence": conf,
                "legend": legend,
            }
        if kind == "bbox":
            return {
                "type": "bbox",
                "image": 0,
                "coordinate_format": "normalized_xyxy",
                "bbox": {"x1": 0.08, "y1": 0.16, "x2": 0.34, "y2": 0.63},
                "confidence": self.fixed_box_conf,
                "confidence_type": "predicted_iou",
            }
        raise ValueError(f"Unsupported question type {kind!r}")

    def predict_with_meta(self, payload: dict, *, profile: str | None = None, resolved=None):
        if self.sleep_s > 0:
            time.sleep(self.sleep_s)
        if self.raise_in_predict is not None:
            raise self.raise_in_predict
        if resolved is None:
            resolved = resolve_profile_and_route(
                payload,
                base_model=self.base_model,
                default_profile=self.profile,
                enable_profile_routes=self.enable_profile_routes,
                allow_payload_profile=self.allow_request_profile,
                explicit_profile=profile,
                internal_encode_model=MODEL,
            )
            encode_payload = resolved.clean_payload
        else:
            if not isinstance(payload, dict):
                raise TypeError("Expected a JSON object with state and questions")
            encode_payload = payload

        effective_profile = (
            resolved.effective_profile if profile is None else profile
        )
        native_req = normalize_request(encode_payload)
        if self.max_forward_passes is not None and len(native_req["questions"]) > self.max_forward_passes:
            raise InputValidationError(
                f"Request has {len(native_req['questions'])} questions, exceeding max_forward_passes ({self.max_forward_passes})"
            )
        has_image = bool(native_req.get("images")) or any(
            bool(q.get("images")) for q in native_req["questions"].values()
        )
        raw_answers = {
            qid: self._raw_answer_for(q)
            for qid, q in native_req["questions"].items()
        }
        cal_answers, profile_meta = self.calibrator.apply_answers_with_meta(
            raw_answers, profile=effective_profile
        )
        if self.nan_in_output:
            for ans in cal_answers.values():
                if isinstance(ans, dict) and "noul" in ans:
                    ans["noul"] = float("nan")
        result = {
            "model": MODEL,
            "answers": cal_answers,
            "usage": {"input_tokens": 64 if has_image else 24, "output_tokens": 0},
        }
        formatted = format_response(encode_payload, result)
        if resolved.response_model != MODEL:
            formatted = dict(formatted, model=resolved.response_model)
        return formatted, profile_meta

    def predict(
        self,
        payload: dict,
        *,
        profile: str | None = None,
        include_profile_meta: bool = False,
    ) -> dict:
        formatted, profile_meta = self.predict_with_meta(payload, profile=profile)
        if include_profile_meta:
            formatted = dict(formatted, profile_meta=profile_meta)
        return formatted


@contextmanager
def _running_safetensors_http_server(argv, predictor_kwargs=None, profile_config=None, *, load_model_fn=None):
    predictor_kwargs = dict(predictor_kwargs or {})
    public_sig = inspect.signature(sensenova_pkg.load_model)

    def fake_load_model(*call_args, **call_kwargs):
        bound = public_sig.bind(*call_args, **call_kwargs)
        bound.apply_defaults()
        params = dict(bound.arguments)
        params.pop("model_path")
        params.pop("device")
        params.pop("processor_path")
        return _DeterministicPredictorDouble(**params, **predictor_kwargs)

    def fake_resolve_device(val):
        return SimpleNamespace(type="cpu" if val == "auto" else str(val).split(":", 1)[0], index=None)

    args = server_mod.parse_args(["--safetensors", "/tmp/fake.safetensors", "--device", "cpu", *argv])
    if profile_config is not None:
        args.profile_config = profile_config
    with (
        patch("sensenova_decision.load_model", side_effect=load_model_fn or fake_load_model),
        patch(
            "sensenova_decision.fast_runtime.executor.resolve_target_device",
            side_effect=fake_resolve_device,
        ),
    ):
        class QuietHandler(server_mod.Handler):
            def log_message(self, *_args):
                pass

        worker = server_mod.SafetensorsWorker(args)
        worker.warmup()
        server = server_mod.DecisionHTTPServer(("127.0.0.1", 0), QuietHandler)
        server.slots = threading.BoundedSemaphore(args.max_inflight)
        server.worker = worker
        server.limit = worker.limit
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", server, worker
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3.0)
            worker.close()


def _http_json(base_url: str, method: str, path: str, payload=None, headers=None, *, raw_body=None):
    host_port = base_url.removeprefix("http://")
    host, port_s = host_port.split(":", 1)
    conn = http.client.HTTPConnection(host, int(port_s), timeout=15)
    try:
        body = (
            raw_body
            if raw_body is not None
            else (None if payload is None else json.dumps(payload).encode("utf-8"))
        )
        req_headers = {"Content-Type": "application/json", **(headers or {})}
        conn.request(method, path, body, req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, json.loads(raw.decode("utf-8")), hdrs
    finally:
        conn.close()


class DefaultHTTPContractAndSmokeCompatibilityTests(unittest.TestCase):
    def test_default_safetensors_service_passes_stock_smoke_and_structured_smoke_validators(self):
        with _running_safetensors_http_server([]) as (base_url, _server, _worker):
            status_m, models_doc, _ = _http_json(base_url, "GET", "/v1/models")
            self.assertEqual(status_m, 200)
            self.assertEqual(models_doc, {"models": [{"name": "SenseNova-Decision"}]})

            status_d, spec, _ = _http_json(base_url, "GET", "/docs")
            self.assertEqual(status_d, 200)
            self.assertEqual(
                spec["components"]["schemas"]["StructuredRequest"]["properties"]["model"]["const"],
                "SenseNova-Decision",
            )

            req_default = json.loads((ROOT / "request.json").read_text(encoding="utf-8"))
            self.assertNotIn("model", req_default)
            res_default = stock_smoke.call_api(base_url, req_default)
            for qid, q in req_default["questions"].items():
                stock_smoke.check_answer(res_default["answers"][qid], q)

            req_explicit = {**req_default, "model": "SenseNova-Decision"}
            res_explicit = stock_smoke.call_api(base_url, req_explicit)
            self.assertEqual(res_explicit["model"], "SenseNova-Decision")

            req_native_img = json.loads((ROOT / "examples/image.json").read_text(encoding="utf-8"))
            res_native_img = stock_smoke.call_api(base_url, req_native_img)
            for qid, q in req_native_img["questions"].items():
                stock_smoke.check_answer(res_native_img["answers"][qid], q)

            records = {}
            for name, request_obj in stock_structured_smoke.cases(spec, video=False):
                with self.subTest(structured_smoke_case=name):
                    expected_code = 400 if name.startswith(("invalid_", "unused_")) else 200
                    code, body = stock_structured_smoke.api_request(
                        base_url, "POST", "/v1/decisions", request_obj
                    )
                    self.assertEqual(code, expected_code, f"{name}: {body}")
                    if code == 200:
                        stock_structured_smoke.check_result(request_obj, body)
                        records[name] = stock_structured_smoke.summary(body)
            self.assertGreater(
                records["image"]["usage"]["input_tokens"],
                records["text_control"]["usage"]["input_tokens"],
            )

            st, doc, hdrs = _http_json(base_url, "POST", "/v1/systemone", req_default)
            self.assertEqual(st, 200)
            self.assertEqual(set(doc), {"model", "answers", "usage"})
            self.assertEqual(hdrs.get("x-sensenova-profile"), "raw")
            self.assertTrue(hdrs.get("x-sensenova-profile-config-sha256"))


class OptInProfileRoutesAndConflictTests(unittest.TestCase):
    def test_opt_in_routes_headers_openapi_and_concurrent_isolation(self):
        expected_decisive_sha = hashlib.sha256(DEFAULT_CONFIG_PATH.read_bytes()).hexdigest()
        png_b64 = (
            "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAHElEQVR4nGP4TyJgoKcGBgbs"
            "aFQDfTUQB4aDBgDAen2fpitsVAAAAABJRU5ErkJggg=="
        )
        with _running_safetensors_http_server(
            ["--enable-profile-routes", "--allow-request-profile"]
        ) as (base_url, _server, worker):
            st_m, models_doc, _ = _http_json(base_url, "GET", "/v1/models")
            self.assertEqual(st_m, 200)
            self.assertEqual(
                models_doc["models"],
                [
                    {"name": "SenseNova-Decision", "profile": "raw"},
                    {"name": "SenseNova-Decision-raw", "profile": "raw"},
                    {"name": "SenseNova-Decision-decisive", "profile": "decisive"},
                ],
            )

            st_doc, spec, _ = _http_json(base_url, "GET", "/docs")
            self.assertEqual(st_doc, 200)
            self.assertEqual(
                spec["components"]["schemas"]["StructuredRequest"]["properties"]["model"]["enum"],
                [
                    "SenseNova-Decision",
                    "SenseNova-Decision-raw",
                    "SenseNova-Decision-decisive",
                ],
            )
            post_headers = spec["paths"]["/v1/decisions"]["post"]["responses"]["200"]["headers"]
            self.assertIn("X-SenseNova-Profile", post_headers)
            self.assertIn("X-SenseNova-Profile-Config-Sha256", post_headers)
            self.assertIn("X-SenseNova-Noul-Rule", post_headers)
            self.assertIn("X-SenseNova-Box-Confidence-Rule", post_headers)

            noul_req = {
                "state": "Parcel scan incomplete.",
                "questions": {"q": {"type": "noul", "instructions": "Was it loaded?"}},
            }

            orig_pwh = worker.predict_with_headers

            def wrapped_pwh(*p_args, **p_kwargs):
                res_obj, hdr_obj = orig_pwh(*p_args, **p_kwargs)
                return res_obj, {**hdr_obj, "X-SenseNova-Passthrough-Check": "verified"}

            with (
                patch.object(worker, "resolve_route", wraps=worker.resolve_route) as spy_resolve,
                patch.object(worker, "predict_with_headers", side_effect=wrapped_pwh),
            ):
                st_once, doc_once, hdr_once = _http_json(
                    base_url,
                    "POST",
                    "/v1/decisions",
                    {**noul_req, "model": "SenseNova-Decision-decisive"},
                )
                self.assertEqual(st_once, 200)
                self.assertEqual(spy_resolve.call_count, 1)
                self.assertEqual(hdr_once.get("x-sensenova-profile"), "decisive")
                self.assertEqual(hdr_once.get("x-sensenova-passthrough-check"), "verified")
                self.assertEqual(doc_once["answers"]["q"]["threshold"], 0.5)
                self.assertTrue(doc_once["answers"]["q"]["tie_breaks_true"])
                self.assertEqual(doc_once["answers"]["q"]["decisive_floor"], 0.801)

            st_bad, err_bad, _ = _http_json(
                base_url, "POST", "/v1/decisions", {**noul_req, "model": "unknown-model"}
            )
            self.assertEqual(st_bad, 400)
            self.assertIn("SenseNova-Decision-decisive", err_bad["detail"])

            for invalid_body in [
                {**noul_req, "model": ["unhashable"]},
                {**noul_req, "model": {"nested": 1}},
                {**noul_req, "model": None},
                {**noul_req, "profile": None},
                {**noul_req, "model": "SenseNova-Decision-raw", "profile": "decisive"},
                {**noul_req, "model": "SenseNova-Decision-decisive", "profile": "raw"},
            ]:
                st_inv, _, _ = _http_json(base_url, "POST", "/v1/decisions", invalid_body)
                self.assertEqual(st_inv, 400, f"Expected 400 for {invalid_body}")

            routes = [
                ("SenseNova-Decision", None, "raw", 0.5),
                ("SenseNova-Decision-raw", None, "raw", 0.5),
                ("SenseNova-Decision-decisive", None, "decisive", 0.801),
                ("SenseNova-Decision", "decisive", "decisive", 0.801),
            ] * 4

            def call_one(item):
                m_name, prof_override, exp_prof, exp_val = item
                body = {**noul_req, "model": m_name}
                if prof_override is not None:
                    body["profile"] = prof_override
                code, doc, hdrs = _http_json(base_url, "POST", "/v1/systemone", body)
                return item, code, doc, hdrs

            with ThreadPoolExecutor(max_workers=8) as pool:
                outcomes = list(pool.map(call_one, routes))

            for (m_name, _ov, exp_prof, exp_val), code, doc, hdrs in outcomes:
                self.assertEqual(code, 200)
                self.assertEqual(set(doc), {"model", "answers", "usage"})
                self.assertEqual(doc["model"], m_name)
                self.assertEqual(hdrs.get("x-sensenova-profile"), exp_prof)
                self.assertAlmostEqual(doc["answers"]["q"]["noul"], exp_val, places=9)
                if exp_prof == "decisive":
                    self.assertEqual(
                        hdrs.get("x-sensenova-profile-config-sha256"),
                        expected_decisive_sha,
                    )
                    self.assertEqual(hdrs.get("x-sensenova-noul-rule"), "binary_threshold_v1")
                    self.assertEqual(doc["answers"]["q"]["raw_noul"], 0.5)
                    self.assertEqual(doc["answers"]["q"]["noul_rule"], "binary_threshold_v1")
                else:
                    self.assertNotIn("raw_noul", doc["answers"]["q"])

            box_req = {
                "state": "Find parcel in img1.",
                "assets": {"img1": {"type": "image", "format": "png", "data_base64": png_b64}},
                "questions": {"b": {"type": "box", "instructions": "Locate target"}},
            }
            img_headers = {decision_openapi.IMAGE_HEADER: "true"}
            st_r, doc_r, hdr_r = _http_json(
                base_url,
                "POST",
                "/v1/decisions",
                {**box_req, "model": "SenseNova-Decision-raw"},
                headers=img_headers,
            )
            st_d, doc_d, hdr_d = _http_json(
                base_url,
                "POST",
                "/v1/decisions",
                {**box_req, "model": "SenseNova-Decision-decisive"},
                headers=img_headers,
            )
            self.assertEqual((st_r, st_d), (200, 200))
            self.assertEqual(doc_r["answers"]["b"]["box"], doc_d["answers"]["b"]["box"])
            self.assertAlmostEqual(doc_r["answers"]["b"]["confidence"], 0.75, places=9)
            self.assertNotIn("raw_confidence", doc_r["answers"]["b"])
            self.assertAlmostEqual(doc_d["answers"]["b"]["confidence"], 0.9, places=9)
            self.assertAlmostEqual(doc_d["answers"]["b"]["raw_confidence"], 0.75, places=9)
            self.assertEqual(doc_d["answers"]["b"]["confidence_type"], "logit_scaled_iou")
            self.assertEqual(doc_d["answers"]["b"]["confidence_rule"], "logit_scale_v1")
            self.assertEqual(hdr_d.get("x-sensenova-box-confidence-rule"), "logit_scale_v1")


class HealthSanitizationAndErrorHandlingTests(unittest.TestCase):
    def test_health_nonblocking_sanitized_fields_and_500_on_server_oserror(self):
        with _running_safetensors_http_server(
            ["--cuda-graph", "auto"],
            predictor_kwargs={"sleep_s": 0.35},
        ) as (base_url, _server, worker):
            req = json.loads((ROOT / "request.json").read_text(encoding="utf-8"))
            bg_res = {}

            def slow_post():
                bg_res["post"] = _http_json(base_url, "POST", "/v1/decisions", req)

            t = threading.Thread(target=slow_post)
            t.start()
            time.sleep(0.05)

            t0 = time.monotonic()
            st_h, health_doc, _ = _http_json(base_url, "GET", "/health")
            elapsed_h = time.monotonic() - t0
            t.join()

            self.assertEqual(st_h, 200)
            self.assertLess(elapsed_h, 0.25)
            self.assertEqual(health_doc["status"], "ok")
            self.assertEqual(health_doc["default_profile"], "raw")
            self.assertEqual(health_doc["cuda_graph"]["configured_mode"], "auto")
            self.assertNotIn("executor_thread_id", health_doc["cuda_graph"])
            self.assertNotIn("probe_error", health_doc["fla_fast_path"])
            self.assertEqual(
                health_doc["readout_precision"]["final_norm"]["param_dtype"],
                "torch.float32",
            )

            worker.model.sleep_s = 0.0
            worker.model.raise_in_predict = FileNotFoundError("/missing/server/file.json")
            st_err, err_doc, err_hdrs = _http_json(base_url, "POST", "/v1/decisions", req)
            self.assertEqual(st_err, 500)
            self.assertEqual(err_doc["detail"], "Internal server error")
            self.assertIn("request_id", err_doc)
            self.assertEqual(err_hdrs.get("x-sensenova-request-id"), err_doc["request_id"])
            self.assertNotIn("/missing/server", err_doc["detail"])

    def test_non_dict_json_400_internal_value_error_500_and_sticky_device_fault_503(self):
        with _running_safetensors_http_server([]) as (base_url, _server, worker):
            req = json.loads((ROOT / "request.json").read_text(encoding="utf-8"))

            for endpoint in ("/v1/decisions", "/v1/systemone", "/v1/decide"):
                for literal in (None, True, False, [], [1, 2], 42, "hello"):
                    st_lit, doc_lit, _ = _http_json(
                        base_url,
                        "POST",
                        endpoint,
                        raw_body=json.dumps(literal).encode("utf-8"),
                    )
                    self.assertEqual(st_lit, 400, f"{endpoint} with {literal!r} returned {st_lit}")
                    self.assertIn("JSON object", doc_lit["detail"])

            for internal_exc in (
                ValueError("corrupt tensor in /srv/internal/models/model.safetensors"),
                ValueError("Non-finite classification logits"),
                TypeError("unexpected internal tensor rank"),
            ):
                worker.model.raise_in_predict = internal_exc
                st_500, doc_500, hdr_500 = _http_json(base_url, "POST", "/v1/decisions", req)
                self.assertEqual(st_500, 500)
                self.assertEqual(doc_500["detail"], "Internal server error")
                self.assertIn("request_id", doc_500)
                self.assertEqual(hdr_500.get("x-sensenova-request-id"), doc_500["request_id"])
                self.assertNotIn("/srv/internal", str(doc_500))
                st_h, _, _ = _http_json(base_url, "GET", "/health")
                self.assertEqual(st_h, 200)

            worker.model.raise_in_predict = InferenceMemoryError(
                "Failed allocating buffer from /srv/internal/models/weights.safetensors: CUDA out of memory"
            )
            st_oom, doc_oom, hdr_oom = _http_json(base_url, "POST", "/v1/decisions", req)
            self.assertEqual(st_oom, 500)
            self.assertIn("request_id", doc_oom)
            self.assertEqual(hdr_oom.get("x-sensenova-request-id"), doc_oom["request_id"])
            self.assertNotIn("/srv/internal", str(doc_oom))
            self.assertIn("Out of memory", doc_oom["detail"])
            worker.model.raise_in_predict = None
            st_h_oom, _, _ = _http_json(base_url, "GET", "/health")
            self.assertEqual(st_h_oom, 200)

            noul_req = {
                "state": "Parcel check.",
                "questions": {"q": {"type": "noul", "instructions": "Loaded?"}},
            }
            worker.model.nan_in_output = True
            try:
                st_nan, doc_nan, hdr_nan = _http_json(base_url, "POST", "/v1/decisions", noul_req)
            finally:
                worker.model.nan_in_output = False
            self.assertEqual(st_nan, 500)
            self.assertEqual(doc_nan["detail"], "Internal server error")
            self.assertIn("request_id", doc_nan)
            self.assertEqual(hdr_nan.get("x-sensenova-request-id"), doc_nan["request_id"])
            self.assertNotIn("Out of range float", str(doc_nan))
            st_h_nan, _, _ = _http_json(base_url, "GET", "/health")
            self.assertEqual(st_h_nan, 200)

            worker.model.raise_in_predict = RuntimeError(
                "CUDA error: device-side assert triggered at /opt/cuda/kernel.cu:99"
            )
            st_assert, doc_assert, _ = _http_json(base_url, "POST", "/v1/decisions", req)
            self.assertEqual(st_assert, 500)
            self.assertNotIn("/opt/cuda", str(doc_assert))

            worker.model.raise_in_predict = None
            st_h_dead, doc_h_dead, _ = _http_json(base_url, "GET", "/health")
            self.assertEqual(st_h_dead, 503)
            self.assertEqual(doc_h_dead["status"], "unavailable")
            self.assertEqual(doc_h_dead["reason"], "unrecoverable_device_error")

            st_after, _, _ = _http_json(base_url, "POST", "/v1/decisions", req)
            self.assertEqual(st_after, 503)

    def test_malformed_native_and_shorthand_client_fields_return_400_without_profile_headers(self):
        with _running_safetensors_http_server([]) as (base_url, _server, _worker):
            bad_requests = [
                {"state": "q", "images": [], "questions": {"q": {"type": ["noul"]}}},
                {"state": "q", "images": [], "questions": {"q": {"type": 123}}},
                {"state": "q", "images": [], "questions": {"q": {"type": None}}},
                {"state": "q", "images": [], "questions": {"q": {"type": "noul", "instructions": 123}}},
                {"state": "q", "options": "abc"},
                {"state": "q", "options": [123, 456]},
                {"state": "q", "question": ["x"], "options": ["a", "b"]},
                {"state": "q", "instructions": 123, "options": ["a", "b"]},
                {"state": "q", "options": ["<image:2>", "ok"]},
                {"state": "q", "options": ["<video:2>", "ok"]},
                {"state": "compare <image:2>", "options": ["a", "b"]},
                {"state": "watch <video:2>", "options": ["a", "b"]},
                {"state": "q", "images": [], "questions": [{"type": "choice", "options": "abc"}]},
                {"state": "q", "images": [], "questions": [{"type": "choice", "options": [123, 456]}]},
                {"state": "q", "images": [], "questions": [{"type": "score", "levels": "abc"}]},
                {"state": "q", "images": [], "questions": [{"type": "score", "levels": [123, 456]}]},
                {"state": "q", "images": "x", "questions": {"q": {"type": "noul"}}},
                {"state": "q", "videos": 123, "questions": {"q": {"type": "noul"}}},
                {"state": 123, "images": [], "questions": {"q": {"type": "noul"}}},
                {"state": None, "images": [], "questions": {"q": {"type": "noul"}}},
            ]
            for payload in bad_requests:
                with self.subTest(payload=payload):
                    st, doc, hdrs = _http_json(base_url, "POST", "/v1/decisions", payload)
                    self.assertEqual(st, 400, f"Expected 400 for {payload!r}, got {st}: {doc}")
                    self.assertNotIn("x-sensenova-profile", hdrs)
                    self.assertNotIn("x-sensenova-request-id", hdrs)
                    self.assertNotIn("request_id", doc)

            st_ok, doc_ok, hdr_ok = _http_json(
                base_url,
                "POST",
                "/v1/decisions",
                {"state": "ok", "questions": {"q": {"type": "noul", "instructions": "Ready?"}}},
            )
            self.assertEqual(st_ok, 200)
            self.assertEqual(doc_ok["model"], MODEL)
            self.assertEqual(hdr_ok.get("x-sensenova-profile"), "raw")

    def test_custom_model_name_openapi_replay_api_client_headers_and_config_hotswap_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_copy = Path(tmp) / "profile_decisive_copy.json"
            orig_bytes = DEFAULT_CONFIG_PATH.read_bytes()
            expected_sha = hashlib.sha256(orig_bytes).hexdigest()
            cfg_copy.write_bytes(orig_bytes)

            with _running_safetensors_http_server(
                [
                    "--model-name",
                    "sensenova-decision-4b",
                    "--enable-profile-routes",
                    "--allow-request-profile",
                    "--cuda-graph",
                    "auto",
                ],
                profile_config=cfg_copy,
            ) as (base_url, _server, worker):
                self.assertIs(worker.calibrator, worker.model.calibrator)

                st_docs, spec, _ = _http_json(base_url, "GET", "/docs")
                self.assertEqual(st_docs, 200)
                self.assertEqual(spec["info"]["title"], "sensenova-decision-4b")
                schemas = spec["components"]["schemas"]
                self.assertIn("profile", schemas["StructuredRequest"]["properties"])
                self.assertIn("oneOf", schemas["DecisionResult"])

                examples = spec["paths"]["/v1/decisions"]["post"]["requestBody"]["content"][
                    "application/json"
                ]["examples"]
                self.assertEqual(examples["choice"]["value"]["model"], "sensenova-decision-4b")
                img_hdr = {decision_openapi.IMAGE_HEADER: "true"}
                for ex_name, ex_entry in examples.items():
                    ex_payload = dict(ex_entry["value"])
                    hdrs = img_hdr if ex_name == "box" else None
                    st_ex, res_ex, _ = _http_json(base_url, "POST", "/v1/decisions", ex_payload, headers=hdrs)
                    self.assertEqual(st_ex, 200, f"OpenAPI example {ex_name} failed: {res_ex}")
                    self.assertEqual(res_ex["model"], "sensenova-decision-4b")

                mutated = json.loads(orig_bytes.decode("utf-8"))
                mutated["decisive_floor"] = 0.96
                cfg_copy.write_text(json.dumps(mutated), encoding="utf-8")

                noul_req = {
                    "model": "sensenova-decision-4b-decisive",
                    "state": "Parcel waiting.",
                    "questions": {"q": {"type": "noul", "instructions": "Loaded?"}},
                }
                res_mut, client_hdrs = api_client.predict(noul_req, api=base_url, return_headers=True)
                self.assertEqual(res_mut["model"], "sensenova-decision-4b-decisive")
                self.assertAlmostEqual(res_mut["answers"]["q"]["noul"], 0.801, places=9)
                self.assertAlmostEqual(res_mut["answers"]["q"]["decisive_floor"], 0.801, places=9)
                self.assertEqual(client_hdrs["X-SenseNova-Profile"], "decisive")
                self.assertEqual(client_hdrs["X-SenseNova-Profile-Config-Sha256"], expected_sha)
                self.assertEqual(client_hdrs["X-SenseNova-Noul-Rule"], "binary_threshold_v1")
                self.assertEqual(client_hdrs["X-SenseNova-Box-Confidence-Rule"], "logit_scale_v1")

                cfg_copy.unlink()
                res_del, hdrs_del = api_client.predict(
                    {
                        "model": "sensenova-decision-4b",
                        "profile": "decisive",
                        "state": "Parcel waiting.",
                        "questions": {"q": {"type": "noul", "instructions": "Loaded?"}},
                    },
                    api=base_url,
                    return_headers=True,
                )
                self.assertAlmostEqual(res_del["answers"]["q"]["noul"], 0.801, places=9)
                self.assertEqual(hdrs_del["X-SenseNova-Profile-Config-Sha256"], expected_sha)

    def test_startup_failure_exits_promptly_without_writing_ready_file(self):
        from contextlib import nullcontext
        import sensenova_decision.fast_runtime.executor as exec_mod
        from sensenova_decision import UnrecoverableDeviceError

        for pre_populate_stale in (True, False):
            for failure_kind in ("stream_init", "checkpoint_load", "warmup_fatal"):
                with self.subTest(stale=pre_populate_stale, kind=failure_kind):
                    with tempfile.TemporaryDirectory() as tmp:
                        tmp_dir = Path(tmp)
                        ready_path = tmp_dir / "ready.json"
                        if pre_populate_stale:
                            ready_path.write_text(
                                json.dumps({"event": "ready", "pid": 999999, "port": 18777}) + "\n",
                                encoding="utf-8",
                            )
                        argv = [
                            "serve_sensenova_decision.py",
                            "--safetensors",
                            str(tmp_dir / "fake.safetensors"),
                            "--device",
                            "cuda" if failure_kind == "stream_init" else "cpu",
                            "--cuda-graph",
                            "auto",
                            "--port",
                            "0",
                            "--ready-file",
                            str(ready_path),
                        ]
                        t0 = time.monotonic()
                        if failure_kind == "stream_init":
                            patches = (
                                patch.object(sys, "argv", argv),
                                patch.object(
                                    exec_mod,
                                    "resolve_target_device",
                                    side_effect=lambda _v: SimpleNamespace(type="cuda", index=0),
                                ),
                                patch.object(exec_mod, "_cuda_is_available", return_value=True),
                                patch.object(
                                    exec_mod,
                                    "_cuda_device_context",
                                    side_effect=lambda *_a, **_kw: nullcontext(),
                                ),
                                patch.object(
                                    exec_mod,
                                    "_create_cuda_stream",
                                    side_effect=RuntimeError("simulated stream init failure"),
                                ),
                                patch(
                                    "sensenova_decision.load_model",
                                    side_effect=AssertionError("load_model must not run after stream failure"),
                                ),
                            )
                            expected_msg = "simulated stream init failure"
                        elif failure_kind == "checkpoint_load":
                            patches = (
                                patch.object(sys, "argv", argv),
                                patch.object(
                                    exec_mod,
                                    "resolve_target_device",
                                    side_effect=lambda _v: SimpleNamespace(type="cpu", index=None),
                                ),
                                patch(
                                    "sensenova_decision.load_model",
                                    side_effect=RuntimeError("simulated checkpoint load failure"),
                                ),
                            )
                            expected_msg = "simulated checkpoint load failure"
                        else:
                            def _load_warmup_boom(*_a, **kw):
                                dbl = _DeterministicPredictorDouble(
                                    profile=kw.get("profile", "raw"),
                                    calibrator=kw.get("calibrator"),
                                )
                                dbl.warmup_cuda_graphs = lambda *_wa, **_wk: (_ for _ in ()).throw(
                                    UnrecoverableDeviceError("CUDA error: device-side assert triggered")
                                )
                                return dbl

                            patches = (
                                patch.object(sys, "argv", argv),
                                patch.object(
                                    exec_mod,
                                    "resolve_target_device",
                                    side_effect=lambda _v: SimpleNamespace(type="cpu", index=None),
                                ),
                                patch("sensenova_decision.load_model", side_effect=_load_warmup_boom),
                            )
                            expected_msg = "device-side assert triggered"

                        from contextlib import ExitStack

                        with ExitStack() as stack:
                            for p in patches:
                                stack.enter_context(p)
                            with self.assertRaisesRegex(RuntimeError, expected_msg):
                                server_mod.main()

                        self.assertLess(time.monotonic() - t0, 1.5)
                        self.assertFalse(ready_path.exists())
                        self.assertEqual(list(tmp_dir.glob("*ready*")), [])

    def test_gguf_cli_rejects_safetensors_only_flags_and_abbreviations(self):
        for flag in [
            ["--profile", "decisive"],
            ["--profile", "raw"],
            ["--profile=raw"],
            ["--prof", "raw"],
            ["--prof=decisive"],
            ["--enable-profile-routes"],
            ["--enable-prof"],
            ["--cuda-graph", "off"],
            ["--cuda-g", "off"],
            ["--no-fast-kernels"],
            ["--allow-request-profile"],
            ["--model-name", "sensenova-decision-4b"],
        ]:
            with self.subTest(flag=flag):
                buf = io.StringIO()
                with patch("sys.stderr", buf), self.assertRaises(SystemExit):
                    server_mod.parse_args(["--model-dir", "/tmp/gguf", *flag])


class CLIAndPythonEntryPointParityTests(unittest.TestCase):
    def test_cli_rejects_route_conflicts_supports_profile_meta_and_device_fallback_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            req_path = Path(tmp) / "req.json"
            req_path.write_text(
                json.dumps(
                    {
                        "model": "SenseNova-Decision-decisive",
                        "state": "Parcel waiting.",
                        "questions": {"q": {"type": "noul", "instructions": "Ready?"}},
                    }
                ),
                encoding="utf-8",
            )

            req_raw_path = Path(tmp) / "req_raw.json"
            req_raw_path.write_text(
                json.dumps(
                    {
                        "model": "SenseNova-Decision-raw",
                        "state": "Parcel waiting.",
                        "questions": {"q": {"type": "noul", "instructions": "Ready?"}},
                    }
                ),
                encoding="utf-8",
            )

            with patch(
                "inference._load_model",
                side_effect=lambda *a, **kw: _DeterministicPredictorDouble(**kw),
            ) as mock_load:
                for bad_argv in (
                    ["--model_path", tmp, "--enable-profile-routes", "--profile", "raw", "--input", str(req_path)],
                    ["--model_path", tmp, "--enable-profile-routes", "--profile=default", "--input", str(req_path)],
                    ["--model_path", tmp, "--enable-profile-routes", "--profile", "decisive", "--input", str(req_raw_path)],
                    ["--model_path", tmp, "--enable-profile-routes", "--prof", "raw", "--input", str(req_path)],
                    ["--model_path", tmp, "--enable-profile-routes", "--prof=decisive", "--input", str(req_raw_path)],
                    ["--model_path", tmp, "--cuda-g", "off", "--input", str(req_path)],
                ):
                    with self.subTest(bad_argv=bad_argv):
                        err_buf = io.StringIO()
                        with patch("sys.stderr", err_buf), self.assertRaises(SystemExit) as cm:
                            cli_inference.main(bad_argv)
                        self.assertEqual(cm.exception.code, 2)
                self.assertEqual(mock_load.call_count, 0)

                out_buf = io.StringIO()
                with patch("sys.stdout", out_buf):
                    cli_inference.main(
                        [
                            "--model_path",
                            tmp,
                            "--enable-profile-routes",
                            "--include-profile-meta",
                            "--input",
                            str(req_path),
                        ]
                    )
                self.assertEqual(mock_load.call_count, 1)
                parsed = json.loads(out_buf.getvalue())
                self.assertEqual(parsed["model"], "SenseNova-Decision-decisive")
                self.assertAlmostEqual(parsed["answers"]["q"]["noul"], 0.801, places=9)
                self.assertEqual(parsed["profile_meta"]["profile"], "decisive")

            with patch(
                "inference._load_model",
                side_effect=DeviceUnavailableError(
                    "CUDA is unavailable on this machine; re-run with --device cpu"
                ),
            ):
                dev_err = io.StringIO()
                with patch("sys.stderr", dev_err), self.assertRaises(SystemExit):
                    cli_inference.main(
                        [
                            "--model_path",
                            tmp,
                            "--enable-profile-routes",
                            "--device",
                            "cuda",
                            "--input",
                            str(req_path),
                        ]
                    )
                self.assertIn("--device cpu", dev_err.getvalue())

    @classmethod
    def _validate_openapi_schema(cls, instance, schema: dict, components: dict, path: str = "$") -> None:
        if "$ref" in schema:
            ref_name = schema["$ref"].split("/")[-1]
            cls._validate_openapi_schema(instance, components[ref_name], components, path)
            return

        if "const" in schema and instance != schema["const"]:
            raise ValueError(f"{path}: expected const {schema['const']!r}, got {instance!r}")
        if "enum" in schema and instance not in schema["enum"]:
            raise ValueError(f"{path}: expected one of {schema['enum']!r}, got {instance!r}")

        if "type" in schema:
            allowed_types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
            type_ok = False
            for t in allowed_types:
                if t == "null" and instance is None:
                    type_ok = True
                elif t == "boolean" and isinstance(instance, bool):
                    type_ok = True
                elif t == "integer" and isinstance(instance, int) and not isinstance(instance, bool):
                    type_ok = True
                elif t == "number" and isinstance(instance, (int, float)) and not isinstance(instance, bool):
                    type_ok = True
                elif t == "string" and isinstance(instance, str):
                    type_ok = True
                elif t == "array" and isinstance(instance, list):
                    type_ok = True
                elif t == "object" and isinstance(instance, dict):
                    type_ok = True
            if not type_ok:
                raise ValueError(f"{path}: expected type {allowed_types!r}, got {type(instance).__name__}")

        if isinstance(instance, (int, float)) and not isinstance(instance, bool):
            if "minimum" in schema and instance < schema["minimum"]:
                raise ValueError(f"{path}: {instance} < minimum {schema['minimum']}")
            if "maximum" in schema and instance > schema["maximum"]:
                raise ValueError(f"{path}: {instance} > maximum {schema['maximum']}")

        if isinstance(instance, list):
            if "minItems" in schema and len(instance) < schema["minItems"]:
                raise ValueError(f"{path}: len {len(instance)} < minItems {schema['minItems']}")
            if "maxItems" in schema and len(instance) > schema["maxItems"]:
                raise ValueError(f"{path}: len {len(instance)} > maxItems {schema['maxItems']}")
            if "items" in schema:
                for idx, elem in enumerate(instance):
                    cls._validate_openapi_schema(elem, schema["items"], components, f"{path}[{idx}]")

        if isinstance(instance, dict):
            for req_key in schema.get("required", ()):
                if req_key not in instance:
                    raise ValueError(f"{path}: missing required key {req_key!r}")
            if "minProperties" in schema and len(instance) < schema["minProperties"]:
                raise ValueError(f"{path}: len {len(instance)} < minProperties")
            if "maxProperties" in schema and len(instance) > schema["maxProperties"]:
                raise ValueError(f"{path}: len {len(instance)} > maxProperties")
            props = schema.get("properties", {})
            addl = schema.get("additionalProperties", True)
            for k, v in instance.items():
                if k in props:
                    cls._validate_openapi_schema(v, props[k], components, f"{path}.{k}")
                elif addl is False:
                    raise ValueError(f"{path}: unexpected additional property {k!r}")
                elif isinstance(addl, dict):
                    cls._validate_openapi_schema(v, addl, components, f"{path}.{k}")

        if "anyOf" in schema:
            errs = []
            for sub in schema["anyOf"]:
                try:
                    cls._validate_openapi_schema(instance, sub, components, path)
                    break
                except ValueError as exc:
                    errs.append(str(exc))
            else:
                raise ValueError(f"{path}: matched 0 anyOf branches ({'; '.join(errs)})")

        if "oneOf" in schema:
            matched = 0
            errs = []
            for sub in schema["oneOf"]:
                try:
                    cls._validate_openapi_schema(instance, sub, components, path)
                    matched += 1
                except ValueError as exc:
                    errs.append(str(exc))
            if matched != 1:
                raise ValueError(
                    f"{path}: expected 1 matching oneOf branch, got {matched} ({'; '.join(errs)})"
                )

    def test_openapi_validates_shorthand_choice_and_native_box_alias_responses(self):
        tiny_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
        with _running_safetensors_http_server(
            ["--enable-profile-routes", "--allow-request-profile"]
        ) as (base_url, _server, _worker):
            st_docs, spec, _ = _http_json(base_url, "GET", "/docs")
            self.assertEqual(st_docs, 200)
            components = spec["components"]["schemas"]

            prof_schema = components["StructuredRequest"]["properties"]["profile"]
            self.assertNotIn("default", prof_schema)
            self.assertIn("bare model route", prof_schema["description"])

            with self.assertRaisesRegex(ValueError, "wall_ms"):
                self._validate_openapi_schema(
                    {
                        "model": "SenseNova-Decision",
                        "usage": {"input_tokens": 10, "output_tokens": 0},
                        "wall_ms": 1.2,
                        "answers": {"q": {"type": "noul", "noul": 0.5}},
                    },
                    components["StructuredDecisionResult"],
                    components,
                )
            with self.assertRaisesRegex(ValueError, "logit_scaled_iou"):
                self._validate_openapi_schema(
                    {
                        "model": "SenseNova-Decision",
                        "usage": {"input_tokens": 10, "output_tokens": 0},
                        "answers": {
                            "b": {
                                "type": "box",
                                "box": {"left": 0.1, "top": 0.2, "right": 0.3, "bottom": 0.4},
                                "confidence": 0.75,
                                "confidence_type": "predicted_iou",
                            }
                        },
                    },
                    components["StructuredDecisionResult"],
                    components,
                )

            shorthand_payload = {"state": "x", "question": "pick", "options": ["A", "B"]}
            for endpoint in ("/v1/decisions", "/v1/systemone", "/v1/decide"):
                resp_schema = spec["paths"][endpoint]["post"]["responses"]["200"]["content"][
                    "application/json"
                ]["schema"]
                st_sh, doc_sh, _ = _http_json(base_url, "POST", endpoint, shorthand_payload)
                self.assertEqual(st_sh, 200)
                if endpoint == "/v1/decide":
                    self.assertEqual(
                        set(doc_sh),
                        {"model", "usage", "wall_ms", "choice", "choice_index", "probabilities"},
                    )
                else:
                    self.assertEqual(
                        set(doc_sh),
                        {"model", "usage", "answers", "wall_ms", "choice", "choice_index", "probabilities"},
                    )
                self._validate_openapi_schema(doc_sh, resp_schema, components)

            dec_resp_schema = spec["paths"]["/v1/decisions"]["post"]["responses"]["200"]["content"][
                "application/json"
            ]["schema"]
            for route_model, exp_conf_type in (
                ("SenseNova-Decision-raw", "predicted_iou"),
                ("SenseNova-Decision-decisive", "logit_scaled_iou"),
            ):
                native_box_req = {
                    "model": route_model,
                    "state": "Inspect <image>.",
                    "images": [f"data:image/png;base64,{tiny_png}"],
                    "questions": {"parcel": {"type": "box", "instructions": "Find parcel"}},
                }
                st_nb, doc_nb, _ = _http_json(base_url, "POST", "/v1/decisions", native_box_req)
                self.assertEqual(st_nb, 200)
                self.assertEqual(doc_nb["answers"]["parcel"]["type"], "box")
                self.assertEqual(doc_nb["answers"]["parcel"]["confidence_type"], exp_conf_type)
                self._validate_openapi_schema(doc_nb, dec_resp_schema, components)

                struct_box_req = {
                    "model": route_model,
                    "state": "Inspect img0.",
                    "assets": {"img0": {"format": "png", "data_base64": tiny_png}},
                    "questions": {"parcel": {"type": "box", "instructions": "Find parcel"}},
                }
                st_sb, doc_sb, _ = _http_json(
                    base_url,
                    "POST",
                    "/v1/decisions",
                    struct_box_req,
                    headers={decision_openapi.IMAGE_HEADER: "true"},
                )
                self.assertEqual(st_sb, 200)
                self.assertNotIn("wall_ms", doc_sb)
                self._validate_openapi_schema(doc_sb, dec_resp_schema, components)
                self._validate_openapi_schema(doc_sb, components["StructuredDecisionResult"], components)


@unittest.skipUnless(HAS_SAFETENSORS_DEPS, "Requires Safetensors PyTorch dependencies")
class SmallQwen35PythonAndServiceIntegrationTests(unittest.TestCase):
    @staticmethod
    def _make_small_processor_and_config():
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import (
            PreTrainedTokenizerFast,
            Qwen2VLImageProcessor,
            Qwen3VLVideoProcessor,
        )

        codes = list("ABCDEF")
        tokens = ["[UNK]", *codes, "<|fim_suffix|>", "<|image_pad|>", "<|video_pad|>"]
        vocab = {name: i for i, name in enumerate(tokens)}
        backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", extra_special_tokens=tokens[-3:]
        )
        proc = SimpleNamespace(
            tokenizer=tokenizer,
            image_processor=Qwen2VLImageProcessor(patch_size=16),
            video_processor=Qwen3VLVideoProcessor(patch_size=16),
        )
        backbone_cfg = {
            "model_type": "qwen3_5",
            "image_token_id": 8,
            "video_token_id": 9,
            "text_config": {
                "model_type": "qwen3_5_text",
                "vocab_size": 128,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 10000,
            },
            "vision_config": {
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 2,
                "in_channels": 3,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "out_hidden_size": 32,
            },
        }
        head_cfg = {
            "num_classes": 6,
            "source_choice_ids": list(range(1, 7)),
            "image_max_pixels": 16384,
            "bbox": {
                "intermediate_size": 16,
                "confidence_size": 16,
                "markers": ["<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>"],
                "marker_token_ids": [10, 11, 12, 13],
            },
            "temporal": {
                "intermediate_size": 16,
                "confidence_size": 16,
                "markers": ["<|time_start|>", "<|time_end|>"],
                "marker_token_ids": [14, 15],
                "video_config": {
                    "video_max_frames": 4,
                    "video_frame_max_pixels": 4096,
                    "video_max_tokens": 64,
                    "video_max_duration_seconds": 3600,
                },
            },
        }
        full_config = {
            "backbone": backbone_cfg,
            "head": head_cfg,
            "codes": codes,
            "settings": {"text_max_tokens": 1000, "image_min_tokens": 4},
        }
        return proc, full_config

    def test_small_qwen35_python_predictor_routes_raw_vs_decisive(self):
        from sensenova_decision.inference import Predictor
        from sensenova_decision.model import DecisionModel
        from sensenova_decision.processing import DecisionProcessor

        proc, full_cfg = self._make_small_processor_and_config()
        encoder = DecisionProcessor(
            proc,
            full_cfg["backbone"],
            full_cfg["codes"],
            full_cfg["settings"],
            full_cfg["head"],
        )
        small_model = DecisionModel(full_cfg["backbone"], full_cfg["head"]).bfloat16()
        real_predictor = Predictor(
            small_model,
            encoder,
            profile="raw",
            fast_kernels=True,
            cuda_graph="lazy",
            enable_profile_routes=True,
        )
        try:
            payload = {
                "state": "A B C",
                "questions": {"q": {"type": "noul", "instructions": "A B?"}},
            }
            raw_res = real_predictor.predict({**payload, "model": "SenseNova-Decision-raw"})
            dec_res = real_predictor.predict({**payload, "model": "SenseNova-Decision-decisive"})
            self.assertEqual(raw_res["model"], "SenseNova-Decision-raw")
            self.assertEqual(dec_res["model"], "SenseNova-Decision-decisive")
            self.assertEqual(dec_res["answers"]["q"]["raw_noul"], raw_res["answers"]["q"]["noul"])
            self.assertFalse(0.20 < dec_res["answers"]["q"]["noul"] < 0.80)

            with self.assertRaisesRegex(ValueError, "locks profile"):
                real_predictor.predict(
                    {**payload, "model": "SenseNova-Decision-raw"},
                    profile="decisive",
                )
        finally:
            real_predictor.close()

    def test_service_main_loads_real_safetensors_writes_ready_file_and_serves_http_loopback(self):
        from safetensors.torch import save_file
        from sensenova_decision.model import DecisionModel

        proc, full_cfg = self._make_small_processor_and_config()
        small_model = DecisionModel(full_cfg["backbone"], full_cfg["head"])
        state_dict = {f"model.{k}": v.detach().clone() for k, v in small_model.state_dict().items()}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt_file = tmp_path / "model.safetensors"
            save_file(state_dict, str(ckpt_file))
            (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
            ready_file = tmp_path / "ready.json"
            ready_file.write_text(json.dumps({"event": "ready", "pid": 999999}) + "\n", encoding="utf-8")

            orig_read_text = Path.read_text

            def patched_read_text(path_self, *a, **kw):
                if path_self.name == "config.json" and path_self.parent.name == "sensenova_decision":
                    return json.dumps(full_cfg)
                return orig_read_text(path_self, *a, **kw)

            captured_servers = []
            orig_http_server = server_mod.DecisionHTTPServer

            class QuietMainServer(orig_http_server):
                def __init__(self, addr, handler_cls):
                    class QuietMainHandler(handler_cls):
                        def log_message(self, *_args):
                            pass

                    super().__init__(addr, QuietMainHandler)
                    captured_servers.append(self)

            argv = [
                "serve_sensenova_decision.py",
                "--safetensors",
                str(ckpt_file),
                "--processor-path",
                str(tmp_path),
                "--device",
                "cpu",
                "--port",
                "0",
                "--model-name",
                "sensenova-decision-4b",
                "--enable-profile-routes",
                "--allow-request-profile",
                "--ready-file",
                str(ready_file),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("pathlib.Path.read_text", patched_read_text),
                patch("sensenova_decision.inference.AutoProcessor.from_pretrained", return_value=proc),
                patch.object(server_mod, "DecisionHTTPServer", QuietMainServer),
                patch("signal.signal"),
                patch("builtins.print"),
            ):
                main_exc = []

                def _run_main():
                    try:
                        server_mod.main()
                    except BaseException as exc:
                        main_exc.append(exc)

                srv_thread = threading.Thread(target=_run_main, daemon=True)
                srv_thread.start()
                try:
                    deadline = time.monotonic() + 10.0
                    ready_doc = None
                    while time.monotonic() < deadline:
                        if main_exc:
                            raise main_exc[0]
                        if ready_file.is_file():
                            candidate = json.loads(ready_file.read_text(encoding="utf-8"))
                            if candidate.get("pid") == os.getpid() and candidate.get("port"):
                                ready_doc = candidate
                                break
                        time.sleep(0.02)
                    self.assertIsNotNone(ready_doc)
                    assert ready_doc is not None
                    self.assertEqual(ready_doc["model"], "sensenova-decision-4b")
                    base_url = f"http://127.0.0.1:{ready_doc['port']}"

                    st_h, health_doc, _ = _http_json(base_url, "GET", "/health")
                    self.assertEqual(st_h, 200)
                    self.assertEqual(health_doc["cuda_graph"]["configured_mode"], "auto")
                    self.assertEqual(health_doc["cuda_graph"]["mode"], "auto")

                    st_m, models_doc, _ = _http_json(base_url, "GET", "/v1/models")
                    self.assertEqual(st_m, 200)
                    self.assertEqual(
                        [m["name"] for m in models_doc["models"]],
                        [
                            "sensenova-decision-4b",
                            "sensenova-decision-4b-raw",
                            "sensenova-decision-4b-decisive",
                        ],
                    )

                    payload = {
                        "state": "A B C",
                        "questions": {"q": {"type": "noul", "instructions": "A B?"}},
                    }
                    st_raw, raw_doc, raw_hdr = _http_json(
                        base_url,
                        "POST",
                        "/v1/decisions",
                        {**payload, "model": "sensenova-decision-4b"},
                    )
                    self.assertEqual(st_raw, 200)
                    self.assertEqual(raw_doc["model"], "sensenova-decision-4b")
                    self.assertEqual(raw_hdr["x-sensenova-profile"], "raw")

                    st_dec, dec_doc, dec_hdr = _http_json(
                        base_url,
                        "POST",
                        "/v1/decisions",
                        {**payload, "model": "sensenova-decision-4b-decisive"},
                    )
                    self.assertEqual(st_dec, 200)
                    self.assertEqual(dec_doc["model"], "sensenova-decision-4b-decisive")
                    self.assertEqual(dec_hdr["x-sensenova-profile"], "decisive")
                    self.assertEqual(
                        dec_doc["answers"]["q"]["raw_noul"],
                        raw_doc["answers"]["q"]["noul"],
                    )
                finally:
                    for srv in captured_servers:
                        srv.shutdown()
                    srv_thread.join(timeout=5.0)
                if main_exc:
                    raise main_exc[0]

    def test_real_processor_internal_errors_and_graph_unrecoverable_faults_over_http(self):
        from sensenova_decision import UnrecoverableDeviceError
        from sensenova_decision.fast_runtime import BucketedCUDAGraphRunner
        import sensenova_decision.fast_runtime.cuda_graph as cg_mod
        from sensenova_decision.inference import Predictor
        from sensenova_decision.model import DecisionModel
        from sensenova_decision.processing import DecisionProcessor

        class SimGraph:
            def __init__(self):
                self._fn = None

            def capture(self, fn):
                self._fn = fn
                fn()

            def replay(self):
                self._fn()

            def reset(self):
                self._fn = None

        proc, full_cfg = self._make_small_processor_and_config()
        encoder = DecisionProcessor(
            proc,
            full_cfg["backbone"],
            full_cfg["codes"],
            full_cfg["settings"],
            full_cfg["head"],
        )
        small_model = DecisionModel(full_cfg["backbone"], full_cfg["head"]).bfloat16().eval()

        def _build_real_cpu_predictor(*_a, **kw):
            pred = Predictor(
                small_model,
                encoder,
                profile=kw.get("profile", "raw"),
                fast_kernels=False,
                cuda_graph="off",
                configured_cuda_graph=kw.get("configured_cuda_graph"),
                defer_warmup=True,
                base_model=kw.get("base_model", "SenseNova-Decision"),
                enable_profile_routes=kw.get("enable_profile_routes", False),
                allow_request_profile=kw.get("allow_request_profile", False),
                calibrator=kw.get("calibrator"),
            )
            runner = BucketedCUDAGraphRunner(
                small_model.model,
                mode="lazy",
                buckets=(256, 512),
                allow_cpu_simulation=True,
                graph_factory=SimGraph,
                _owner_predictor=pred,
            )
            pred.graph_runner = runner
            small_model._graph_runner = runner
            return pred

        valid_req = {
            "state": "A B C",
            "questions": {"q": {"type": "noul", "instructions": "A B?"}},
        }

        with (
            patch(
                "sensenova_decision.fast_runtime.executor.resolve_target_device",
                side_effect=lambda _v: SimpleNamespace(type="cpu", index=None),
            ),
            patch("sensenova_decision.load_model", side_effect=_build_real_cpu_predictor),
        ):
            args = server_mod.parse_args(["--safetensors", "/tmp/fake.safetensors", "--device", "cpu", "--port", "0"])
            worker = server_mod.SafetensorsWorker(args)
            worker.warmup()

            class QuietHandler(server_mod.Handler):
                def log_message(self, *_args):
                    pass

            server = server_mod.DecisionHTTPServer(("127.0.0.1", 0), QuietHandler)
            server.slots = threading.BoundedSemaphore(args.max_inflight)
            server.worker = worker
            server.limit = worker.limit
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base_url = f"http://127.0.0.1:{server.server_port}"
            try:
                for tok_exc, marker in (
                    (TypeError("tokenizer backend mismatch [internal_marker_01]"), "internal_marker_01"),
                    (ValueError("model=/tmp/fixture/tokenizer.json"), "/tmp/fixture"),
                ):
                    with patch.object(encoder, "_ids", side_effect=tok_exc):
                        st_tok, doc_tok, hdr_tok = _http_json(base_url, "POST", "/v1/decisions", valid_req)
                    self.assertEqual(st_tok, 500)
                    self.assertEqual(doc_tok["detail"], "Internal server error")
                    self.assertIn("request_id", doc_tok)
                    self.assertEqual(hdr_tok.get("x-sensenova-request-id"), doc_tok["request_id"])
                    self.assertNotIn(marker, str(doc_tok))
                    st_h, _, _ = _http_json(base_url, "GET", "/health")
                    self.assertEqual(st_h, 200)

                st_bad, _, _ = _http_json(
                    base_url,
                    "POST",
                    "/v1/decisions",
                    {"state": "A", "questions": {"q": {"type": "unsupported_type"}}},
                )
                self.assertEqual(st_bad, 400)

                orig_ctx = encoder.max_ctx
                encoder.max_ctx = 4
                try:
                    st_cap, _, _ = _http_json(
                        base_url,
                        "POST",
                        "/v1/decisions",
                        {
                            "state": "A B C D E F",
                            "images": [],
                            "questions": {"q": {"type": "noul", "instructions": "A B?"}},
                        },
                    )
                    self.assertEqual(st_cap, 422)
                finally:
                    encoder.max_ctx = orig_ctx
            finally:
                server.shutdown()
                server.server_close()
                worker.close()
                t.join(timeout=5.0)

        for site in ("slot_init", "prepare_embeds", "slot_prepare", "slot_replay"):
            with self.subTest(graph_site=site):
                with (
                    patch(
                        "sensenova_decision.fast_runtime.executor.resolve_target_device",
                        side_effect=lambda _v: SimpleNamespace(type="cpu", index=None),
                    ),
                    patch("sensenova_decision.load_model", side_effect=_build_real_cpu_predictor),
                ):
                    args = server_mod.parse_args(
                        ["--safetensors", "/tmp/fake.safetensors", "--device", "cpu", "--port", "0"]
                    )
                    worker = server_mod.SafetensorsWorker(args)
                    worker.warmup()
                    runner = worker.model.graph_runner

                    class QuietGraphHandler(server_mod.Handler):
                        def log_message(self, *_args):
                            pass

                    server = server_mod.DecisionHTTPServer(("127.0.0.1", 0), QuietGraphHandler)
                    server.slots = threading.BoundedSemaphore(args.max_inflight)
                    server.worker = worker
                    server.limit = worker.limit
                    t = threading.Thread(target=server.serve_forever, daemon=True)
                    t.start()
                    base_url = f"http://127.0.0.1:{server.server_port}"
                    try:
                        fatal = UnrecoverableDeviceError("CUDA error: device-side assert triggered")
                        if site == "slot_init":
                            runner.reset()
                            ctx = patch.object(cg_mod, "_GraphBucketSlot", side_effect=fatal)
                        elif site == "prepare_embeds":
                            ctx = patch.object(runner, "_prepare_embeds_and_pos", side_effect=fatal)
                        elif site == "slot_prepare":
                            ctx = patch.object(runner._slots[256], "prepare", side_effect=fatal)
                        else:
                            ctx = patch.object(runner._slots[256], "replay", side_effect=fatal)

                        with ctx:
                            st_first, doc_first, hdr_first = _http_json(
                                base_url, "POST", "/v1/decisions", valid_req
                            )
                        self.assertEqual(st_first, 500)
                        self.assertEqual(doc_first["detail"], "Internal server error")
                        self.assertIn("request_id", doc_first)
                        self.assertEqual(hdr_first.get("x-sensenova-request-id"), doc_first["request_id"])

                        st_h503, doc_h503, _ = _http_json(base_url, "GET", "/health")
                        self.assertEqual(st_h503, 503)
                        self.assertEqual(doc_h503["status"], "unavailable")
                        self.assertEqual(doc_h503["reason"], "unrecoverable_device_error")

                        for ep in ("/v1/decisions", "/v1/systemone", "/v1/decide"):
                            ep_req = (
                                {"state": "A", "question": "A?", "options": ["A", "B"]}
                                if ep == "/v1/decide"
                                else valid_req
                            )
                            st_next, _, _ = _http_json(base_url, "POST", ep, ep_req)
                            self.assertEqual(st_next, 503)
                    finally:
                        server.shutdown()
                        server.server_close()
                        worker.close()
                        t.join(timeout=5.0)

    def test_malformed_client_media_and_question_fields_return_400_over_real_handler(self):
        from PIL import Image
        from sensenova_decision.inference import Predictor
        from sensenova_decision.model import DecisionModel
        from sensenova_decision.processing import DecisionProcessor

        proc, full_cfg = self._make_small_processor_and_config()
        encoder = DecisionProcessor(
            proc,
            full_cfg["backbone"],
            full_cfg["codes"],
            full_cfg["settings"],
            full_cfg["head"],
        )
        small_model = DecisionModel(full_cfg["backbone"], full_cfg["head"]).bfloat16()

        with io.BytesIO() as img_buf:
            Image.new("RGB", (32, 32), color=(180, 40, 40)).save(img_buf, format="PNG")
            one_img = "data:image/png;base64," + base64.b64encode(img_buf.getvalue()).decode("ascii")

        def _build_predictor(*_a, **kw):
            return Predictor(
                small_model,
                encoder,
                profile=kw.get("profile", "raw"),
                fast_kernels=False,
                cuda_graph="off",
                configured_cuda_graph=kw.get("configured_cuda_graph"),
                defer_warmup=True,
                base_model=kw.get("base_model", "SenseNova-Decision"),
                enable_profile_routes=kw.get("enable_profile_routes", False),
                allow_request_profile=kw.get("allow_request_profile", False),
                calibrator=kw.get("calibrator"),
            )

        with (
            patch(
                "sensenova_decision.fast_runtime.executor.resolve_target_device",
                side_effect=lambda _v: SimpleNamespace(type="cpu", index=None),
            ),
            patch("sensenova_decision.load_model", side_effect=_build_predictor),
        ):
            args = server_mod.parse_args(
                ["--safetensors", "/tmp/fake.safetensors", "--device", "cpu", "--port", "0"]
            )
            worker = server_mod.SafetensorsWorker(args)
            worker.warmup()

            class QuietClientValidationHandler(server_mod.Handler):
                def log_message(self, *_args):
                    pass

            server = server_mod.DecisionHTTPServer(("127.0.0.1", 0), QuietClientValidationHandler)
            server.slots = threading.BoundedSemaphore(args.max_inflight)
            server.worker = worker
            server.limit = worker.limit
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base_url = f"http://127.0.0.1:{server.server_port}"
            try:
                def assert_bad_400(payload):
                    st, doc, hdrs = _http_json(base_url, "POST", "/v1/decisions", payload)
                    self.assertEqual(st, 400, f"Expected 400 for {payload!r}, got {st}: {doc}")
                    self.assertNotIn("x-sensenova-profile", hdrs)
                    self.assertNotIn("x-sensenova-request-id", hdrs)
                    self.assertNotIn("request_id", doc)

                def assert_good_200(payload):
                    st, doc, hdrs = _http_json(base_url, "POST", "/v1/decisions", payload)
                    self.assertEqual(st, 200, f"Expected 200 for {payload!r}, got {st}: {doc}")
                    self.assertEqual(hdrs.get("x-sensenova-profile"), "raw")
                    return doc

                corrupt_video_req = {
                    "state": "q",
                    "videos": ["data:video/mp4;base64,YWJj"],
                    "questions": {"q": {"type": "temporal_grounding", "instructions": "find"}},
                }
                if importlib.util.find_spec("av") is not None:
                    assert_bad_400(corrupt_video_req)
                    assert_good_200({"state": "A B", "questions": {"q": {"type": "noul", "instructions": "A?"}}})

                class SimFFmpegError(Exception):
                    pass

                class SimInvalidDataError(SimFFmpegError, ValueError):
                    pass

                sim_pyav19 = SimpleNamespace(
                    error=SimpleNamespace(FFmpegError=SimFFmpegError),
                    time_base=1000000,
                    open=lambda *_a, **_kw: (_ for _ in ()).throw(
                        SimInvalidDataError("Invalid data found when processing input")
                    ),
                )
                with patch.dict(sys.modules, {"av": sim_pyav19}):
                    assert_bad_400(corrupt_video_req)
                assert_good_200({"state": "A B", "questions": {"q": {"type": "noul", "instructions": "A?"}}})

                for tag in ("<image:2>", "<video:2>"):
                    assert_bad_400({"state": f"check {tag}", "images": [], "questions": {"q": {"type": "noul"}}})
                    assert_bad_400(
                        {
                            "state": "A",
                            "images": [],
                            "questions": {"q": {"type": "noul", "instructions": f"compare {tag}"}},
                        }
                    )
                    assert_bad_400(
                        {
                            "state": "A",
                            "images": [],
                            "questions": {
                                "q": {"type": "noul", "criteria": {"true": f"see {tag}", "false": "B"}}
                            },
                        }
                    )
                    assert_bad_400({"state": "A", "images": [], "options": [f"pick {tag}", "B"]})
                    assert_bad_400(
                        {
                            "state": "A",
                            "images": [],
                            "questions": [{"type": "choice", "options": [f"pick {tag}", "B"]}],
                        }
                    )

                assert_good_200(
                    {
                        "state": "A <image:1>",
                        "images": [one_img],
                        "questions": {
                            "q": {
                                "type": "choice",
                                "instructions": "A <image:1>",
                                "criteria": {"a": "A <image:1>", "b": "B"},
                            }
                        },
                    }
                )
                assert_good_200({"state": "A", "images": [one_img], "options": ["A <image:1>", "B"]})

                for tag in ("<image:2>", "<video:2>"):
                    assert_bad_400({"state": f"A {tag}", "images": [one_img], "questions": {"q": {"type": "noul"}}})
                    assert_bad_400(
                        {
                            "state": "A",
                            "images": [one_img],
                            "questions": {"q": {"type": "noul", "instructions": f"A {tag}"}},
                        }
                    )
                    assert_bad_400(
                        {
                            "state": "A",
                            "images": [one_img],
                            "questions": {"q": {"type": "noul", "criteria": {"true": f"A {tag}", "false": "B"}}},
                        }
                    )
                    assert_bad_400({"state": "A", "images": [one_img], "options": [f"A {tag}", "B"]})

                for bad_payload in (
                    {"state": "A", "images": [], "questions": {"q": {"type": ["noul"]}}},
                    {"state": "A", "images": [one_img], "questions": {"q": {"type": ["noul"]}}},
                    {"state": "A", "images": [], "questions": {"q": {"type": 123}}},
                    {"state": "A", "images": [], "questions": {"q": {"type": None}}},
                    {"state": "A", "questions": {"q": {"type": ["noul"]}}},
                    {"state": "A", "questions": {"q": {"type": 123}}},
                    {"state": "A", "questions": {"q": {"type": None}}},
                    {"state": "A", "images": [], "questions": {"q": {"type": "noul", "instructions": 123}}},
                    {"state": "A", "questions": {"q": {"type": "noul", "instructions": 123}}},
                    {"state": "A", "images": [], "questions": {"q": {"type": "noul", "criteria": 123}}},
                    {"state": "A", "questions": {"q": {"type": "noul", "criteria": 123}}},
                    {"state": "A", "images": [], "questions": {"q": {"type": "choice", "criteria": "abc"}}},
                    {"state": "A", "images": [], "questions": {"q": {"type": "choice", "criteria": {"a": 123, "b": "B"}}}},
                    {"state": "A", "images": [], "questions": {"q": {"type": "score", "criteria": 123}}},
                    {"state": "A", "images": [], "questions": {"q": {"type": "score", "criteria": [123, "B"]}}},
                    {"state": "A", "options": "abc"},
                    {"state": "A", "options": [123, 456]},
                    {"state": "A", "question": ["A"], "options": ["A", "B"]},
                    {"state": "A", "images": "x", "questions": {"q": {"type": "noul"}}},
                    {"state": "A", "videos": 123, "questions": {"q": {"type": "noul"}}},
                    {"state": 123, "images": [], "questions": {"q": {"type": "noul"}}},
                    {"state": None, "images": [], "questions": {"q": {"type": "noul"}}},
                ):
                    assert_bad_400(bad_payload)

                assert_good_200(
                    {
                        "state": "A <image:1>",
                        "images": [one_img],
                        "questions": {"q": {"type": "noul", "instructions": "A <image:1>"}},
                    }
                )
                st_health, doc_health, _ = _http_json(base_url, "GET", "/health")
                self.assertEqual(st_health, 200)
                self.assertEqual(doc_health["status"], "ok")
            finally:
                server.shutdown()
                server.server_close()
                worker.close()
                t.join(timeout=5.0)


if __name__ == "__main__":
    unittest.main()
