"""Check the API contract with the standard library, without weights or a GPU."""
import base64
import gzip
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import serve_sensenova_decision as api
from sensenova_decision.structured import normalize_request

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = json.loads((ROOT / "request.json").read_text(encoding="utf-8"))


class Inputs(unittest.TestCase):
    def test_fixed_model_name(self):
        self.assertEqual(api.parse_args([]).model_name, "SenseNova-Decision")
        self.assertEqual(api.openapi()["info"]["title"], api.MODEL)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            api.parse_args(["--model-name", "custom"])

    def test_api_help_does_not_require_weights(self):
        launcher = ["cmd.exe", "/d", "/c", "run.cmd"] if os.name == "nt" else ["./run.sh"]
        proc = subprocess.run(launcher + ["--api", "--help"], cwd=ROOT, stdout=subprocess.PIPE, check=True)
        self.assertIn(b"--port", proc.stdout)

    def test_native_examples(self):
        for name in ("request.json", "examples/text.json", "examples/image.json", "examples/video.json"):
            original = json.loads((ROOT / name).read_text(encoding="utf-8"))
            request, shorthand, box_ids = api.normalize(original, {})
            self.assertEqual(request["questions"], original["questions"])
            self.assertFalse(shorthand or box_ids)
            if "videos" in request:
                self.assertTrue(request["videos"][0]["data"].startswith("data:video/mp4;base64,"))

    def test_multi_image_request(self):
        images = [f"data:image/png;base64,{base64.b64encode(bytes([i])).decode()}" for i in range(9)]
        request, _, _ = api.normalize(dict(EXAMPLE, images=images), {})
        self.assertEqual(request["images"], images)
        for name in ("DecisionRequest", "ChoiceRequest"):
            fields = api.openapi()["components"]["schemas"][name]["properties"]
            self.assertNotIn("maxItems", fields["images"])
            self.assertEqual(fields["videos"]["maxItems"], 1)
        with self.assertRaises(api.RequestError):
            api.normalize(dict(EXAMPLE, videos=["a", "b"]), {})

    def test_expanded_image_bytes_share_the_request_budget(self):
        payload = dict(EXAMPLE, images=[{"part": "photo"}] * 6)
        parts = {"photo": b"ab"}
        result, _, _ = api.normalize(payload, parts, limit=12)
        self.assertEqual(len(result["images"]), 6)
        with self.assertRaises(api.RequestError) as caught:
            api.normalize(payload, parts, limit=11)
        self.assertEqual(caught.exception.status, 413)

    def test_aliases_and_shorthand(self):
        payload = {"input": "text", "questions": [{"id": "check", "type": "predicate"},
                   {"name": "item", "type": "choice", "options": ["A", "B"]}]}
        request, _, _ = api.normalize(payload, {})
        self.assertEqual(request["state"], "text")
        self.assertEqual(request["questions"]["check"]["type"], "noul")
        self.assertEqual(request["questions"]["item"]["criteria"], {"0": "A", "1": "B"})
        request, shorthand, _ = api.normalize({"state": "text", "options": ["A", "B"]}, {})
        self.assertTrue(shorthand)
        self.assertEqual(request["questions"]["q0"]["criteria"], {"option_0": "A", "option_1": "B"})

    def test_score_levels_alias_only_applies_without_criteria(self):
        levels = [{"description": "Pending", "label": "low"}, {"label": "Confirmed"}, {}, "Done"]
        question = {"type": "score", "levels": levels}
        request, _, _ = api.normalize({"questions": [question]}, {})
        self.assertEqual(request["questions"]["q0"]["criteria"], ["Pending", "Confirmed", "2", "Done"])
        for criteria in (["Pending", {"status": "Confirmed"}], [], None):
            with self.subTest(criteria=criteria):
                request, _, _ = api.normalize({"questions": [dict(question, criteria=criteria)]}, {})
                self.assertEqual(request["questions"]["q0"]["criteria"], criteria)

    def test_asset_order_and_box(self):
        payload = {"state": "<asset:b> followed by <asset:a>", "assets": {
            "a": {"type": "image", "part": "one"}, "b": {"type": "image", "data_base64": "Yg=="}},
            "questions": {"q": {"type": "box", "instructions": "Locate an object"}}}
        request, _, box_ids = api.normalize(payload, {"one": b"a"})
        self.assertEqual(request["state"], "<image> followed by <image>")
        self.assertEqual([base64.b64decode(v.split(",")[1]) for v in request["images"]], [b"b", b"a"])
        self.assertEqual(request["questions"]["q"]["type"], "bbox")
        self.assertEqual(box_ids, {"q"})

    def test_box_format_follows_question_id(self):
        for assets in (False, True):
            for kinds in (("bbox", "box"), ("box", "bbox"), ("bbox",), ("box",)):
                with self.subTest(assets=assets, kinds=kinds):
                    questions = {"target" + str(i): {"type": kind, "instructions": "Locate a parcel"}
                                 for i, kind in enumerate(kinds)}
                    payload = {"questions": questions, "state": "Inspect the image."}
                    if assets:
                        payload["assets"] = {"a": {"type": "image", "part": "file"}}
                    else:
                        payload["images"] = ["data:image/png;base64,YQ=="]
                    request, shorthand, box_ids = api.normalize(payload, {"file": b"a"})
                    coords = {"x1": 0.1, "y1": 0.2, "x2": 0.6, "y2": 0.7}
                    answers = {}
                    for key in reversed(questions):
                        self.assertEqual(request["questions"][key]["type"], "bbox")
                        answers[key] = {"type": "bbox", "coordinate_format": "normalized_xyxy",
                                        "bbox": coords, "confidence": 0.8}
                    result = api.format_result({"answers": answers}, "test", 0, shorthand, box_ids, False)
                    for key, question in questions.items():
                        answer = result["answers"][key]
                        self.assertEqual(answer["confidence"], 0.8)
                        if question["type"] == "box" or (assets and kinds == ("bbox",)):
                            self.assertEqual(answer["type"], "box")
                            self.assertEqual(answer["box"], dict(left=0.1, top=0.2, right=0.6, bottom=0.7))
                            self.assertNotIn("bbox", answer)
                            self.assertNotIn("coordinate_format", answer)
                        else:
                            self.assertEqual(answer["type"], "bbox")
                            self.assertEqual(answer["bbox"], coords)
                            self.assertEqual(answer["coordinate_format"], "normalized_xyxy")
                            self.assertNotIn("box", answer)

    def test_named_array_questions_preserve_box_format(self):
        payload = {"questions": [{"name": "native", "type": "bbox"}, {"id": "edges", "type": "box"}]}
        request, _, box_ids = api.normalize(payload, {})
        self.assertEqual(set(request["questions"]), {"native", "edges"})
        self.assertEqual(box_ids, {"edges"})

    def test_media_root_changes_the_base_for_relative_paths(self):
        root = ROOT / "examples/assets"

        def video(path, directory=None):
            request, _, _ = api.normalize(dict(EXAMPLE, videos=[{"path": path}]), {}, media_root=directory)
            return request["videos"][0]["data"]

        self.assertEqual(video("examples/assets/conveyor.mp4"), video("conveyor.mp4", root))
        with self.assertRaises(ValueError):
            video("examples/assets/conveyor.mp4", root)
        with self.assertRaises(ValueError):
            video("conveyor.mp4")

    def test_reject_remote_and_unapproved_files(self):
        for path in ("https://example.invalid/photo.png", str(ROOT / "README.md"), "../test.png"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                api.normalize(dict(EXAMPLE, images=[path]), {})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            file = root / "photo.png"
            file.write_bytes(b"image")
            request, _, _ = api.normalize(dict(EXAMPLE, images=["photo.png"]), {}, media_root=root)
            self.assertEqual(request["images"], ["data:image/png;base64,aW1hZ2U="])
            if os.name != "nt":
                (root / "link.png").symlink_to(ROOT / "examples/assets/parcels.jpg")
                with self.assertRaises(ValueError):
                    api.normalize(dict(EXAMPLE, images=["link.png"]), {}, media_root=root)


class HTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class QuietHandler(api.Handler):
            def log_message(self, *args):
                pass

        cls.server = api.ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.server.worker = Mock()
        cls.server.worker.available.return_value = True
        cls.server.worker.predict.return_value = {"answers": {}}
        cls.server.slots = threading.BoundedSemaphore(1)
        cls.server.limit = 1024
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def send(self, path, status, body=None, encoding="identity", headers=None):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        try:
            conn.request("GET" if body is None else "POST", path, body,
                         {"Content-Type": "application/json", "Content-Encoding": encoding, **(headers or {})})
            response = conn.getresponse()
            self.assertEqual(response.status, status)
            return json.load(response)
        finally:
            conn.close()

    def multipart(self, payload, files, status, request_first=True):
        fields = [("request", "application/json", json.dumps(payload).encode()), *files]
        if not request_first:
            fields.reverse()
        body = b"".join(
            (f'--test-boundary\r\nContent-Disposition: form-data; name="{name}"\r\n'
             f'Content-Type: {mime}\r\n\r\n').encode() + data + b"\r\n"
            for name, mime, data in fields
        ) + b"--test-boundary--\r\n"
        return self.send("/v1/decisions", status, body, headers={
            "Content-Type": "multipart/form-data; boundary=test-boundary",
            "SenseNova-Danger-Zone-Images": "true",
        })

    def test_structured_images_require_opt_in_for_assets_or_box(self):
        text = EXAMPLE
        asset = {"photo": {"format": "png", "data_base64": "YQ=="}}
        with patch.object(self.server.worker, "predict", return_value={"answers": {}}) as predict:
            for payload in (dict(text, state="photo", assets=asset),
                            dict(text, questions={"target": {"type": "box"}})):
                for headers in ({}, {api.IMAGE_HEADER: "false"},
                                {api.IMAGE_HEADER: "false", "TypeSafe-Danger-Zone-Images": "true"},
                                {api.IMAGE_HEADER: "true", "TypeSafe-Danger-Zone-Images": "false"}):
                    result = self.send("/v1/systemone", 400, json.dumps(payload), headers=headers)
                    self.assertIn("SenseNova-Danger-Zone-Images", result["detail"])
            predict.assert_not_called()
            self.send("/v1/systemone", 200, gzip.compress(json.dumps(text).encode()), "x-gzip")
            predict.assert_called_once_with(text, {}, legacy=False)

    def test_fixed_model_in_structured_and_native_http_requests(self):
        worker = api.Backend(api.parse_args([]))
        worker.infer = Mock(side_effect=lambda request: {
            "model": api.MODEL, "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}})
        with patch.object(self.server, "worker", worker):
            self.assertEqual(self.send("/v1/models", 200), {"models": [{"name": api.MODEL}]})
            for payload in (EXAMPLE, dict(EXAMPLE, images=["data:image/png;base64,YQ=="])):
                with self.subTest(payload=payload):
                    implicit = self.send("/v1/systemone", 200, json.dumps(payload))
                    explicit = self.send("/v1/systemone", 200, json.dumps(dict(payload, model=api.MODEL)))
                    self.assertEqual(implicit["model"], api.MODEL)
                    self.assertEqual(explicit["model"], api.MODEL)
                    self.assertEqual("wall_ms" in explicit, "images" in payload)
                    if "images" not in payload:
                        self.assertEqual(implicit, explicit)
                    for invalid in ("custom", "sensenova-decision", "", None, 1):
                        self.send("/v1/systemone", 400, json.dumps(dict(payload, model=invalid)))
            self.assertEqual(worker.infer.call_count, 4)

    def test_structured_multipart_resolves_bytes_before_inference(self):
        worker = api.Backend(api.parse_args([]))
        expected = {"model": "SenseNova-Decision", "usage": {"input_tokens": 125, "output_tokens": 0},
                    "answers": {"target": {"type": "box", "confidence": None,
                                           "box": {"left": 0.1, "top": 0.2, "right": 0.7, "bottom": 0.8}}}}
        worker.infer = Mock(return_value=expected)
        payload = {"model": "SenseNova-Decision", "state": {"camera": "photo"},
                   "assets": {"photo": {"part": "file", "data_base64": "ignored"}},
                   "questions": {"target": {"type": "box", "instructions": ["Find the red parcel"]}}}
        jpeg = (ROOT / "examples/assets/parcels.jpg").read_bytes()
        inline = dict(payload, assets={"photo": {"format": "jpeg",
                                                "data_base64": base64.b64encode(jpeg).decode()}})
        with patch.object(self.server, "worker", worker), patch.object(self.server, "limit", 1 << 20):
            result = self.multipart(payload, [("file", "image/jpeg", jpeg)], 200)
            self.assertEqual(result, expected)
            self.assertEqual(set(result), {"model", "usage", "answers"})
            self.assertEqual(result["model"], "SenseNova-Decision")
            worker.infer.assert_called_once_with(inline)
            worker.infer.reset_mock()
            for path in ("/v1/decisions", "/v1/systemone"):
                for name in ("sensenova-danger-zone-images", "typesafe-danger-zone-images"):
                    with self.subTest(path=path, header=name):
                        worker.infer.reset_mock()
                        result = self.send(path, 200, json.dumps(inline), headers={name: "true"})
                        self.assertEqual(result, expected)
                        worker.infer.assert_called_once_with(inline)

    def test_structured_multipart_rejects_mismatched_files_before_inference(self):
        worker = api.Backend(api.parse_args([]))
        worker.infer = Mock()
        payload = dict(EXAMPLE, model="SenseNova-Decision", state="photo")
        part = ("file", "image/png", b"\x89PNG")
        with patch.object(self.server, "worker", worker):
            self.multipart(dict(payload, assets={"photo": {"part": "file"}}), [part], 400,
                           request_first=False)
            for names, files in [
                (["file"], []), (["file"], [part, part]), (["file", "file"], [part]),
                (["file"], [part, ("unused", "image/png", b"extra")]), ([], [part]),
            ]:
                with self.subTest(names=names, files=len(files)):
                    request = dict(payload)
                    if names:
                        request["assets"] = {str(i): {"part": name} for i, name in enumerate(names)}
                    self.multipart(request, files, 400)
            worker.infer.assert_not_called()

    def test_native_score_preserves_criteria_and_media_fields(self):
        worker = api.Backend(api.parse_args([]))
        criteria = ["Pending", {"status": "Confirmed"}, {"label": "OK", "description": ["Done"]}, ["A", "B"]]
        question = {"type": "score", "criteria": criteria}
        with patch.object(self.server, "worker", worker):
            for media in ({"images": ["data:image/png;base64,YQ=="]}, {"images": []}, {"videos": []}):
                with self.subTest(media=media):
                    worker.infer = Mock(return_value={"answers": {}})
                    payload = {"state": "Review", "questions": {"review": question}, **media}
                    self.send("/v1/decisions", 200, json.dumps(payload))
                    worker.infer.assert_called_once_with(payload)

    def test_native_box_without_structured_header_keeps_service_metadata(self):
        worker = api.Backend(api.parse_args([]))
        worker.infer = Mock(return_value={
            "answers": {"target": {"type": "bbox", "bbox": {"x1": 0.1, "y1": 0.2, "x2": 0.6, "y2": 0.7},
                                   "confidence": 0.9}}})
        payload = {"state": "<image>", "images": ["data:image/png;base64,YQ=="],
                   "questions": {"target": {"type": "box", "instructions": "Red parcel"}}}
        with patch.object(self.server, "worker", worker):
            result = self.send("/v1/systemone", 200, json.dumps(payload))
        request = worker.infer.call_args.args[0]
        self.assertEqual(request["state"], "<image>")
        self.assertEqual(request["questions"]["target"]["type"], "bbox")
        self.assertEqual(request["images"], ["data:image/png;base64,YQ=="])
        self.assertEqual(result["model"], api.MODEL)
        self.assertGreaterEqual(result["wall_ms"], 0)
        self.assertEqual(result["answers"]["target"]["box"], dict(left=0.1, top=0.2, right=0.6, bottom=0.7))

    def test_structured_and_native_worker_limit_errors(self):
        with patch.object(api.subprocess, "Popen"):
            worker = api.Worker(api.parse_args([]))
        worker.process.poll.return_value = None
        worker.process.stdout.readline.return_value = json.dumps({"status": 400, "error": "too many images"})
        with patch.object(self.server, "worker", worker):
            structured = self.send("/v1/systemone", 400, json.dumps(dict(EXAMPLE, model="SenseNova-Decision")))
            native = self.send("/v1/systemone", 422, json.dumps(dict(EXAMPLE, images=["data:image/png;base64,YQ=="])))
        self.assertEqual(structured["detail"], "too many images")
        self.assertEqual(native["detail"][0]["msg"], structured["detail"])

    def test_structured_invalid_json_numbers_and_nesting(self):
        with patch.object(self.server.worker, "predict") as predict:
            for value in ("NaN", "1e999", "[" * 64 + "0" + "]" * 64):
                body = '{"model":"SenseNova-Decision","state":' + value + ',"questions":{"q":{"type":"noul"}}}'
                self.send("/v1/systemone", 400, body)
            predict.assert_not_called()

    def example(self, name, *args, error=None):
        url = "http://%s:%s/" % self.server.server_address
        script = ROOT / "examples" / f"api_{name}.py"
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run([sys.executable, str(script), *args, "--api", url],
                                  cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
        if error:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(error, proc.stderr)
            self.assertNotIn(b"Traceback", proc.stderr)
        else:
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout), self.server.worker.predict.return_value)
            payload, parts = self.server.worker.predict.call_args.args
            self.assertEqual(parts, {})
            return payload

    def test_text_clients(self):
        for case in ("email", "support", "tool_review", "text", "route", "matched"):
            with self.subTest(case=case):
                expected = EXAMPLE if case == "route" else json.loads(
                    (ROOT / "examples" / f"{case}.json").read_text(encoding="utf-8"))
                self.assertEqual(self.example("text", case), expected)
        message = "我想分六期还款。"
        request = self.example("text", "support", "--state", message)
        self.assertEqual(request["state"], message)
        self.assertIn("installments", request["questions"]["intent"]["criteria"])

    def test_english_clients(self):
        with patch.object(self.server, "limit", 1024 * 1024):
            for case in ("text", "route", "matched", "email", "support", "tool_review", "image", "video"):
                with self.subTest(case=case):
                    args = [case] if case in ("text", "image", "video") else ["text", case]
                    request = self.example(*args, "--lang", "en")
                    name = "request" if case == "route" else case
                    expected = json.loads((ROOT / "examples/en" / f"{name}.json").read_text(encoding="utf-8"))
                    for key in ("state", "questions"):
                        self.assertEqual(request[key], expected[key])

    def test_media_clients_upload_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(self.server, "limit", 1024 * 1024):
            empty = Path(tmp) / "server"
            empty.mkdir()
            for kind, filename, ids, custom_id in [
                ("image", "parcels.jpg", {"position", "parcel"}, "object"),
                ("video", "conveyor.mp4", {"sequence", "red_parcel"}, "event"),
            ]:
                bundled = ROOT / "examples/assets" / filename
                custom = Path(tmp) / ("自定义 " + filename)
                # Distinct bytes catch a client that always uploads the bundled file.
                custom.write_bytes(bundled.read_bytes() + b"custom")
                for args in ([], ["--" + kind, str(custom), "--target", "红色包裹"]):
                    with self.subTest(kind=kind, args=args):
                        payload = self.example(kind, *args)
                        request, _, _ = api.normalize(payload, {}, media_root=empty)
                        self.assertEqual(set(request["questions"]), {custom_id} if args else ids)
                        data = request["images"][0] if kind == "image" else request["videos"][0]["data"]
                        expected = custom if args else bundled
                        self.assertEqual(base64.b64decode(data.split(",")[1]), expected.read_bytes())
                        if args:
                            self.assertEqual(request["questions"][custom_id]["instructions"], "红色包裹")

    def test_example_errors(self):
        self.example("video", "--video", "movie.mp4", error=b"--target")
        self.example("text", "email", "--state", " ", error=b"--state")
        self.example("text", "support", "--state", "x" * 2048, error=b"HTTP 413: Request too large")

    def test_health_and_discovery(self):
        self.assertEqual(self.send("/health", 200), {"status": "ok"})
        paths = self.send("/docs", 200)["paths"]
        for path in api.ENDPOINTS:
            media = paths[path]["post"]["requestBody"]["content"]["application/json"]
            if path == "/v1/decide":
                example = media["example"]
                route = EXAMPLE["questions"]["route"]
                self.assertEqual(example["options"], list(route["criteria"].values()))
                self.assertEqual(example["question"], route["instructions"])
                self.assertEqual(example["state"], EXAMPLE["state"])
            else:
                self.assertEqual(media["examples"]["routing"]["value"], EXAMPLE)
        self.send("/v1/systemone", 405)
        self.send("/debug", 404)

    def test_openapi_documents_task_results_and_errors(self):
        spec = self.send("/docs", 200)
        schemas = spec["components"]["schemas"]
        self.assertEqual(spec["info"]["title"], api.MODEL)
        for name in ("StructuredRequest", "DecisionRequest", "ChoiceRequest", "DecisionResult", "ChoiceResult"):
            self.assertEqual(schemas[name]["properties"]["model"]["const"], api.MODEL)
        self.assertNotIn("model", schemas["StructuredRequest"]["required"])
        self.assertNotIn("wall_ms", schemas["DecisionResult"]["required"])
        for path in ("/v1/decisions", "/v1/systemone"):
            header = spec["paths"][path]["post"]["parameters"][0]
            self.assertEqual(header["name"], "SenseNova-Danger-Zone-Images")
        examples = spec["paths"]["/v1/systemone"]["post"]["requestBody"]["content"]["application/json"]["examples"]
        for kind in ("choice", "noul", "score", "box"):
            payload = examples[kind]["value"]
            self.assertTrue(api.is_structured(payload))
            self.assertEqual([q["type"] for q in payload["questions"].values()], [kind])
            self.assertEqual(normalize_request(payload)["questions"].keys(), payload["questions"].keys())
        for name in ("Question", "Answer"):
            variants = schemas[name]["oneOf"]
            self.assertEqual({item["properties"]["type"]["const"] for item in variants},
                             {"choice", "score", "noul", "bbox", "box", "temporal_grounding"})
        for path in api.ENDPOINTS:
            post = spec["paths"][path]["post"]
            content = post["requestBody"]["content"]
            self.assertIn("request", content["multipart/form-data"]["schema"]["required"])
            responses = post["responses"]
            for code in ("200", "400", "408", "413", "415", "422", "500", "503"):
                ref = responses[code]["content"]["application/json"]["schema"]["$ref"]
                self.assertIn(ref.split("/")[-1], schemas)
            success = responses["200"]["content"]["application/json"]["schema"]["$ref"]
            expected = "ChoiceResult" if path == "/v1/decide" else "DecisionResult"
            self.assertEqual(success, "#/components/schemas/" + expected)

    def test_limits_and_recovery(self):
        path = "/v1/systemone"
        self.send(path, 400, b"{")
        self.send(path, 415, b"{}", "unknown")
        self.send(path, 413, b"x" * 2048)
        self.send(path, 413, gzip.compress(b"x" * 2048), "gzip")
        with self.server.slots:
            self.send(path, 503, b"{}")
        self.send(path, 200, gzip.compress(json.dumps(EXAMPLE).encode()), "gzip")
        self.server.worker.predict.assert_called_with(EXAMPLE, {}, legacy=False)
        self.send("/v1/decide", 200, iter([b"{", b"}"]))
        self.server.worker.predict.assert_called_with({}, {}, legacy=True)
