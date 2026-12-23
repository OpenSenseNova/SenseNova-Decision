"""Check the Gradio adapter and launcher without installing UI packages or weights."""
import base64
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import gradio_app as ui
from examples.api_client import load_example


class Demo(unittest.TestCase):
    def test_standalone_snapshot_selects_safetensors(self):
        with tempfile.TemporaryDirectory() as folder, patch("serve_sensenova_decision.ROOT", Path(folder)):
            (Path(folder) / "model.safetensors").touch()
            with patch("serve_sensenova_decision.SafetensorsWorker") as worker:
                args = ui.service_args([])
                self.assertEqual(args.safetensors, Path(folder))
                ui.create_worker(args)
                worker.assert_called_once_with(args)
            self.assertIsNone(ui.service_args(["--model-dir", folder]).safetensors)

    @unittest.skipIf(os.name == "nt", "The demo launcher targets macOS and Linux.")
    def test_launcher_help(self):
        with tempfile.TemporaryDirectory() as cwd:
            cmd = [str(ui.HERE.parent / "run.sh"), "--gradio", "--help"]
            result = subprocess.run(cmd, cwd=cwd, check=True, stdout=subprocess.PIPE)
            for flag in (b"--api", b"--safetensors", b"--port", b"--lang", b"--open"):
                self.assertIn(flag, result.stdout)

    @unittest.skipIf(os.name == "nt", "The demo launcher targets macOS and Linux.")
    def test_busy_port_before_model_load(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = str(listener.getsockname()[1])
            cmd = [str(ui.HERE.parent / "run.sh"), "--gradio", "--port", port]
            result = subprocess.run(cmd, stderr=subprocess.PIPE, text=True, timeout=10)
        self.assertEqual(result.returncode, 2)
        self.assertIn(f"Cannot listen on 127.0.0.1:{port}", result.stderr)

    def test_text_examples(self):
        for case in ui.TEXT_CASES:
            with self.subTest(case=case):
                path = "../request.json" if case == "route" else case + ".json"
                self.assertEqual(ui.text_request(*ui.text_example(case)), load_example(path))
        _, questions = ui.text_example("support")
        self.assertEqual(ui.text_request("分期还款", questions)["state"], "分期还款")
        with self.assertRaises(ValueError):
            ui.text_example("../request")

    def test_invalid_inputs(self):
        for questions in ("[", "{}", "[]", '{"id":null}', '{"id":{"type":"bbox"}}'):
            with self.subTest(questions=questions), self.assertRaises(ValueError):
                ui.text_request("state", questions)
        with self.assertRaises(ValueError):
            ui.text_request(" ", ui.text_example("text")[1])
        with self.assertRaises(ValueError):
            ui.media_request("image", None, "item")

    def test_shared_state_and_mixed_questions(self):
        rows = [
            {"id": "issue", "type": "choice", "instructions": "Which issue?",
             "criteria": [["ok", "All clear"], ["damaged", "Damage"]]},
            {"id": "done", "type": "noul", "instructions": "已装车。", "criteria": {"false": "", "true": ""}},
            {"id": "quality", "type": "score", "instructions": "Quality?", "criteria": ["Poor", "Good", "Great"]},
            {"id": "check", "type": "noul", "instructions": "已复核。", "criteria": {"false": "未复核", "true": "已复核"}},
        ]
        for kind, filename in (("text", None), ("image", "parcels.jpg"), ("video", "conveyor.mp4")):
            with self.subTest(kind=kind):
                media = ui.ASSETS / filename if filename else None
                request = ui.build_request(kind, "已复核，等待装车。", json.dumps(rows), media)
                self.assertEqual(request["state"], "已复核，等待装车。")
                questions = request["questions"]
                self.assertEqual(list(questions), ["issue", "done", "quality", "check"])
                self.assertEqual(questions["issue"]["criteria"], {"ok": "All clear", "damaged": "Damage"})
                self.assertNotIn("criteria", questions["done"])
                self.assertEqual(questions["quality"]["criteria"], ["Poor", "Good", "Great"])
                self.assertEqual(questions["check"]["criteria"], rows[-1]["criteria"])
                if media:
                    self.assertEqual(len(request[kind + "s"]), 1)

    def test_english_editor_examples(self):
        for case in (*ui.TEXT_CASES, "image", "video"):
            with self.subTest(case=case):
                kind = "text" if case in ui.TEXT_CASES else case
                state, raw = ui.editor_example(kind, case, "en")
                name = "request" if case == "route" else case
                expected = load_example(name + ".json", "en")
                self.assertEqual(state, expected["state"])
                self.assertEqual(ui.parse_questions(raw, kind, "en"), expected["questions"])
        for kind, color in (("image", "brown"), ("image", "blue"), ("video", "yellow"), ("video", "blue")):
            state, raw = ui.editor_example(kind, color, "en")
            self.assertIn(color + " parcel", raw)
            self.assertNotRegex(state + raw, r"[\u4e00-\u9fff]")

    def test_single_inference_for_all_questions(self):
        response = {"usage": {"input_tokens": 200}, "wall_ms": 100, "answers": {
            "verification": {"type": "score", "legend": ["a", "b", "c"], "score": 1.8},
            "loaded": {"type": "noul", "noul": .01},
            "issue": {"type": "choice", "choice": "address", "probabilities": {"address": 1.}},
        }}
        infer = Mock(return_value=response)
        state, raw = ui.editor_example("text", "text")
        summary, result, boxed = ui.evaluate(infer, "text", state, raw)
        infer.assert_called_once_with(load_example("text.json"))
        self.assertIs(result, response)
        self.assertIsNone(boxed)
        self.assertLess(summary.index("<b>issue</b>"), summary.index("<b>loaded</b>"))
        self.assertLess(summary.index("<b>loaded</b>"), summary.index("<b>verification</b>"))
        with self.assertRaises(ValueError):
            ui.evaluate(infer, "text", state, "[]")
        self.assertEqual(infer.call_count, 1)

    def test_media_types_and_examples(self):
        for kind, filename, qtype in (("image", "parcels.jpg", "bbox"), ("video", "conveyor.mp4", "temporal_grounding")):
            with self.subTest(kind=kind):
                initial = ui.editor_example(kind, kind)
                request = ui.build_request(kind, *initial, ui.ASSETS / filename)
                self.assertEqual(request["questions"], load_example(kind + ".json")["questions"])
                self.assertIn(qtype, ui.question_types(kind))
                self.assertNotIn(qtype, ui.question_types("text"))
                other = "video" if kind == "image" else "image"
                with self.assertRaises(ValueError):
                    ui.parse_questions(initial[1], other)
                rows = [{"id": "item", "type": "box" if kind == "image" else qtype, "instructions": "蓝色包裹"},
                        {"id": "seen", "type": "noul", "instructions": "存在蓝色包裹。"}]
                parsed = ui.parse_questions(json.dumps(rows), kind)
                self.assertEqual(parsed["item"], {"type": qtype, "instructions": "蓝色包裹", kind: 0})
                self.assertEqual(list(parsed), ["item", "seen"])

    def test_question_validation(self):
        q = {"type": "noul", "instructions": "Is this valid?", "id": "check"}
        for rows in ([], [dict(q, id=" ")], [q, dict(q, id=" check ")], [dict(q, instructions=" ")],
                     [dict(q, criteria={"true": "Yes", "false": ""})], [dict(q, type="unknown")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                ui.parse_questions(json.dumps(rows), "text")
        for entries in ([["a", "A"]], [["a", "A"], [" a ", "B"]], [["a", ""], ["b", "B"]],
                        [["a", "A"], ["", "B"]], [[str(n), str(n)] for n in range(256)]):
            with self.subTest(choice=len(entries)), self.assertRaises(ValueError):
                ui.parse_questions(json.dumps([dict(q, type="choice", criteria=entries)]), "text")
        for levels in (["a"], ["a", " "], list(map(str, range(11)))):
            with self.subTest(score=len(levels)), self.assertRaises(ValueError):
                ui.parse_questions(json.dumps([dict(q, type="score", criteria=levels)]), "text")
        options = [[str(n), str(n)] for n in range(255)]
        for kind, valid in (("choice", options), ("score", list(map(str, range(10))))):
            parsed = ui.parse_questions(json.dumps([dict(q, type=kind, criteria=valid)]), "text")
            self.assertEqual(len(parsed["check"]["criteria"]), len(valid))

    def test_answer_order_and_escaping(self):
        answer = {"type": "noul", "noul": .8}
        response = {"answers": {"a": answer, "<b>": answer}, "usage": {"input_tokens": 5}, "wall_ms": 2}
        html = ui.render_answers(response, {"<b>": {"instructions": "<script>"}, "a": {}})
        self.assertNotIn("<script>", html)
        self.assertLess(html.index("&lt;b&gt;"), html.index("<b>a</b>"))
        self.assertEqual(html.count("<span>Noul</span>"), 2)

    def test_image_and_video_uploads(self):
        for kind, filename, key in (("image", "parcels.jpg", "object"), ("video", "conveyor.mp4", "event")):
            original = ui.ASSETS / filename
            with tempfile.TemporaryDirectory() as directory:
                local = Path(directory) / ("自定义 " + filename)
                local.write_bytes(original.read_bytes() + b"client")
                for target in ("", "红色包裹"):
                    with self.subTest(kind=kind, target=target):
                        req = ui.media_request(kind, local, target)
                        if target:
                            self.assertEqual(list(req["questions"]), [key])
                            self.assertEqual(req["questions"][key]["instructions"], target)
                        else:
                            self.assertEqual(req["questions"], load_example(kind + ".json")["questions"])
                        data = req["images"][0] if kind == "image" else req["videos"][0]["data"]
                        self.assertEqual(base64.b64decode(data.split(",")[1]), local.read_bytes())
                        self.assertNotIn(directory, json.dumps(req))

    def test_small_probabilities(self):
        self.assertEqual(ui.probability(.000001), "&lt;0.01%")
        self.assertEqual(ui.probability(.999999), "&gt;99.99%")
        self.assertEqual(ui.probability(0.), "0.00%")
        self.assertEqual(ui.probability(1.), "100.00%")

    def test_summary(self):
        answers = {
            "<id>": {"type": "choice", "choice": "b", "probabilities": {"a": .1, "b": .9}},
            "progress": {"type": "score", "legend": {"0": "no", "1": "yes"}, "score": .75},
            "predicate": {"type": "noul", "noul": .34},
            "time": {"type": "temporal_grounding", "segment": [2., 6.], "duration": 8.},
            "box": {"type": "bbox", "bbox": dict(x1=.1, y1=.2, x2=.3, y2=.4)},
        }
        result = {"usage": {"input_tokens": 20}, "wall_ms": 800, "answers": answers}
        questions = {"<id>": {"criteria": {"a": "other", "b": "<b>selected</b>"}},
                     "box": {"instructions": "<img onerror='test'>"}}
        html = ui.render_answers(result, questions)
        self.assertNotIn("<id>", html)
        self.assertNotIn("<img", html)
        self.assertIn("&lt;b&gt;selected&lt;/b&gt;", html)
        self.assertLess(html.index("90.00%"), html.index("10.00%"))
        for item in ("0.750 / 1", "为真概率 · 34.00%", "2.00 – 6.00 s", "0.100, 0.200", "0.80 s"):
            self.assertIn(item, html)
        self.assertIn("P(true) · 34.00%", ui.render_answers(result, questions, "en"))

    def test_selected_option_stays_visible_on_tie(self):
        answer = {"type": "choice", "choice": "b", "probabilities": {"a": .5, "b": .5}}
        result = {"usage": {"input_tokens": 12}, "wall_ms": 120, "answers": {"label": answer}}
        html = ui.render_answers(result, {"label": {}})
        self.assertLess(html.index("<span>b</span>"), html.index("<details>"))
        self.assertLess(html.index("<details>"), html.index("<span>a</span>"))

    def test_box_confidence_is_distinct_from_choice_probability(self):
        result = {"usage": {"input_tokens": 10}, "wall_ms": 20, "answers": {
            "position": {"type": "choice", "choice": "left", "probabilities": {"left": .8, "right": .2}},
            "parcel": {"type": "bbox", "bbox": dict(x1=.1, y1=.2, x2=.3, y2=.4), "confidence": .65},
        }}
        questions = {"position": {}, "parcel": {"instructions": "Red parcel"}}
        for lang, label in (("zh", "定位置信度"), ("en", "Confidence")):
            with self.subTest(lang=lang):
                html = ui.render_answers(result, questions, lang)
                choice, box = html.split('<div class="box-result">')
                self.assertIn("80.00%", choice)
                self.assertIn(label, box)
                self.assertIn("65.00%", box)
                self.assertIn("width:65.0000%", box)
