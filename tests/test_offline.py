"""Check fixtures and the launcher interface without loading a model."""
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from .smoke import check_answer
else:
    from smoke import check_answer

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
WINDOWS = os.name == "nt"
SCRIPT = "run.cmd" if WINDOWS else "run.sh"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def locate(*args):
    return subprocess.run(
        [sys.executable, str(EXAMPLES / "locate.py"), *args],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


class Requests(unittest.TestCase):
    def test_routing_changes_only_the_label_city(self):
        conflict = read_json(ROOT / "request.json")
        matched = read_json(EXAMPLES / "matched.json")
        self.assertIn("订单收件城市为杭州", conflict["state"])
        self.assertEqual(conflict["state"].count("苏州"), 1)
        self.assertEqual(dict(conflict, state=conflict["state"].replace("苏州", "杭州")), matched)

    def test_all_tasks_have_examples(self):
        kinds = set()
        for path in [ROOT / "request.json", *sorted(EXAMPLES.glob("*.json"))]:
            req = read_json(path)
            self.assertTrue(req["state"] and req["questions"])
            self.assertFalse("images" in req and "videos" in req)
            for key, q in req["questions"].items():
                self.assertTrue(key and q["instructions"].strip(), path.name)
                kinds.add(q["type"])
                if q["type"] == "choice":
                    self.assertIsInstance(q["criteria"], dict)
                    self.assertGreaterEqual(len(q["criteria"]), 2)
                if q["type"] == "score":
                    self.assertIsInstance(q["criteria"], list)
                    self.assertTrue(2 <= len(q["criteria"]) <= 10)
        self.assertEqual(kinds, {"choice", "noul", "score", "bbox", "temporal_grounding"})

    def test_translations_keep_the_same_question_and_option_ids(self):
        originals = [ROOT / "request.json", *EXAMPLES.glob("*.json")]
        translated = EXAMPLES / "en"
        self.assertEqual({p.name for p in originals}, {p.name for p in translated.glob("*.json")})
        for path in originals:
            with self.subTest(example=path.name):
                zh, en = read_json(path), read_json(translated / path.name)
                self.assertTrue(en["state"].strip())
                self.assertNotRegex(en["state"] + str(en["questions"]), r"[\u4e00-\u9fff]")
                for field in ("images", "videos"):
                    self.assertEqual(zh.get(field), en.get(field))
                self.assertEqual(list(zh["questions"]), list(en["questions"]))
                for key, question in zh["questions"].items():
                    other = en["questions"][key]
                    self.assertTrue(other["instructions"].strip())
                    for field in ("type", "image", "video"):
                        self.assertEqual(question.get(field), other.get(field))
                    if question["type"] == "choice":
                        self.assertEqual(list(question["criteria"]), list(other["criteria"]))
                    if question["type"] == "score":
                        self.assertEqual(len(question["criteria"]), len(other["criteria"]))
        first = read_json(translated / "request.json")
        first["state"] = first["state"].replace("Suzhou", "Hangzhou")
        self.assertEqual(first, read_json(translated / "matched.json"))

    def test_image_matches_embedded_jpeg(self):
        fixture = read_json(EXAMPLES / "image.json")
        path = EXAMPLES / "assets/parcels.jpg"
        mime, payload = fixture["images"][0].split(",", 1)
        self.assertEqual(mime, "data:image/jpeg;base64")
        self.assertEqual(base64.b64decode(payload, validate=True), path.read_bytes())
        proc = locate("--image", str(path), "红色包裹")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        generated = json.loads(proc.stdout)
        self.assertEqual(generated["images"], fixture["images"])
        self.assertEqual(generated["questions"]["object"],
                         {"type": "bbox", "image": 0, "instructions": "红色包裹"})

    def test_video_resolves_relative_path(self):
        fixture = read_json(EXAMPLES / "video.json")
        path = fixture["videos"][0]["path"]
        self.assertEqual((ROOT / path).read_bytes()[4:8], b"ftyp")
        event = fixture["questions"]["red_parcel"]
        proc = locate("--video", path, event["instructions"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        generated = json.loads(proc.stdout)
        self.assertEqual(generated["videos"], [{"path": str((ROOT / path).resolve())}])
        self.assertEqual(generated["questions"]["event"], event)

    def test_reject_invalid_image_or_blank_description(self):
        for path, target in [("request.json", "object"), ("examples/assets/parcels.jpg", " ")]:
            with self.subTest(path=path):
                proc = locate("--image", path, target)
                self.assertNotEqual(proc.returncode, 0)
                self.assertFalse(proc.stdout)

    def test_video_check_identifies_missing_tools_before_inference(self):
        with tempfile.TemporaryDirectory() as empty:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tests/smoke.py"), "--video"],
                cwd=empty, env=dict(os.environ, PATH=empty),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(b"ffmpeg, ffprobe", proc.stderr)
        self.assertFalse(proc.stdout)


class ChoiceValidation(unittest.TestCase):
    def setUp(self):
        self.question = read_json(ROOT / "request.json")["questions"]["route"]

    def check(self, p):
        check_answer({"type": "choice", "choice": "review",
                      "probabilities": p, "confidence": 0.9976260654679117}, self.question)

    def test_high_confidence_probabilities(self):
        # Rank high-confidence predictions without rounding the smaller probabilities.
        self.check({"review": 0.9984173769786079, "sort": 0.0013399821107189045,
                    "repack": 0.00024264091067313867})

    def test_wrong_or_malformed_probabilities(self):
        for p in [
            {"review": 0.1, "sort": 0.8, "repack": 0.1},
            {"review": 0.9, "sort": 0.1},
            {"review": 0.9, "sort": 0.1, "repack": 0.1},
            {"review": 1.1, "sort": -0.1, "repack": 0},
            {"review": True, "sort": 0, "repack": 0},
            {"review": float("nan"), "sort": 0, "repack": 0},
        ]:
            with self.subTest(p=p), self.assertRaises(ValueError):
                self.check(p)


class Launcher(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "test project"
        self.root.mkdir()
        shutil.copy2(ROOT / SCRIPT, self.root)
        self.model = self.root / "test model.gguf"
        self.env = dict(os.environ, SENSENOVA_DECISION_MODEL=str(self.model))
        self.cmd = ["cmd.exe", "/d", "/c", SCRIPT] if WINDOWS else [str(self.root / SCRIPT)]

    def launch(self, *args, stdin=b"", cwd=None):
        return subprocess.run(self.cmd + list(args), cwd=cwd or self.root, env=self.env,
                              input=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def test_help_before_model_check(self):
        proc = self.launch("--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(b"SENSENOVA_DECISION_MODEL", proc.stdout)

    def test_missing_files_fail_before_build(self):
        proc = self.launch()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(b"test model.gguf", proc.stderr)
        self.model.touch()
        proc = self.launch("missing.json")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(b"missing.json", proc.stderr)
        self.assertFalse((self.root / "build").exists())

    @unittest.skipIf(WINDOWS, "POSIX build tool discovery")
    def test_first_build_uses_project_tools_and_respects_cuda_path(self):
        self.model.touch()
        (self.root / "request.json").touch()
        (self.root / "src/llama.cpp/tools/server").mkdir(parents=True)
        (self.root / "src/llama.cpp/tools/server/sensenova-decision-infer.cpp").touch()
        tools = self.root / "tools"
        tools.mkdir()
        for name in ("dirname", "mkdir", "sort", "tr", "paste", "cat"):
            (tools / name).symlink_to(shutil.which(name))
        self.env.update(PATH=str(tools), CUDA_HOME=str(self.root / "cuda toolkit"))
        for name in ("CUDA_VISIBLE_DEVICES", "CUDAToolkit_ROOT", "CUDACXX"):
            self.env.pop(name, None)

        def script(path, body):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
            path.chmod(0o755)

        script(tools / "uname", "echo Linux")
        script(tools / "nvidia-smi", "echo 8.9")
        proc = self.launch()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(b"uv pip install -r requirements.txt", proc.stderr)

        # Stop at configure time and check which compiler the build would use.
        script(self.root / ".venv/bin/cmake", "nvcc >&2\nexit 1")
        script(Path(self.env["CUDA_HOME"]) / "bin/nvcc", "echo from-cuda-home")
        self.assertIn(b"from-cuda-home", self.launch().stderr)
        script(tools / "nvcc", "echo from-path")
        self.assertIn(b"from-path", self.launch().stderr)

    @unittest.skipIf(WINDOWS, "POSIX launcher argument and stream forwarding")
    def test_forward_file_stdin_and_exit_code(self):
        # Exercise only the shell routing. Real GPU output is tested in smoke.py.
        self.model.touch()
        tools = self.root / "tools"
        tools.mkdir()
        self.env["PATH"] = str(tools) + os.pathsep + self.env["PATH"]
        self.env.pop("CUDA_VISIBLE_DEVICES", None)
        runner = self.root / "build/cuda/bin/sensenova-decision-infer"
        runner.parent.mkdir(parents=True)
        for path, body in [
            (tools / "uname", "echo Linux"),
            (tools / "nvidia-smi", "echo 8.9"),
            (runner, 'test "$1" = "$SENSENOVA_DECISION_MODEL" || exit 8\ncat\nexit 7'),
        ]:
            path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
            path.chmod(0o755)
        (self.root / "request.json").write_bytes(b"default")
        (self.root.parent / "custom input.json").write_bytes(b"custom")
        for args, payload in [([], b"default"), (["custom input.json"], b"custom"), (["-"], b"pipe")]:
            with self.subTest(args=args):
                proc = self.launch(*args, stdin=b"pipe", cwd=self.root.parent)
                self.assertEqual(proc.returncode, 7, proc.stderr)
                self.assertEqual(proc.stdout, payload)


if __name__ == "__main__":
    unittest.main()
