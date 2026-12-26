"""Exercise the native input contract offline with a tiny tokenizer and no weights."""

import base64
import importlib.util
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DEPS = ("torch", "torchvision", "transformers", "tokenizers", "PIL")
AVAILABLE = all(importlib.util.find_spec(name) is not None for name in DEPS)


@unittest.skipUnless(AVAILABLE, "Requires Safetensors inference dependencies")
class ProcessingTests(unittest.TestCase):
    def setUp(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import (
            PreTrainedTokenizerFast,
            Qwen2VLImageProcessor,
            Qwen3VLVideoProcessor,
        )

        from sensenova_decision.processing import DecisionProcessor

        codes = list("ABCDEF")
        tokens = ["[UNK]", *codes, "<|fim_suffix|>", "<|image_pad|>", "<|video_pad|>"]
        vocab = {name: i for i, name in enumerate(tokens)}
        backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", extra_special_tokens=tokens[-3:]
        )
        processor = SimpleNamespace(
            tokenizer=self.tokenizer,
            image_processor=Qwen2VLImageProcessor(patch_size=16),
            video_processor=Qwen3VLVideoProcessor(patch_size=16),
        )
        config = {
            "image_token_id": 8,
            "video_token_id": 9,
            "text_config": {"vocab_size": 16, "max_position_embeddings": 10000},
        }
        settings = {
            "text_max_tokens": 1000,
            "image_min_tokens": 4,
        }
        video = {
            "video_max_frames": 4,
            "video_frame_max_pixels": 4096,
            "video_max_tokens": 64,
            "video_max_duration_seconds": 3600,
        }
        self.head = {
            "num_classes": 6,
            "source_choice_ids": list(range(1, 7)),
            "image_max_pixels": 16384,
            "bbox": {
                "markers": ["<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>"],
                "marker_token_ids": [10, 11, 12, 13],
            },
            "temporal": {
                "markers": ["<|time_start|>", "<|time_end|>"],
                "marker_token_ids": [14, 15],
                "video_config": video,
            },
        }
        self.args = processor, config, codes, settings, self.head
        self.encoder = DecisionProcessor(*self.args)

    @patch.dict(os.environ, clear=False)
    def test_context_limit(self):
        from sensenova_decision.processing import _check_length, _context_limit

        key = "SENSENOVA_DECISION_MAX_CTX"
        os.environ.pop(key, None)
        limit = _context_limit(262144)
        self.assertEqual(limit, 262144)
        _check_length(262144, 262144, limit)
        with self.assertRaisesRegex(ValueError, "at most 262144"):
            _check_length(262145, 262144, limit)
        os.environ[key] = ""
        self.assertEqual(_context_limit(262144), 262144)
        os.environ[key] = "8192"
        _check_length(8192, 262144, _context_limit(262144))
        with self.assertRaisesRegex(ValueError, key + "=8193"):
            _check_length(8193, 262144, _context_limit(262144))
        self.assertEqual(_context_limit(4096), 4096)
        for value in ("0", "-1", "8k"):
            os.environ[key] = value
            with self.assertRaisesRegex(ValueError, "positive integer"):
                _context_limit(262144)

    def test_memory_hints(self):
        import torch
        from sensenova_decision import InferenceMemoryError
        from sensenova_decision.inference import _memory_hint

        with self.assertRaisesRegex(InferenceMemoryError, "SENSENOVA_DECISION_MAX_CTX"):
            with _memory_hint(loading=False):
                raise torch.OutOfMemoryError()
        with self.assertRaisesRegex(InferenceMemoryError, "loading model weights"):
            with _memory_hint(loading=True):
                raise MemoryError()
        with self.assertRaisesRegex(RuntimeError, "unrelated"):
            with _memory_hint(loading=False):
                raise RuntimeError("unrelated")

    def test_option_images_follow_state_order_without_repeating_pixels(self):
        state = "背景<image> (b) <image> + <image> (a) <image>"
        question = {"type": "choice", "criteria": {"a": "<image>", "b": "<image> + <image>", "c": "无"}}
        prompt, keys = self.encoder._render(question, state, [1, 2, 3, 4], "")
        self.assertEqual(keys, ["a", "b", "c"])
        self.assertEqual(prompt.count("<|image_pad|>"), 4)
        self.assertIn("A: a: [Image 4 above]", prompt)
        self.assertIn("B: b: [Image 2 above] + [Image 3 above]", prompt)
        self.assertIn("C: c: 无", prompt)
        self.assertEqual(question["criteria"]["a"], "<image>")

    def test_option_image_labels_are_local_to_each_question(self):
        from sensenova_decision.processing import _resolve_option_images

        options = {"x": "<image>", "other": "none"}
        for state in ("(x) <image>", "背景<image> (x) <image>"):
            labelled, result = _resolve_option_images(state, options)
            number = state.count("<image>")
            self.assertTrue(labelled.endswith(f"(x) [Image {number}] <image>"))
            self.assertEqual(result["x"], f"[Image {number} above]")
            self.assertEqual(options["x"], "<image>")

    def test_option_image_requires_a_unique_match(self):
        from sensenova_decision.processing import _resolve_option_images

        for state in ("(y) <image>", "(x) <image> (x) <image>"):
            with self.assertRaisesRegex(ValueError, "Ambiguous image reference for x"):
                _resolve_option_images(state, {"x": "<image>"})

    def test_codebook_and_marker_ids_are_checked(self):
        from sensenova_decision.processing import DecisionProcessor

        self.head["temporal"]["marker_token_ids"].reverse()
        with self.assertRaisesRegex(ValueError, "marker_token_ids"):
            DecisionProcessor(*self.args)
        self.head["source_choice_ids"] = [2, 1, 3, 4, 5, 6]
        with self.assertRaisesRegex(ValueError, "codebook"):
            DecisionProcessor(*self.args)

    def test_question_order_and_readout(self):
        for path in (EXAMPLES / "text.json", EXAMPLES / "en/text.json"):
            request = json.loads(path.read_text(encoding="utf-8"))
            request["state"] += "<|fim_suffix|>"
            with patch.object(self.tokenizer, "encode", wraps=self.tokenizer.encode) as encode:
                rows = dict(self.encoder.encode(request))
            self.assertEqual(list(rows), list(request["questions"]))
            self.assertEqual(rows["issue"].keys, list(request["questions"]["issue"]["criteria"]))
            self.assertEqual(rows["loaded"].keys, ["true", "false"])
            self.assertEqual(rows["verification"].keys, ["0", "1", "2"])
            self.assertIn("Options:\nA: true: Yes\nB: false: No\n", encode.call_args_list[1].args[0])
            for row in rows.values():
                self.assertEqual(row.inputs["input_ids"][0, -1].item(), 7)
                self.assertEqual(row.positions, [])

    def test_multiple_images_share_the_token_budget(self):
        request = json.loads((EXAMPLES / "image.json").read_text(encoding="utf-8"))
        request["questions"].pop("parcel")
        request["images"] *= 9
        question = dict(self.encoder.encode(request))["position"]
        self.assertEqual(len(question.inputs["image_grid_thw"]), 9)
        self.encoder.max_ctx = question.inputs["input_ids"].numel() - 1
        with self.assertRaisesRegex(ValueError, "exceeding the limit"):
            list(self.encoder.encode(request))
        self.encoder.max_ctx = 20
        with self.assertRaisesRegex(ValueError, "Images alone exceed"):
            list(self.encoder.encode(request))

    def test_image_tokens_and_shared_features(self):
        request = json.loads((EXAMPLES / "image.json").read_text(encoding="utf-8"))
        choice, box = dict(self.encoder.encode(request)).values()
        self.assertIs(choice.inputs["pixel_values"], box.inputs["pixel_values"])
        self.assertEqual(box.inputs["input_ids"][0, box.positions].tolist(), [10, 11, 12, 13])
        self.assertEqual(box.inputs["mm_token_type_ids"].sum(), box.inputs["image_grid_thw"].prod() // 4)
        request["images"] = [EXAMPLES / "assets/parcels.jpg"]
        local = dict(self.encoder.encode(request))["parcel"]
        self.assertTrue(local.inputs["pixel_values"].equal(box.inputs["pixel_values"]))

    def test_full_span_timestamps_and_odd_frame_padding(self):
        from PIL import Image

        video = {"frames": [Image.new("RGB", (64, 64))] * 3, "timestamps": [0, 0.4, 2.9], "duration": 3}
        request = {
            "videos": [video],
            "questions": {"q": {"type": "temporal_grounding", "instructions": "Event"}},
        }
        with patch.object(self.tokenizer, "encode", wraps=self.tokenizer.encode) as encode:
            row = dict(self.encoder.encode(request))["q"]
        self.assertIn("<0.2 seconds>", encode.call_args.args[0])
        self.assertIn("<2.9 seconds>", encode.call_args.args[0])
        self.assertEqual(row.inputs["input_ids"][0, row.positions].tolist(), [14, 15])
        self.assertEqual(row.duration, 3.0)
        video["timestamps"] = [0, 2, 2]
        with self.assertRaisesRegex(ValueError, "timestamps"):
            list(self.encoder.encode(request))

    def test_duration_tiers_sample_by_source_time(self):
        from sensenova_decision.media import _sample

        config = {
            "video_frame_policy": "duration_tiers",
            "video_base_frames": 2,
            "video_base_duration_seconds": 180,
            "video_max_frames": 8,
        }
        times = [0, 0.1, 0.2, 0.3, 30, 59, 90]
        self.assertEqual(_sample(times, 180, config), [0, 6])
        self.assertEqual(_sample(times, 181, config), [0, 4, 5, 6])

    @unittest.skipUnless(importlib.util.find_spec("av"), "Video file decoding requires PyAV")
    def test_video_file_and_data_url(self):
        request = json.loads((EXAMPLES / "en/video.json").read_text(encoding="utf-8"))
        path = EXAMPLES / "assets/conveyor.mp4"
        request["videos"] = [{"path": path}]
        choice, segment = dict(self.encoder.encode(request)).values()
        self.assertIs(choice.inputs["pixel_values_videos"], segment.inputs["pixel_values_videos"])
        request["videos"] = [
            {"data": "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()}
        ]
        embedded = dict(self.encoder.encode(request))["red_parcel"]
        for key, tensor in embedded.inputs.items():
            self.assertTrue(tensor.equal(segment.inputs[key]), key)

    def test_reject_remote_media(self):
        for field in ("images", "videos"):
            with self.assertRaisesRegex(ValueError, "local"):
                list(
                    self.encoder.encode(
                        {field: ["https://example.invalid/"], "questions": {"q": {"type": "noul"}}}
                    )
                )

    def test_pyav_ffmpeg_error_without_av_error_attribute(self):
        from sensenova_decision import InputValidationError
        from sensenova_decision.media import _av_decode_errors, _read_frames

        class FakeFFmpegError(Exception):
            pass

        class FakeInvalidDataError(FakeFFmpegError, ValueError):
            pass

        class LegacyAVError(Exception):
            pass

        pyav19 = SimpleNamespace(error=SimpleNamespace(FFmpegError=FakeFFmpegError))
        self.assertFalse(hasattr(pyav19, "AVError"))
        self.assertEqual(_av_decode_errors(pyav19), (FakeFFmpegError,))
        legacy_av = SimpleNamespace(AVError=LegacyAVError)
        self.assertEqual(_av_decode_errors(legacy_av), (LegacyAVError,))

        video_cfg = self.head["temporal"]["video_config"]
        bad_url = "data:video/mp4;base64,YWJj"

        def open_fail(*_a, **_kw):
            raise FakeInvalidDataError("Invalid data found when processing input")

        with patch.dict("sys.modules", {"av": SimpleNamespace(error=pyav19.error, open=open_fail, time_base=1000000)}):
            with self.assertRaises(InputValidationError):
                _read_frames(bad_url, video_cfg, 32)

        class DecodeFailContainer:
            duration = 2000000

            def __init__(self, fail_on_seek=False):
                self._fail_on_seek = fail_on_seek
                self.stream = SimpleNamespace(
                    duration=2000,
                    time_base=0.001,
                    codec_context=SimpleNamespace(width=64, height=64),
                )
                self.streams = SimpleNamespace(video=[self.stream])

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def decode(self, _stream):
                if not self._fail_on_seek:
                    raise FakeInvalidDataError("corrupt packet")
                yield SimpleNamespace(time=0.0)
                yield SimpleNamespace(time=1.0)

            def seek(self, *_a, **_kw):
                raise FakeInvalidDataError("corrupt seek index")

        for fail_seek in (False, True):
            fake_mod = SimpleNamespace(
                error=pyav19.error,
                time_base=1000000,
                open=lambda *_a, fs=fail_seek, **_kw: DecodeFailContainer(fail_on_seek=fs),
            )
            with patch.dict("sys.modules", {"av": fake_mod}):
                with self.assertRaises(InputValidationError):
                    _read_frames(bad_url, video_cfg, 32)

        if importlib.util.find_spec("av") is not None:
            with self.assertRaises(InputValidationError):
                list(
                    self.encoder.encode(
                        {
                            "state": "q",
                            "videos": [bad_url],
                            "questions": {"q": {"type": "temporal_grounding", "instructions": "find"}},
                        }
                    )
                )

    def test_reject_out_of_range_media_aliases_and_malformed_question_types(self):
        from sensenova_decision import InputValidationError

        img_req = json.loads((EXAMPLES / "image.json").read_text(encoding="utf-8"))
        one_img = img_req["images"][0]

        valid_with_one = {
            "state": "inspect <image:1>",
            "images": [one_img],
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": "check <image:1>",
                    "criteria": {"a": "matches <image:1>", "b": "other"},
                }
            },
        }
        encoded = dict(self.encoder.encode(valid_with_one))
        self.assertIn("q", encoded)

        invalid_payloads = [
            {"state": "compare <image:2>", "images": [], "questions": {"q": {"type": "noul"}}},
            {"state": "watch <video:2>", "images": [], "questions": {"q": {"type": "noul"}}},
            {"state": "q", "images": [], "questions": {"q": {"type": "noul", "instructions": "compare <image:2>"}}},
            {"state": "q", "images": [], "questions": {"q": {"type": "noul", "instructions": "watch <video:2>"}}},
            {
                "state": "q",
                "images": [],
                "questions": {"q": {"type": "noul", "criteria": {"true": "<image:2>", "false": "no"}}},
            },
            {
                "state": "q",
                "images": [one_img],
                "questions": {"q": {"type": "noul", "instructions": "compare <image:2>"}},
            },
            {
                "state": "q",
                "images": [one_img],
                "questions": {"q": {"type": "noul", "criteria": {"true": "<image:2>", "false": "no"}}},
            },
            {
                "state": "q",
                "images": [one_img],
                "questions": {"q": {"type": "noul", "instructions": "watch <video:1>"}},
            },
            {"state": "q", "images": [], "questions": {"q": {"type": ["noul"]}}},
            {"state": "q", "images": [one_img], "questions": {"q": {"type": ["noul"]}}},
            {"state": "q", "images": [], "questions": {"q": {"type": 123}}},
            {"state": "q", "images": [], "questions": {"q": {"type": None}}},
            {"state": "q", "images": [], "questions": {"q": {"type": "noul", "instructions": 123}}},
            {"state": "q", "images": [], "questions": {"q": {"type": "noul", "criteria": 123}}},
            {"state": "q", "images": "x", "questions": {"q": {"type": "noul"}}},
            {"state": "q", "videos": 123, "questions": {"q": {"type": "noul"}}},
            {"state": 123, "images": [], "questions": {"q": {"type": "noul"}}},
            {"state": None, "images": [], "questions": {"q": {"type": "noul"}}},
        ]
        for bad in invalid_payloads:
            with self.subTest(bad=bad):
                with self.assertRaises(InputValidationError):
                    list(self.encoder.encode(bad))
