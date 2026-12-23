"""Offline regression checks for the release video preprocessing path."""

import base64
import hashlib
import importlib.util
import json
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = ("av", "torch", "torchvision", "transformers", "safetensors", "PIL")
AVAILABLE = all(importlib.util.find_spec(name) is not None for name in DEPS)


@unittest.skipUnless(AVAILABLE, "Requires Safetensors inference dependencies")
class VideoAlignmentTests(unittest.TestCase):
    def test_release_rgb_and_timestamps(self):
        from sensenova_decision.media import _read_frames

        config = json.loads((ROOT / "sensenova_decision/config.json").read_text(encoding="utf-8"))
        policy = config["head"]["temporal"]["video_config"]
        path = ROOT / "examples/assets/conveyor.mp4"
        url = "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        # FFmpeg 4.4.2 reference: bicubic scale to 480x256, raw RGB24 in presentation order.
        expected = "aaada1e991ff1d5633c6a66acd966bd2fb76f5c1c59d36e87b755b956b82749b"
        indices = [*range(0, 64, 2), *range(65, 128, 2)]
        for name, source in (("file", path), ("data URL", {"data": url})):
            with self.subTest(source=name):
                images, timestamps, duration = _read_frames(source, policy, 32)
                self.assertEqual(duration, 8.0)
                self.assertEqual(timestamps, [i / 16 for i in indices])
                self.assertEqual(len(images), 64)
                digest = hashlib.sha256()
                for image in images:
                    self.assertEqual(image.size, (480, 256))
                    digest.update(image.tobytes())
                self.assertEqual(digest.hexdigest(), expected)

    def test_unscaled_yuv420_reference_rounding(self):
        import av
        import numpy as np

        from sensenova_decision.media import _rgb_frames

        # Fixed raw YUV fixture and RGB24 hashes from FFmpeg 4.4.2 on x86.
        raw = np.random.default_rng(21).integers(0, 256, (48, 32), dtype=np.uint8)
        expected = {
            1: "f386fbb9318ab0bb1a307d41b5bb0eb670c45057cfcd2d62adafb45f1c4661d8",
            6: "0e97446b587d925ac3a55ad81ec2fb4a36d9210d144b7501450bc6009048e8c2",
        }
        for space, digest in expected.items():
            with self.subTest(colorspace=space):
                frame = av.VideoFrame.from_ndarray(raw, format="yuv420p")
                frame.colorspace = space
                frame.time_base = Fraction(1, 24)
                image = next(_rgb_frames([frame], (32, 32)))
                self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(), digest)

    def test_rgb_input_is_preserved(self):
        import av
        import numpy as np

        from sensenova_decision.media import _rgb_frames

        rgb = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.time_base = Fraction(1, 24)
        output = next(_rgb_frames([frame], (32, 32)))
        self.assertEqual(output.tobytes(), rgb.tobytes())

    def test_extracted_frames_drop_alpha_like_reference(self):
        from PIL import Image

        from sensenova_decision.media import _image, _read_frames

        config = json.loads((ROOT / "sensenova_decision/config.json").read_text(encoding="utf-8"))
        policy = config["head"]["temporal"]["video_config"]
        rgba = Image.new("RGBA", (32, 32), (20, 30, 40, 0))
        source = {"frames": [rgba, rgba], "timestamps": [0, 0.5], "duration": 1}
        frames, _, _ = _read_frames(source, policy, 32)
        self.assertEqual([frame.getpixel((0, 0)) for frame in frames], [(20, 30, 40)] * 2)
        self.assertEqual(_image(rgba).getpixel((0, 0)), (255, 255, 255))

    def test_duration_tier_reduces_whole_patches_to_fit_both_budgets(self):
        from PIL import Image

        from sensenova_decision.media import _read_frames

        config = {
            "video_frame_policy": "duration_tiers",
            "video_base_frames": 2,
            "video_base_duration_seconds": 1,
            "video_max_frames": 8,
            "video_max_duration_seconds": 8,
            "video_frame_max_pixels": 4096,
            "video_max_tokens": 13,
            "video_max_input_tokens": 16,
        }
        source = {"frames": [Image.new("RGB", (64, 64))] * 8, "timestamps": list(range(8)), "duration": 8}
        # Eight frames require 16 visual tokens. The visual budget allows three pairs.
        _, times, _ = _read_frames(source, config, 32)
        self.assertEqual(times, [0, 1, 3, 4, 6, 7])

        # A longer question leaves room for only two pairs. Both endpoints remain.
        _, times, _ = _read_frames(
            source, config, 32, count_tokens=lambda prefix: 7 + prefix.count("<|video_pad|>")
        )
        self.assertEqual(times, [0, 2, 5, 7])
        with self.assertRaisesRegex(ValueError, "token budget"):
            _read_frames(source, config, 32, count_tokens=lambda prefix: 20)

    def test_long_question_keeps_other_video_questions_intact(self):
        from PIL import Image

        if __package__:
            from .test_processing import ProcessingTests
        else:
            from test_processing import ProcessingTests

        fixture = ProcessingTests()
        fixture.setUp()
        policy = fixture.head["temporal"]["video_config"]
        policy.update(
            video_frame_policy="duration_tiers",
            video_base_duration_seconds=1,
            video_base_frames=2,
            video_max_frames=8,
        )
        source = {"frames": [Image.new("RGB", (64, 64))] * 8, "timestamps": list(range(8)), "duration": 8}
        short = {"type": "temporal_grounding", "instructions": "Find"}
        payload = {"videos": [source], "questions": {"short": short}}
        single = dict(fixture.encoder.encode(payload))["short"]
        policy["video_max_input_tokens"] = single.inputs["input_ids"].numel()
        payload["questions"] = {"long": dict(short, instructions="Find the falling parcel"), "short": short}
        long_row, short_row = dict(fixture.encoder.encode(payload)).values()
        self.assertLess(long_row.inputs["video_grid_thw"][0, 0].item(), 4)
        self.assertEqual(long_row.duration, 8.0)
        for key, tensor in single.inputs.items():
            self.assertTrue(tensor.equal(short_row.inputs[key]), key)
