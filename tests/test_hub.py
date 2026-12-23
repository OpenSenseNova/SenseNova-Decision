"""Exercise Hub request handling offline with a mocked download client."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch

ROOT = Path(__file__).resolve().parents[1]
REPO = "sensenova/SenseNova-Decision-4B"
HTTPS = f"https://huggingface.co/{REPO}/resolve/main/"
AVAILABLE = all(importlib.util.find_spec(name) for name in ("huggingface_hub", "PIL"))


@unittest.skipUnless(AVAILABLE, "Requires the Hugging Face Hub and Pillow")
class HubMediaTests(unittest.TestCase):
    def setUp(self):
        from sensenova_decision import hub

        self.hub = hub
        self.download = self.enterContext(patch.object(hub, "hf_hub_download", return_value="/cached/file"))

    def test_bundled_examples(self):
        jpg = "examples/assets/parcels.jpg"
        mp4 = "examples/assets/conveyor.mp4"
        original = {"images": [HTTPS + jpg]}
        self.assertEqual(self.hub.resolve_media(original)["images"], [str(ROOT / jpg)])
        self.assertEqual(original["images"], [HTTPS + jpg])
        for url in (HTTPS + mp4, f"hf://{REPO}/{mp4}"):
            output = self.hub.resolve_media({"videos": [{"url": url}]})
            self.assertEqual(output["videos"], [{"url": str(ROOT / mp4)}])
        self.download.assert_not_called()

    def test_local_inputs_are_preserved(self):
        from PIL import Image

        local = [Image.new("RGB", (8, 8)), "data:image/jpeg;base64,YQ==", Path("photo.jpeg"), "C:/a.jpg"]
        self.assertEqual(self.hub.resolve_media({"images": local})["images"], local)
        embedded = {"videos": [{"data": "data:video/mp4;base64,YQ=="}]}
        self.assertEqual(self.hub.resolve_media(embedded), embedded)
        self.download.assert_not_called()

    def test_frames_and_revision(self):
        frame = "hf://datasets/org/name@v2/img/a.png"
        video = {"frames": [frame], "duration": 1.0, "timestamps": [0.0]}
        result = self.hub.resolve_media({"videos": [video]})
        self.assertEqual(result["videos"], [{**video, "frames": ["/cached/file"]}])
        self.assertEqual(video["frames"], [frame])
        self.hub.resolve_media({"images": [f"hf://{REPO}@v1/examples/assets/parcels.jpg"]})
        self.assertEqual(
            self.download.call_args_list,
            [
                call(
                    repo_type="dataset",
                    repo_id="org/name",
                    revision="v2",
                    filename="img/a.png",
                    endpoint="https://huggingface.co",
                ),
                call(
                    repo_type="model",
                    repo_id=REPO,
                    revision="v1",
                    filename="examples/assets/parcels.jpg",
                    endpoint="https://huggingface.co",
                ),
            ],
        )

    def test_links_and_traversal(self):
        for value in (
            "http://huggingface.co/other",
            "s://example.invalid/a",
            "https://huggingface.co.example.invalid/other",
            "https://example.invalid@huggingface.co/other",
            "//example.invalid/a",
            "hf://org/model",
            "hf://org/model@../img.png",
            "hf://org/model/../img.png",
            HTTPS + "%2e%2e/a.png",
            HTTPS + "examples%5c..%5ca.png",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.hub.resolve_media({"images": [{"url": value}]})
        with self.assertRaises(ValueError):
            self.hub.resolve_media({"videos": [{"path": "hf://org/name/v.mp4", "frames": []}]})
        self.download.assert_not_called()

    def test_sibling_file_is_not_an_example(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "repo"
            (root / "examples/assets").mkdir(parents=True)
            outside = root.parent / "other.jpg"
            outside.touch()
            try:
                (root / "examples/assets/parcels.jpg").symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("Creating symlinks is unavailable")
            with patch.object(self.hub, "_ROOT", root):
                request = {"images": [HTTPS + "examples/assets/parcels.jpg"]}
                self.assertEqual(self.hub.resolve_media(request)["images"], ["/cached/file"])
        self.download.assert_called_once()
