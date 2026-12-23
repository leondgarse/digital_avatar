"""The paid renderer without calling it: clip length, daily limit, what is sent, and a job from start to end."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("AVATAR_DATA_DIR", tempfile.mkdtemp())
from fastapi import Request   # noqa: E402

from backend import minimax_api as m   # noqa: E402
from backend.config import DATA_DIR, ensure_dirs   # noqa: E402
from backend.models import Avatar, AvatarAsset   # noqa: E402

ensure_dirs()


def asset(kind, name):
    (DATA_DIR / name).write_bytes(b"x")
    return AvatarAsset(id=name, kind=kind, filename=name, original_name=name, rel_path=name)


class MiniMax(unittest.TestCase):
    def setUp(self):
        (DATA_DIR / "minimax_usage.json").unlink(missing_ok=True)

    def test_length(self):
        self.assertEqual(m.clip_seconds("Hello there."), 4)
        self.assertEqual(m.clip_seconds("word " * 45), 15)
        self.assertEqual(m.clip_seconds("Hello there.", 9), 9)
        with self.assertRaises(ValueError):
            m.clip_seconds("word " * 60)

    def test_daily_limit(self):
        m.book(m.DAILY_SEC - 5)
        with self.assertRaises(ValueError):
            m.book(6)
        m.book(-10)
        m.book(15)

    def test_request(self):
        a = Avatar(id="a", name="a", images=[asset("image", "p.png")], audios=[asset("audio", "v.wav")], created_at="", updated_at="")
        b = m.build_request(a, "Hi lah.", "In an office.", "auto", "9:16_hd", 5)
        self.assertEqual([c.get("role") for c in b["content"]], [None, "reference_image", "reference_audio"])
        self.assertIn('"Hi lah."', b["content"][0]["text"])
        self.assertNotIn("<Picture", b["content"][0]["text"])
        self.assertEqual((b["ratio"], b["duration"]), ("9:16", 5))
        self.assertTrue(b["content"][2]["audio_url"]["url"].startswith("data:audio/wav;base64,"))

    def test_failed_start_gives_seconds_back(self):
        from backend import app, storage
        from backend.models import GenerateRequest
        av = storage.create_avatar(name="t", description="")
        av.images = [asset("image", "p.png")]
        storage.save_avatar(av)
        with mock.patch.object(m, "api_key", return_value="k"), \
                mock.patch.object(m, "start", side_effect=RuntimeError("MiniMax: no money")):
            j = app.api_generate(GenerateRequest(avatar_id=av.id, script="Hello.", engine="minimax"), Request({"type": "http", "headers": []}))
            for _ in range(50):
                got = storage.get_job(j["id"])
                if got.status == "failed":
                    break
                time.sleep(0.05)
        self.assertEqual((got.status, got.model), ("failed", m.MODEL_NAME))
        self.assertIn("no money", got.error)
        self.assertEqual(list(json.loads((DATA_DIR / "minimax_usage.json").read_text()).values()), [0])


if __name__ == "__main__":
    unittest.main()
