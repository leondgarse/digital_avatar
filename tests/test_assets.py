"""A video's sound becomes the avatar's voice clip until the user gives one. Needs ffmpeg."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("AVATAR_DATA_DIR", tempfile.mkdtemp())
from backend import media, storage   # noqa: E402
from backend.config import DATA_DIR, ensure_dirs   # noqa: E402


class VideoVoice(unittest.TestCase):
    def test_voice_from_video_then_replaced(self):
        ensure_dirs()
        with tempfile.TemporaryDirectory() as t:
            v, w = Path(t) / "v.mp4", Path(t) / "w.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=d=3:s=320x240", "-f", "lavfi", "-i",
                            "sine=d=3", "-shortest", str(v)], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=3", str(w)], check=True)
            a = storage.create_avatar(name="t", description="")
            storage.add_avatar_asset(a.id, "video", "v.mp4", v.read_bytes())
            got = storage.get_avatar(a.id)
            self.assertFalse(got.videos[0].has_audio)
            self.assertEqual([x.original_name for x in got.audios], ["Voice from v.mp4"])
            self.assertTrue(media.probe_media(DATA_DIR / got.audios[0].rel_path)["has_audio"])
            storage.add_avatar_asset(a.id, "audio", "w.wav", w.read_bytes())
            self.assertEqual([x.original_name for x in storage.get_avatar(a.id).audios], ["w.wav"])
            storage.delete_avatar(a.id)


if __name__ == "__main__":
    unittest.main()
