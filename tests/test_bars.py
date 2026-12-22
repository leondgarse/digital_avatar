"""Black bars drawn into a video are noticed; a full frame is not."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from backend.media import has_black_bars


class Bars(unittest.TestCase):
    def test_bars(self):
        with tempfile.TemporaryDirectory() as t:
            for name, vf, want in (("full", "null", False), ("bars", "scale=200:180,pad=320:180:60:0", True)):
                p = Path(t) / f"{name}.mp4"
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=d=1:s=320x180", "-vf", vf,
                                "-pix_fmt", "yuv420p", str(p)], check=True)
                self.assertEqual(has_black_bars(p), want, name)


if __name__ == "__main__":
    unittest.main()
