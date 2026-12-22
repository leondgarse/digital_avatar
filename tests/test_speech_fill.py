"""No spare time and no invitation for the video model to add words of its own."""
import unittest

from backend.comfyui import snap_h3_length
from backend.director import ONLY_SCRIPT_RULE, _ensure_no_text_rule


class SpeechFill(unittest.TestCase):
    def test_length_on_grid_and_close(self):
        self.assertEqual(snap_h3_length(4.5), 107)   # 108 frames went up to 124
        for ds in range(40, 101):
            n = snap_h3_length(ds / 10)
            self.assertEqual(n % 17, 5)
            self.assertTrue(-5 <= n - round(ds / 10 * 24) <= 11, (ds, n))

    def test_rule_once_and_only_with_speech(self):
        p = _ensure_no_text_rule('Audio: voice, saying: "Hi."')
        self.assertEqual(_ensure_no_text_rule(p + " more").count(ONLY_SCRIPT_RULE), 1)
        self.assertNotIn(ONLY_SCRIPT_RULE, _ensure_no_text_rule("Audio: room sound."))


if __name__ == "__main__":
    unittest.main()
