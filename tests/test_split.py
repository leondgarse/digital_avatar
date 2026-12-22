"""python -m unittest discover tests   (from the repo's root)"""
import re
import unittest

from backend.director import MAX_CLIP_SEC, _speech_seconds, split_script

EN = ("Hi everyone, welcome to your first day at the warehouse. Before you go in, put on your safety shoes and your vest "
      "first, okay? If you see anything spill on the floor, don't just walk past, tell your supervisor straight away. "
      "Any questions, just ask me lah.")
ZH = "在印度洋贸易史和新加坡的早期发展中，这个词的分量非常重。它指的是印度南部泰米尔纳德邦的一个地区，而孕育出这个文化的是当地一个非常特殊的群体。"


class Split(unittest.TestCase):
    def check(self, text):
        clips = split_script(text)
        self.assertEqual(re.sub(r"\s", "", "".join(c for c, _ in clips)), re.sub(r"\s", "", text))   # every word, in order
        for words, sec in clips:
            self.assertLessEqual(sec, MAX_CLIP_SEC)
            self.assertGreaterEqual(sec + 0.05, _speech_seconds(words))
        return clips

    def test_english_two_full_clips(self):
        clips = self.check(EN)
        self.assertEqual(len(clips), 2)
        for words, sec in clips:
            self.assertLess(sec - _speech_seconds(words), 0.5)   # no room for made-up speech

    def test_short_sentences_share_a_clip(self):
        self.assertEqual(len(self.check("The new forklift is here already. Before you use it, come and see me first, "
                                        "I will show you how to drive it safely, okay?")), 1)

    def test_chinese(self):
        self.assertGreaterEqual(len(self.check(ZH)), 2)

    def test_no_punctuation(self):
        self.check("word " * 90)
        self.check("字" * 120)

    def test_decimals_and_empty(self):
        self.assertEqual(len(self.check("It costs 3.5 dollars.")), 1)
        self.assertEqual(split_script("  "), [("", 5.0)])


if __name__ == "__main__":
    unittest.main()
