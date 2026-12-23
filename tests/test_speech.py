"""The speech check: what the recogniser heard on 22 Dec, and the render loop with a stand-in renderer."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("AVATAR_DATA_DIR", tempfile.mkdtemp())
from backend import speech   # noqa: E402

STUDIO = ("Good morning everyone. Today I will show you our new avatar studio. You upload one photo and a short voice clip, "
          "type your script, and the video is ready in a few minutes.")
HOUSE = ("Hi everyone, welcome to your first day at the warehouse. Before you go in, put on your safety shoes and your vest "
         "first, okay? If you see anything spill on the floor, don't just walk past, tell your supervisor straight away. "
         "Any questions, just ask me lah.")


class Compare(unittest.TestCase):
    def test_right(self):
        for script, heard in ((STUDIO, STUDIO.replace("script, and", "script. And")),
                              (HOUSE, HOUSE.replace("me lah", "Mila").replace("spill ", "spills ")),
                              ("Meet at 3 pm.", "Meet at three p.m."), ("写好脚本，几分钟就能生成。", "写好脚本几分钟就能生成"),
                              ("Use the Wi-Fi.", "Use the wifi")):
            self.assertEqual(speech.compare(script, heard), ([], False), heard)

    def test_wrong(self):
        f, tail = speech.compare(STUDIO, STUDIO + " It is so much changes here.")
        self.assertEqual((f, tail), (['added "it is so much changes here"'], True))
        for script, heard in ((STUDIO, STUDIO.replace("You upload", "Extremely spacious. Giant creators of opportunities. You upload")),
                              (STUDIO, STUDIO.replace("and the video is ready", "and and the video is ready, is ready")),
                              (HOUSE, HOUSE.replace("spill on the floor, don't just walk past", "spilled on the pass")),
                              ("The new forklift is here.", "Hey, the new forklift is here."), (STUDIO, "")):
            f, tail = speech.compare(script, heard)
            self.assertTrue(f, heard)
            self.assertFalse(tail, heard)


class OneWord(unittest.TestCase):
    def test_only_a_single_changed_word(self):
        self.assertEqual(speech.one_word(STUDIO, STUDIO.replace("voice clip", "voice excerpt")), (20, 20))
        for heard in (STUDIO, STUDIO + " Bye.", STUDIO.replace("clip", "excerpt").replace("photo", "dinner"),
                      STUDIO.replace("voice clip", "excerpt of it")):
            self.assertIsNone(speech.one_word(STUDIO, heard), heard)

    def test_second_hearing(self):
        import numpy as np
        heard = STUDIO.replace("voice clip", "voice excerpt")
        for again, right in (("and a short voice clip, type your script,", True), ("a short voice clip.", True), ("a short voice excerpt, type", False),
                             ("", False), ("a clip", False)):
            with mock.patch.object(speech, "pauses", return_value=[4.0, 8.0]), \
                    mock.patch.object(speech, "hear", return_value=(again, "English")):
                self.assertIs(speech.said_after_all(np.zeros(speech.RATE * 11), STUDIO, heard, None), right, again)


class Takes(unittest.TestCase):
    def run_job(self, results):
        from fastapi import Request
        from backend import app, storage
        from backend.models import AvatarAsset, GenerateRequest
        av = storage.create_avatar(name="t", description="")
        av.images = [AvatarAsset(id="p", kind="image", filename="p", original_name="p", rel_path="p")]
        storage.save_avatar(av)
        seeds, checks = [], iter(results)

        def render(wf, on_progress):
            seeds.append(wf["1"]["inputs"]["noise_seed"])
            return "id", Path(f"/take{len(seeds)}.mp4")
        with mock.patch.object(app._job_queue, "put") as put, mock.patch.object(app, "wait_for_gpu"), \
                mock.patch.object(app, "build_ref2va_workflow", side_effect=lambda **k: {"1": {"inputs": {"noise_seed": 7}}}), \
                mock.patch.object(app, "run_comfy_prompt", side_effect=render), mock.patch.object(app, "extract_thumbnail"), \
                mock.patch.object(app, "stitch_and_finalize", return_value={"duration": 4}) as stitch, \
                mock.patch.object(speech, "available", return_value=True), \
                mock.patch.object(speech, "check_safely", side_effect=lambda p, s: speech.Check(p, "x", *next(checks))):
            j = app.api_generate(GenerateRequest(avatar_id=av.id, script="Hello there.", use_gemini=False), Request({"type": "http", "headers": []}))
            app._execute_job(*put.call_args[0][0])
        return storage.get_job(j["id"]), seeds, stitch.call_args.kwargs["chunk_paths"][0].name

    def test_good_first(self):
        job, seeds, used = self.run_job([([],)])
        self.assertEqual((len(seeds), used, job.speech), (1, "take1.mp4", "Speech matches the script"))

    def test_second_take(self):
        job, seeds, used = self.run_job([(['added "x"'],), ([],)])
        self.assertEqual((len(set(seeds)), used, job.chunks[0].takes), (2, "take2.mp4", 2))

    def test_best_of_three_and_a_broken_check(self):
        job, seeds, used = self.run_job([(["a", "b"],), ([], False), (["c"],)])
        self.assertEqual((len(seeds), used), (3, "take3.mp4"))
        self.assertIn("differs", job.speech)


if __name__ == "__main__":
    unittest.main()
