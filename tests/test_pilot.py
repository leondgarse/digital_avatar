"""The studio as a customer's pilot: who gets in, consent, content checks, limits, and what it tells. Runs in a process
of its own data folder; the renderer and the outside check are replaced."""
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("AVATAR_DATA_DIR", tempfile.mkdtemp())
from fastapi.testclient import TestClient   # noqa: E402
from PIL import Image   # noqa: E402

from backend import app, comfyui, director, pilot, screening, storage   # noqa: E402
from backend.config import DATA_DIR   # noqa: E402

ME = {"X-Sv-User": "zz-test", "X-Sv-Role": "customer"}


def png():
    b = io.BytesIO()
    Image.new("RGB", (64, 64), "teal").save(b, "PNG")
    return b.getvalue()


class Pilot(unittest.TestCase):
    def setUp(self):
        t = Path(tempfile.mkdtemp())
        for p in (mock.patch.object(pilot, "ON", True), mock.patch.object(screening, "score", side_effect=lambda ims: [self.score] * len(ims)),
                  mock.patch.object(screening, "words"), mock.patch.object(app._job_queue, "put"),
                  mock.patch.object(comfyui, "COMFYUI_INPUT_DIR", t / "in"), mock.patch.object(comfyui, "COMFYUI_OUTPUT_DIR", t / "out")):
            p.start()
            self.addCleanup(p.stop)
        self.t, self.score = t, 0.01
        for j in storage.list_jobs():
            storage.delete_job(j.id)
        (DATA_DIR / "events.jsonl").unlink(missing_ok=True)
        self.c = TestClient(app.app, headers=ME)

    def avatar(self, consent="invented"):
        return self.c.post("/api/avatars", data={"name": "T", "consent": consent})

    def with_photo(self):
        a = self.avatar().json()["id"]
        r = self.c.post(f"/api/avatars/{a}/assets", data={"kind": "image"}, files={"file": ("a.png", png())})
        self.assertEqual(r.status_code, 200, r.text)
        return a, r.json()["asset"]

    def test_only_through_the_gateway(self):
        for h in ({"X-Sv-User": ""}, {"X-Sv-Role": "guest"}, {"X-Sv-User": "a b"}):
            for path in ("/", "/api/avatars", "/api/media/x"):
                self.assertEqual(self.c.get(path, headers=h).status_code, 403)

    def test_consent_first(self):
        self.assertEqual(self.avatar("").status_code, 400)
        self.assertEqual(self.avatar("yes").status_code, 400)
        said = self.avatar("permission").json()["consent"]
        self.assertEqual((said["by"], said["kind"]), ("zz-test", "permission"))
        old = storage.create_avatar("no consent")
        r = self.c.post(f"/api/avatars/{old.id}/assets", data={"kind": "image"}, files={"file": ("a.png", png())})
        self.assertEqual(r.status_code, 400)

    def test_bad_picture_is_not_kept(self):
        self.score = 0.99
        a = self.avatar().json()["id"]
        r = self.c.post(f"/api/avatars/{a}/assets", data={"kind": "image"}, files={"file": ("a.png", png())})
        self.assertEqual(r.status_code, 400)
        self.assertEqual([p.name for p in (DATA_DIR / "avatars" / a).iterdir()], ["avatar.json"])

    def test_unreadable_file_names_no_path(self):
        a = self.avatar().json()["id"]
        r = self.c.post(f"/api/avatars/{a}/assets", data={"kind": "audio"}, files={"file": ("a.mp3", b"nonsense")})
        self.assertEqual(r.status_code, 400)
        self.assertNotIn(str(DATA_DIR), r.text)

    def test_script_checked_before_a_job(self):
        a, _ = self.with_photo()
        for exc, code in ((screening.Refused("no"), 400), (screening.Unavailable("down"), 503)):
            with mock.patch.object(screening, "words", side_effect=exc):
                self.assertEqual(self.c.post("/api/generate", json={"avatar_id": a, "script": "Hi"}).status_code, code)
        self.assertEqual(self.c.get("/api/jobs").json(), [])

    def test_request_is_kept_to_our_own_gpu(self):
        a, _ = self.with_photo()
        r = self.c.post("/api/generate", json={"avatar_id": a, "script": "Hi", "engine": "minimax", "custom_prompt": "x", "use_gemini": False})
        self.assertEqual(r.status_code, 200, r.text)
        req = app._job_queue.put.call_args[0][0][1]
        self.assertEqual((req.engine, req.custom_prompt, req.use_gemini, req.check_speech), ("local", None, True, True))
        self.assertEqual(r.json()["model"], "MiniMax H3")
        self.assertNotIn("chunks", r.json())

    def test_limits(self):
        a, _ = self.with_photo()
        go = lambda s="Hi": self.c.post("/api/generate", json={"avatar_id": a, "script": s})
        self.assertEqual(go("").status_code, 400)
        self.assertEqual(go("x" * 1201).status_code, 400)
        with mock.patch.object(pilot, "WAITING", 1):
            job = go().json()
            self.assertEqual(go().status_code, 429)
        self.assertEqual(self.c.post(f"/api/jobs/{job['id']}/delete").status_code, 200)
        with mock.patch.object(pilot, "PER_DAY", 1):   # deleting does not give it back
            self.assertEqual(go().status_code, 429)

    def test_media_serves_only_media(self):
        a, asset = self.with_photo()
        self.assertEqual(self.c.get(f"/api/media/{asset['rel_path']}").status_code, 200)
        for p in (f"avatars/{a}/avatar.json", "events.jsonl", "../backend/app.py", "%2e%2e/backend/app.py"):
            self.assertEqual(self.c.get(f"/api/media/{p}").status_code, 404)

    def test_deleting_removes_the_renderers_copies(self):
        a, _ = self.with_photo()
        d = self.t / "in" / "digital_avatar" / a
        d.mkdir(parents=True)
        (d / "x.png").write_text("x")
        self.assertEqual(self.c.post(f"/api/avatars/{a}/delete").status_code, 200)
        self.assertFalse(d.exists())
        self.assertEqual(self.c.post("/api/avatars/../delete").status_code, 404)
        self.assertFalse(storage.delete_avatar(".."))

    def test_no_deleting_while_it_renders(self):
        a, _ = self.with_photo()
        job = storage.get_job(self.c.post("/api/generate", json={"avatar_id": a, "script": "Hi"}).json()["id"])
        self.assertEqual(self.c.post(f"/api/avatars/{a}/delete").status_code, 409)
        job.status = "running"
        storage.save_job(job)
        self.assertEqual(self.c.post(f"/api/jobs/{job.id}/delete").status_code, 409)

    def test_planner_gets_no_picture(self):
        a, _ = self.with_photo()
        av = storage.update_avatar(a, description="private note")
        with mock.patch.object(director, "get_gemini_api_key", return_value="k"), mock.patch.object(director.requests, "post", side_effect=OSError) as post:
            director.plan_generation(av, "Hi there.", "an office", share_picture=False)
        sent = json.dumps(post.call_args.kwargs["json"])
        self.assertNotIn("inlineData", sent)
        self.assertNotIn("private note", sent)

    def test_page_and_messages_in_plain_words(self):
        page = self.c.get("/").text
        for word in ("ComfyUI", "Gemini", "LoRA", "GPU", "input-engine", 'src="/', 'href="/'):
            self.assertNotIn(word, page)
        self.assertIn("consent-step", page)
        self.assertIn('class="topbar"', page)   # the site's banner and theme
        self.assertIn('class="studio-pilot"', page)
        self.assertEqual(pilot.message("Chunk 1/2, take 2: Denoising step 3/4..."), "Clip 1 of 2, try 2: Making the picture and the voice")
        self.assertEqual(pilot.message("Current GPU only has 3 GB free; switching ComfyUI"), "Getting ready")
        with mock.patch.object(pilot, "ON", False):
            page = self.c.get("/").text
            self.assertNotIn("consent-step", page)
            self.assertNotIn("../../assets", page)


class Words(unittest.TestCase):
    def ask(self, answer):
        r = mock.Mock(json=lambda: answer, raise_for_status=lambda: None)
        with mock.patch.object(screening, "get_gemini_api_key", return_value="k"), mock.patch.object(screening.requests, "post", return_value=r):
            screening.words("Hi")

    def said(self, text):
        return {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    def test_only_a_clear_yes_passes(self):
        self.ask(self.said('{"ok": true, "why": ""}'))
        for bad in (self.said('{"ok": false, "why": "x"}'), self.said('{"ok": "yes"}'), {"promptFeedback": {"blockReason": "SAFETY"}}):
            self.assertRaises(screening.Refused, self.ask, bad)
        for broken in ({}, self.said("no json"), self.said("{}")):
            self.assertRaises(screening.Unavailable, self.ask, broken)


if __name__ == "__main__":
    unittest.main()
