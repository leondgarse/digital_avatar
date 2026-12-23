"""The studio as a customer's pilot (STUDIO_PILOT=1): opened only through case-demos' gateway, which signs people in and
names them in X-Sv-User and X-Sv-Role. Own data folder, consent before an upload, content checks, daily limits, no paid
API, no picture sent to the planner, and answers without prompts, paths or how it is run."""
from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timezone

from fastapi import HTTPException, Request

from .config import DATA_DIR
from .models import Consent, GenerationJob

ON = os.environ.get("STUDIO_PILOT", "") == "1"
ROLES = {"admin", "member", "customer"}
MAX_SCRIPT = int(os.environ.get("PILOT_MAX_SCRIPT", "1200"))   # characters, about 75 s of speech
PER_DAY = int(os.environ.get("PILOT_VIDEOS_PER_DAY", "40"))
WAITING = int(os.environ.get("PILOT_MAX_WAITING", "5"))
MAX_UPLOAD = int(os.environ.get("PILOT_MAX_UPLOAD_MB", "100")) * 1024 * 1024
MODEL = "MiniMax H3"
CONSENT = {
    "me": "This is me, and I agree to my face and voice being used here.",
    "permission": "This is someone else aged 18 or over, who has agreed to their face and voice being used here.",
    "invented": "This is not a real person: a mascot, a drawing, or a face and voice made with AI.",
}
ACTIVE = ("queued", "planning", "running", "stitching")
_lock = threading.Lock()


def who(request: Request) -> str:
    return request.headers.get("x-sv-user", "") if ON else ""


def allowed(request: Request) -> bool:
    return bool(re.fullmatch(r"[\w.@-]{1,80}", request.headers.get("x-sv-user", ""))) and request.headers.get("x-sv-role") in ROLES


def note(user: str, did: str, **more) -> None:
    """The log of who did what, kept with the data (no scripts in it)."""
    row = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "who": user, "did": did, **more}
    with _lock, (DATA_DIR / "events.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def made_today() -> int:
    """From the log, so that deleting a video does not give it back."""
    f, day = DATA_DIR / "events.jsonl", datetime.now(timezone.utc).date().isoformat()
    if not f.is_file():
        return 0
    return sum('"did": "generate"' in line and f'"at": "{day}' in line for line in f.read_text(encoding="utf-8").splitlines())


def consent(kind: str, user: str) -> Consent:
    if kind not in CONSENT:
        raise HTTPException(400, "First say whose face and voice this is, and that they agreed")
    return Consent(kind=kind, text=CONSENT[kind], by=user, at=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def check_request(script: str, jobs: list[GenerationJob]) -> None:
    if not script.strip():
        raise HTTPException(400, "Write a script first")
    if len(script) > MAX_SCRIPT:
        raise HTTPException(400, f"The script is too long: at most {MAX_SCRIPT} characters (about 75 seconds)")
    if sum(j.status in ACTIVE for j in jobs) >= WAITING:
        raise HTTPException(429, f"{WAITING} videos are already waiting; please try again when one is done")
    if made_today() >= PER_DAY:
        raise HTTPException(429, f"The limit of {PER_DAY} videos a day is reached")


PLAIN = [   # the renderer's messages in words for a customer; the first that matches
    (r"waiting for a free", "Waiting for a free machine"),
    (r"waiting for another", None),
    (r"check.*speech|speech.*check", "Checking the words against the script"),
    (r"denoising|generating", "Making the picture and the voice"),
    (r"decoding|muxing|saving|finaliz", "Putting the video together"),
    (r"directing", "Planning the video"),
    (r"^(queued|completed)$", None),
]


def message(text: str) -> str:
    m = re.match(r"Chunk (\d+)/(\d+)(?:, take (\d+))?: (.*)", text)
    head = ""
    if m:
        head = f"Clip {m[1]} of {m[2]}" + (f", try {m[3]}" if m[3] else "") + ": "
        text = m[4]
    for pattern, plain in PLAIN:
        if re.search(pattern, text, re.I):
            return head + (plain or text)
    return head + "Getting ready"


FAILED = "The video could not be made. Please try again; if it happens twice, tell us."


def job_view(job: GenerationJob) -> dict:
    out = job.model_dump(include={"id", "avatar_id", "avatar_name", "title", "script", "direction", "aspect_ratio", "width", "height",
                                  "status", "progress", "output_video", "thumbnail", "duration", "speech", "by", "created_at", "updated_at"})
    out["model"] = MODEL
    out["message"] = message(job.message)
    out["error"] = None
    if job.status == "failed":
        told = (job.error or "").replace("No GPU was free", "No machine was free")
        out["error"] = out["message"] = told if told.startswith(("No machine", "The finished video", "The picture check")) else FAILED
    return out

