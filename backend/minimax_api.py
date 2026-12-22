"""MiniMax H3 through its paid API: one take of 4 to 15 s, no GPU of ours. The avatar's photo and voice are sent to
MiniMax, so it runs only when the user picks it. The studio has no accounts, so a daily limit caps the spending."""
from __future__ import annotations

import base64
import json
import math
import mimetypes
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .config import DATA_DIR
from .director import CJK_PER_SEC, WORDS_PER_SEC, _mood_directive, _speech_seconds
from .models import Avatar

API = "https://api.minimax.io/v2"
KEY_FILE = Path(os.environ.get("MINIMAX_KEY_FILE", str(Path.home() / ".config/digital_avatar/minimax_key")))
MODEL_NAME = "MiniMax H3 (paid API)"
USD_PER_SEC = 0.08   # 768P
MIN_SEC, MAX_SEC = 4, 15
DAILY_SEC = int(os.environ.get("MINIMAX_DAILY_SEC", "150"))   # 150 s = $12 a day
PACE = 1.1   # it speaks about 10% faster than our own render (45 words in 15 s, every one said)
RATIOS = {"16:9": "16:9", "16:9_hd": "16:9", "9:16": "9:16", "9:16_hd": "9:16", "1:1": "1:1"}
_lock = threading.Lock()


def api_key() -> str:
    key = os.environ.get("MINIMAX_API_KEY", "").strip()
    if not key and KEY_FILE.is_file():
        key = KEY_FILE.read_text().strip()
    return key


def clip_seconds(script: str, requested: float | None = None) -> int:
    """Whole seconds for the script; ValueError when it does not fit one take."""
    need = _speech_seconds(script) / PACE
    if need > MAX_SEC + 0.5:
        raise ValueError(f"MiniMax makes one take of up to {MAX_SEC} s: about {int(MAX_SEC * WORDS_PER_SEC * PACE)} English "
                         f"words or {int(MAX_SEC * CJK_PER_SEC * PACE)} Chinese characters. Shorten the script or use our GPU.")
    return max(MIN_SEC, min(MAX_SEC, math.ceil(max(need, requested or 0))))


def _ledger() -> tuple[Path, dict]:
    p = DATA_DIR / "minimax_usage.json"
    try:
        return p, json.loads(p.read_text())
    except (OSError, ValueError):
        return p, {}


def book(seconds: int) -> None:
    """Count seconds against today's limit (UTC day); a negative number gives them back. ValueError over the limit."""
    with _lock:
        p, d = _ledger()
        day = datetime.now(timezone.utc).date().isoformat()
        used = d.get(day, 0) + seconds
        if seconds > 0 and used > DAILY_SEC:
            raise ValueError(f"Today's MiniMax limit is reached ({d.get(day, 0)} of {DAILY_SEC} s used). Use our GPU, or try tomorrow.")
        d[day] = max(0, used)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(p)


def build_request(avatar: Avatar, script: str, direction: str, mood: str, aspect_ratio: str, seconds: int) -> dict:
    refs = [("image", "reference_image", a) for a in avatar.images[:3]]
    if not refs:
        refs = [("video", "reference_video", a) for a in avatar.videos[:1]]
    who = "reference image 1" if avatar.images else "reference video 1"
    text = (f"The character in {who} speaks to the camera from start to finish, with accurate lip-sync, keeping the same "
            f"face and art style. {_mood_directive(mood).replace('<Picture 1>', who)} ")
    if direction.strip():
        text += f"Scene and manner: {direction.strip().rstrip('.')}. "
    if avatar.audios:
        refs.append(("audio", "reference_audio", avatar.audios[0]))
        text += "Voice, timbre and accent follow reference audio 1. "
    shape = {"9:16": "tall", "1:1": "square"}.get(RATIOS.get(aspect_ratio, "16:9"), "wide")
    text += f"The scene fills the whole {shape} frame from edge to edge, with no black bars or borders. "
    text += "Locked tripod camera, one continuous shot, no text, no subtitles, no music. "
    text += f'The character says exactly this, once, and nothing else: "{script.strip()}"' if script.strip() else "Nobody speaks."
    content = [{"type": "text", "text": text}]
    for kind, role, asset in refs:
        path = DATA_DIR / asset.rel_path
        mime = mimetypes.guess_type(path.name)[0] or {"image": "image/png", "video": "video/mp4", "audio": "audio/wav"}[kind]
        mime = "audio/wav" if mime == "audio/x-wav" else mime
        data = base64.b64encode(path.read_bytes()).decode()
        content.append({"type": f"{kind}_url", f"{kind}_url": {"url": f"data:{mime};base64,{data}"}, "role": role})
    return {"model": "MiniMax-H3", "content": content, "resolution": "768P", "duration": seconds,
            "ratio": RATIOS.get(aspect_ratio, "16:9")}


def _call(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(API + path, json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {api_key()}"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            msg = json.load(e)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            msg = e.reason
        if e.code == 402:
            msg = "the MiniMax account has no money left; top up its pay-as-you-go balance"
        raise RuntimeError(f"MiniMax: {msg}") from None


def start(body: dict) -> str:
    d = _call("/video_generation", body)
    if not d.get("task_id"):
        raise RuntimeError(f"MiniMax gave no task: {str(d)[:200]}")
    return d["task_id"]


def wait(task_id: str, out: Path, on_status: Callable[[float], None], limit: float = 1800) -> None:
    """Poll until the video is there, then save it. on_status gets the seconds waited."""
    t0, misses = time.monotonic(), 0
    while time.monotonic() - t0 < limit:
        time.sleep(5)
        try:
            task = _call(f"/query/video_generation/{task_id}").get("task") or {}
            misses = 0
        except (OSError, RuntimeError):   # a dropped poll must not lose a paid video
            misses += 1
            if misses > 10:
                raise
            continue
        if task.get("status") == "succeeded":
            with urllib.request.urlopen(task["content"]["url"], timeout=300) as r:
                out.write_bytes(r.read())
            return
        if task.get("status") not in ("queued", "running", "processing", None):
            raise RuntimeError(f"MiniMax: {task.get('status')} {str(task.get('error') or '')[:200]}".strip())
        on_status(time.monotonic() - t0)
    raise RuntimeError(f"MiniMax took over {int(limit / 60)} minutes (task {task_id})")
