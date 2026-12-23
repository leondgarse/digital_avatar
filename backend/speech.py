"""Does a clip say its script? Hears it with a local speech recogniser (CPU, so no GPU memory and no voice leaves this
server), compares the words, and cuts words added after the script's end. Added, repeated and missing words count;
a word merely heard a little differently ("spills", "Mila" for "me lah") does not."""
from __future__ import annotations

import difflib
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.environ.get("ASR_MODEL_DIR", "/mnt/raid10/gwwang/models/Qwen3-ASR-1.7B-hf"))
THREADS = int(os.environ.get("ASR_THREADS", "16"))
RETRIES = int(os.environ.get("SPEECH_RETRIES", "2"))   # renders again when the words are wrong
RATE = 16000
# Not worth a new render: articles, and particles the recogniser drops or spells its own way.
MINOR = {"a", "an", "the", "lah", "la", "leh", "lor", "ah", "eh", "uh", "um", "hor", "meh", "啊", "吧", "呢", "嘛", "啦", "哦", "呀", "嗯"}
_CJK = r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]"
_lock = threading.Lock()
_model = None


@dataclass
class Check:
    path: Path
    heard: str = ""
    faults: list[str] = field(default_factory=list)
    checked: bool = True
    cut: float = 0.0   # seconds of added speech cut off the end


def available() -> bool:
    return (MODEL_DIR / "config.json").is_file()


def words(text: str) -> list[str]:
    text = re.sub(r"['’`]", "", text.lower())
    return re.findall(rf"{_CJK}|[^\W_\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", text)


def compare(script: str, heard: str) -> tuple[list[str], bool]:
    """(what differs, whether the only fault is words added after the end)."""
    a, b = words(script), words(heard)
    faults, kinds = [], []
    sep = "" if re.search(_CJK, script) else " "
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        gone, new = a[i1:i2], b[j1:j2]
        if op == "equal" or not (set(gone) | set(new)) - MINOR:
            continue
        if op == "replace":
            x, y = "".join(gone), "".join(new)
            if re.search(r"\d", x + y) or difflib.SequenceMatcher(None, x, y).ratio() >= 0.5:
                continue   # a number written another way, or the same word heard differently
            if len(gone) == len(new) == 1 and re.fullmatch(_CJK, x):
                continue   # one character for another: mostly a homophone
            faults.append(f'"{sep.join(gone)}" became "{sep.join(new)}"')
        elif op == "insert":
            faults.append(f'added "{sep.join(new)}"')
        else:
            faults.append(f'left out "{sep.join(gone)}"')
        kinds.append(op == "insert" and i1 == len(a))
    return faults, kinds == [True]


def samples(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def hear(audio: np.ndarray, language: str | None = None) -> tuple[str, str]:
    """(text, language heard)."""
    global _model
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    with _lock:
        if _model is None:
            torch.set_num_threads(THREADS)
            # bfloat16 is twice as fast here but smoothed over a stammer ("and and the video is ready, is ready")
            _model = (AutoProcessor.from_pretrained(MODEL_DIR),
                      AutoModelForMultimodalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).eval())
        proc, model = _model
        inputs = proc.apply_transcription_request(audio=audio, language=language).to("cpu", model.dtype)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=300, do_sample=False)
        got = proc.decode(out[:, inputs["input_ids"].shape[1]:], return_format="parsed")[0]
    if not isinstance(got, dict):   # nothing it could parse, as for silence
        return "", ""
    return (got.get("transcription") or "").strip(), got.get("language") or ""


def pauses(audio: np.ndarray, shortest: float = 0.1) -> list[float]:
    """The middle of each quiet stretch between sounds, in seconds."""
    hop = RATE // 50
    if len(audio) < hop * 10:
        return []
    db = 20 * np.log10(np.sqrt((audio[:len(audio) // hop * hop].reshape(-1, hop) ** 2).mean(1)) + 1e-7)
    quiet = db < np.percentile(db, 95) - 22
    out, i = [], 0
    while i < len(quiet):
        j = i
        while j < len(quiet) and quiet[j]:
            j += 1
        if (j - i) * 0.02 >= shortest and i and j < len(quiet):
            out.append((i + j) * 0.01)
        i = max(j, i + 1)
    return out


def one_word(script: str, heard: str) -> tuple[int, int] | None:
    """(place in the script, place in what was heard) when the only fault is one word that became another."""
    a, b = words(script), words(heard)
    found = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal" and compare(" ".join(a[i1:i2]), " ".join(b[j1:j2]))[0]:
            found.append((i1, j1) if op == "replace" and i2 - i1 == j2 - j1 == 1 else None)
    return found[0] if len(found) == 1 else None


def said_after_all(audio: np.ndarray, script: str, heard: str, lang: str | None) -> bool:
    """Hear the stretch around one doubtful word by itself: is the script's word there, next to one of its own neighbours?
    What the recogniser hears depends on where the sound is cut, so a few cuts are tried."""
    at = one_word(script, heard)
    if at is None:
        return False
    a, total = words(script), len(audio) / RATE
    near = (at[1] + 0.5) / len(words(heard)) * total   # a guess from the word count, so leave room on both sides
    stops = pauses(audio)
    pairs = [a[k:k + 2] for k in (at[0] - 1, at[0]) if k >= 0 and k + 2 <= len(a)]
    tried = set()
    for before, after in ((2.5, 0.8), (1.2, 0.8), (2.5, 2.5)):
        t0 = max([p for p in stops if p <= near - before], default=0.0)
        t1 = min([p for p in stops if p >= near + after], default=total)
        if (t0, t1) in tried or t1 - t0 > 0.9 * total:   # the whole clip again would only give the same answer
            continue
        tried.add((t0, t1))
        got = words(hear(audio[int(t0 * RATE):int(t1 * RATE)], lang)[0])
        if any(got[k:k + 2] in pairs for k in range(len(got))):
            return True
    return False


def check(path: Path, script: str) -> Check:
    """Hear a clip and compare. An added ending is cut into <name>_cut.mp4, only where what is left says the script."""
    if not words(script):
        return Check(path, checked=False)
    audio = samples(path)
    chinese = len(re.findall(r"[\u4e00-\u9fff]", script)) >= 0.3 * len(words(script)) and not re.search(r"[\u3040-\u30ff]", script)
    lang = "zh" if chinese else None
    heard, spoken = hear(audio, lang)
    faults, tail = compare(script, heard)
    if faults and not chinese and script.isascii() and spoken != "English":   # accented English taken for another language
        again, _ = hear(audio, "en")
        f2, t2 = compare(script, again)
        if len(f2) < len(faults):
            heard, faults, tail, lang = again, f2, t2, "en"
    said = difflib.SequenceMatcher(None, words(script), words(heard), autojunk=False).ratio()
    if said < 0.4 and words(heard):   # likely a language it does not know: no reason to render again
        return Check(path, heard, [], checked=False)
    if tail:
        for t in [p for p in reversed(pauses(audio)) if p > 0.4 * len(audio) / RATE][:4]:
            text, _ = hear(audio[:int(t * RATE)], lang)
            left, _ = compare(script, text)
            if not left:
                frames = max(24, int(t * 24))
                out = path.with_name(path.stem + "_cut.mp4")
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-t", f"{frames / 24:.4f}",
                                "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                                "-movflags", "+faststart", str(out)], check=True)
                return Check(out, text, cut=round(len(audio) / RATE - frames / 24, 2))
    if len(faults) == 1 and said_after_all(audio, script, heard, lang):
        return Check(path, heard)
    return Check(path, heard, faults)


def check_safely(path: Path, script: str) -> Check:
    """A broken check must not lose a finished render."""
    if not available():
        return Check(path, checked=False)
    try:
        return check(path, script)
    except Exception as e:
        print(f"speech check failed on {path.name}: {e!r}", flush=True)
        return Check(path, checked=False)


def summary(checks: list[Check]) -> str:
    """One line for the video's card."""
    if not checks or not all(c.checked for c in checks):
        return "Speech not checked"
    faults = [f for c in checks for f in c.faults]
    if faults:
        return "Speech differs from the script: " + "; ".join(faults[:4])
    return "Speech matches the script" + (" (an added ending was cut)" if any(c.cut for c in checks) else "")
