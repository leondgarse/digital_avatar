from __future__ import annotations

import base64
import io
import json
import math
import re
from pathlib import Path
from typing import Optional

import requests
from PIL import Image

from .config import DATA_DIR, GEMINI_MODEL, get_gemini_api_key
from .models import Avatar, ChunkPlan, EnhancePromptResponse


def describe_avatar_tags(avatar: Avatar) -> dict:
    """Compute exact 1-based <Picture i> / <Video k> / <Audio j> tags matching MiniMaxH3ReferenceToVideo."""
    picture_tags = [f"<Picture {i + 1}>" for i in range(len(avatar.images))]
    video_tags = []
    video_audio_tags = []
    audio_ordinal = 0

    for k, vid in enumerate(avatar.videos):
        vtag = f"<Video {k + 1}>"
        video_tags.append(vtag)
        if vid.has_audio:
            audio_ordinal += 1
            video_audio_tags.append((vtag, f"<Audio {audio_ordinal}>"))

    standalone_audio_tags = []
    for _ in avatar.audios:
        audio_ordinal += 1
        standalone_audio_tags.append(f"<Audio {audio_ordinal}>")

    # Prefer standalone voice clip for voice cloning if provided; otherwise fall back to video audio
    primary_voice_tag = (
        standalone_audio_tags[0]
        if standalone_audio_tags
        else (video_audio_tags[0][1] if video_audio_tags else None)
    )
    primary_visual_tags = picture_tags + video_tags

    parts = []
    if picture_tags:
        parts.append(f"Photos: {', '.join(picture_tags)}")
    if video_tags:
        parts.append(f"Videos: {', '.join(video_tags)}")
    if standalone_audio_tags:
        parts.append(f"Voice clips: {', '.join(standalone_audio_tags)}")
    elif video_audio_tags:
        parts.append(f"Video voice: {', '.join(a for _, a in video_audio_tags)}")

    return {
        "picture_tags": picture_tags,
        "video_tags": video_tags,
        "video_audio_tags": video_audio_tags,
        "standalone_audio_tags": standalone_audio_tags,
        "primary_voice_tag": primary_voice_tag,
        "primary_visual_tags": primary_visual_tags,
        "summary": " | ".join(parts) if parts else "No avatar references uploaded yet",
    }


def estimate_speech_seconds(script: str) -> float:
    text = script.strip()
    if not text:
        return 5.0
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", text))
    non_cjk = re.sub(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", " ", text)
    words = len([w for w in non_cjk.split() if w.strip()])
    est = (cjk_chars / 3.8) + (words / 2.4) + 1.0
    return max(5.0, round(est, 1))


def split_script_fallback(script: str, max_chunk_sec: float = 9.0) -> list[tuple[str, float]]:
    text = script.strip()
    if not text:
        return [("", 5.0)]
    total = estimate_speech_seconds(text)
    if total <= max_chunk_sec:
        return [(text, min(10.0, max(5.0, math.ceil(total))))]

    # Split on sentence boundaries (English & CJK)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?。！？\n])\s*", text) if s.strip()]
    if len(sentences) <= 1:
        # Hard split by clauses/words if a single giant sentence
        sentences = [s.strip() for s in re.split(r"(?<=[,;，；])\s*", text) if s.strip()]

    chunks: list[tuple[str, float]] = []
    buf = ""
    for sent in sentences:
        candidate = f"{buf} {sent}".strip() if buf else sent
        if buf and estimate_speech_seconds(candidate) > max_chunk_sec:
            chunks.append((buf, min(10.0, max(5.0, math.ceil(estimate_speech_seconds(buf))))))
            buf = sent
        else:
            buf = candidate
    if buf:
        chunks.append((buf, min(10.0, max(5.0, math.ceil(estimate_speech_seconds(buf))))))
    return chunks


MOOD_PRESETS = {
    "auto": "Match the exact natural facial expression, demeanor, and emotional tone visible in <Picture 1> and the user's direction, and keep it 100% consistent across every clip (never switch between serious and smiling).",
    "serious": "Serious, stern, focused, and composed facial expression throughout every clip—NO smiling, NO grinning, steady intense gaze.",
    "calm": "Calm, poised, authoritative, and neutral-confident facial expression throughout every clip—steady composed demeanor, no sudden mood shifts.",
    "friendly": "Warm, approachable, gently smiling facial expression throughout every clip—consistent friendly demeanor from start to finish.",
    "energetic": "Lively, enthusiastic, animated facial expression throughout every clip—consistent high-energy presenter demeanor from start to finish.",
}


def _mood_directive(mood: str) -> str:
    return MOOD_PRESETS.get((mood or "auto").strip().lower(), MOOD_PRESETS["auto"])


NO_TEXT_RULE = (
    "Static locked tripod camera, no zoom, no pan, no cuts. "
    "Clean full-bleed frame with empty lower third; no text, no subtitles, no logos, no watermarks."
)


def _ensure_no_text_rule(prompt: str) -> str:
    if "no subtitles, no logos, no watermarks" in prompt.lower():
        return prompt
    return prompt.rstrip() + "\n\n" + NO_TEXT_RULE


def _build_deterministic_prompt(
    avatar: Avatar,
    tags: dict,
    script: str,
    direction: str,
    chunk_idx: int = 0,
    total_chunks: int = 1,
) -> str:
    vis_ref = ", ".join(tags["primary_visual_tags"]) if tags["primary_visual_tags"] else "the subject"
    voice_ref = tags["primary_voice_tag"]

    lines = [
        f"Match the exact art style, appearance, and character identity shown in {vis_ref}. "
        f"Keep the character likeness, framing, lighting, and background completely consistent throughout."
    ]
    if direction.strip():
        lines.append(f"Direction & Scene: {direction.strip()}")
    else:
        lines.append(
            "Direction & Scene: Medium close-up facing the camera at eye level, soft natural lighting, "
            "clean shallow-depth-of-field background, natural eye contact and expressive delivery."
        )

    if total_chunks > 1:
        if chunk_idx == 0:
            lines.append(
                f"Continuity (Part 1 of {total_chunks}): This is the opening segment of a continuous speech that continues directly into the next clip. "
                "Maintain a steady locked camera and consistent pose; do NOT wave goodbye, pause awkwardly, or fade out at the end."
            )
        elif chunk_idx < total_chunks - 1:
            lines.append(
                f"Continuity (Part {chunk_idx + 1} of {total_chunks}): Direct mid-speech continuation from the previous clip, continuing directly into the next clip. "
                "Keep the exact same locked camera, background, lighting, and posture; start speaking immediately without resetting pose and end mid-flow."
            )
        else:
            lines.append(
                f"Continuity (Part {chunk_idx + 1} of {total_chunks}, final): Direct continuation from the previous clip. "
                "Keep the exact same locked camera, background, lighting, and posture; start speaking immediately and conclude naturally with a warm closing expression."
            )

    if script.strip():
        if voice_ref:
            lines.append(
                f"Audio & Dialogue: Speaking clearly in the exact voice timbre, tone, and cadence of {voice_ref}, "
                f'with accurate lip-sync, saying: "{script.strip()}". Clean studio voice, minimal background noise.'
            )
        else:
            lines.append(
                f'Audio & Dialogue: Speaking naturally and clearly directly to camera with accurate lip-sync, '
                f'saying: "{script.strip()}". Clean studio voice.'
            )
    else:
        lines.append("Audio: Subtle natural room ambience, no background music.")

    lines.append(NO_TEXT_RULE)
    return "\n\n".join(lines)


def inject_runtime_continuity(
    prompt: str,
    avatar: Avatar,
    chunk_idx: int,
    total_chunks: int,
    has_prev_frame_ref: bool = False,
    has_chunk0_voice_ref: bool = False,
) -> str:
    """Append runtime reference tags for previous-clip last frame (<Picture K>) and chunk-0 locked voice (<Audio J>)."""
    if total_chunks <= 1:
        return _ensure_no_text_rule(prompt)

    tags = describe_avatar_tags(avatar)
    additions: list[str] = []

    if chunk_idx == 0:
        additions.append(
            f"[Seamless Transition — Part 1 of {total_chunks}]: Maintain a steady, locked camera framing and finish speaking with forward energy—do NOT conclude, wave goodbye, or fade out, as the next clip continues immediately."
        )
    else:
        if has_prev_frame_ref:
            prev_pic_tag = f"<Picture {len(avatar.images) + 1}>"
            additions.append(
                f"[Visual Continuity — Part {chunk_idx + 1} of {total_chunks}]: Continue seamlessly from the EXACT ending pose, background, lighting, camera distance, and framing shown in {prev_pic_tag}, while preserving the character identity of <Picture 1>. Start immediately in flow without resetting."
            )
        if has_chunk0_voice_ref:
            # Audio ordinal: video soundtracks + standalone audios + 1
            audio_count = sum(1 for v in avatar.videos if v.has_audio) + len(avatar.audios)
            locked_audio_tag = f"<Audio {audio_count + 1}>"
            additions.append(
                f"[Voice Continuity]: Speak in the EXACT same voice timbre, pitch, accent, and pacing as {locked_audio_tag}."
            )
        if chunk_idx < total_chunks - 1:
            additions.append(
                "Finish mid-flow with steady energy—do NOT pause awkwardly or sign off, as the next segment continues directly."
            )
        else:
            additions.append(
                "This is the closing segment; finish cleanly while keeping the exact same facial expression, mood, and demeanor (do NOT suddenly change expression or smile if the tone is serious)."
            )

    return _ensure_no_text_rule(prompt.rstrip() + "\n\n" + " ".join(additions))


def prepare_guided_ref2va_continuation_prompt(
    prompt: str,
    avatar: Avatar,
    chunk_idx: int,
    total_chunks: int,
    chunk_script: str = "",
    overlap_sec: float = 5.0 / 24.0,
    has_chunk0_voice_ref: bool = False,
) -> str:
    """Keep <Picture 1> / <Audio 1> identity anchors intact on Chunk 1+ while guiding smooth continuation
    from the 5-frame MiniMaxH3AddGuide anchor and locking voice timbre + mood without duplicating the script."""
    cleaned = prompt.replace(NO_TEXT_RULE, "").strip()
    tags = describe_avatar_tags(avatar)
    voice_tag = tags["primary_voice_tag"]
    if not voice_tag and has_chunk0_voice_ref:
        audio_count = sum(1 for v in avatar.videos if v.has_audio) + len(avatar.audios)
        voice_tag = f"<Audio {audio_count + 1}>"

    voice_clause = (
        f" Speak in the EXACT same voice timbre, pitch, accent, and cadence as {voice_tag} (identical speaker voice, zero voice change)."
        if voice_tag
        else " Keep the exact same speaker voice timbre, pitch, and cadence."
    )
    cont_note = (
        f"Seamless continuation (part {chunk_idx + 1} of {total_chunks}): "
        f"the first {overlap_sec:.2f}s are anchored from the previous clip; continue smoothly out of that exact pose, facial expression, mood, and locked tripod framing with zero jump, "
        f"while strictly preserving the crisp original face, delicate natural lips, and exact art style of <Picture 1>.{voice_clause}"
    )
    if chunk_script.strip() and chunk_script.strip() in cleaned:
        cont_note += f" Begin speaking the dialogue cleanly right after {overlap_sec + 0.04:.2f}s, pronouncing every opening word clearly."
    elif chunk_script.strip():
        cont_note += f' Audio: right after {overlap_sec + 0.04:.2f}s, the exact same voice clearly speaks: "{chunk_script.strip()}"'

    if chunk_idx < total_chunks - 1:
        cont_note += " Finish mid-flow ready for the next clip."
    else:
        cont_note += " Finish cleanly while keeping the exact same facial expression and mood (do NOT shift mood or force a smile)."

    return _ensure_no_text_rule(cleaned + "\n\n" + cont_note)


def prepare_fl2va_continuation_prompt(
    prompt: str,
    chunk_idx: int,
    total_chunks: int,
    chunk_script: str = "",
    prev_script: str = "",
    overlap_sec: float = 5.0 / 24.0,
) -> str:
    """Clean ref2va tags for fl2va guide-anchored continuation chunks without ever duplicating the script."""
    cleaned = re.sub(r"\b(?:from|in|of|shown in|as)\s*<(?:Picture|Video|Audio)\s+\d+>", "in the opening clip", prompt)
    cleaned = re.sub(r"<(?:Picture|Video|Audio)\s+\d+>", "the opening clip", cleaned)
    # Remove trailing footer so we can append it once cleanly at the very end
    cleaned = cleaned.replace(NO_TEXT_RULE, "").strip()

    cont_note = (
        f"Seamless continuation (part {chunk_idx + 1} of {total_chunks}): "
        f"the first {overlap_sec:.2f}s are anchored from the previous clip; continue smoothly out of that exact pose, voice, and locked tripod framing with zero jump or reset."
    )
    if chunk_script.strip() and chunk_script.strip() in cleaned:
        # Script is already in the prompt once — just instruct clear start right after overlap without repeating the script text!
        cont_note += f" Begin speaking the dialogue cleanly right after {overlap_sec + 0.04:.2f}s, pronouncing every opening word clearly."
    elif chunk_script.strip():
        cont_note += f' Audio: right after {overlap_sec + 0.04:.2f}s, the exact same voice clearly speaks: "{chunk_script.strip()}"'

    if chunk_idx < total_chunks - 1:
        cont_note += " Finish mid-flow ready for the next clip."
    else:
        cont_note += " Conclude naturally with a warm closing expression."

    return _ensure_no_text_rule(cleaned + "\n\n" + cont_note)


def _encode_preview_image(avatar: Avatar) -> Optional[str]:
    if not avatar.images:
        return None
    img_path = DATA_DIR / avatar.images[0].rel_path
    if not img_path.exists():
        return None
    img = Image.open(img_path).convert("RGB")
    img.thumbnail((768, 768), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def plan_generation(
    avatar: Avatar,
    script: str,
    direction: str,
    requested_duration: Optional[float] = None,
    use_gemini: bool = True,
    mood: str = "auto",
) -> EnhancePromptResponse:
    tags = describe_avatar_tags(avatar)
    mood_text = _mood_directive(mood)
    api_key = get_gemini_api_key() if use_gemini else ""

    if not api_key:
        raw_chunks = split_script_fallback(script)
        style_lock = f"{direction.strip() or 'Consistent framing and lighting matching <Picture 1>.'} Mood & Expression Lock: {mood_text}"
        plans = []
        for idx, (chunk_script, est_dur) in enumerate(raw_chunks):
            dur = requested_duration if (requested_duration and len(raw_chunks) == 1) else est_dur
            dur = max(5.0, min(10.0, float(dur)))
            plans.append(
                ChunkPlan(
                    index=idx,
                    script=chunk_script,
                    prompt=_build_deterministic_prompt(
                        avatar, tags, chunk_script, style_lock, chunk_idx=idx, total_chunks=len(raw_chunks)
                    ),
                    duration=dur,
                )
            )
        return EnhancePromptResponse(chunks=plans, tag_summary=tags["summary"], used_gemini=False, style_lock=style_lock)

    vis_list = ", ".join(tags["primary_visual_tags"]) if tags["primary_visual_tags"] else "the uploaded avatar"
    voice_tag = tags["primary_voice_tag"] or "natural matching studio voice"
    dur_hint = (
        f"Target single-clip duration: {max(5.0, min(10.0, requested_duration)):.1f} seconds."
        if requested_duration
        else "Each chunk must be between 5 and 10 seconds (ideal 6-9s per chunk)."
    )

    system_inst = (
        "You are an AI Video Director for a digital avatar studio powered by MiniMax-H3 ref2va. "
        "MiniMax-H3 generates synchronized video and speech in a single forward pass using reference tags: "
        f"Visual references: [{vis_list}]; Primary voice reference: [{voice_tag}].\n"
        "CRITICAL IDENTITY, STYLE & MOOD CONSISTENCY RULES:\n"
        "1) First, carefully inspect the attached preview image of <Picture 1> to identify its exact art style (real human photo vs 2D/3D/anime/cartoon/mascot), character features, and natural demeanor.\n"
        "2) NEVER turn a cartoon, 2D illustration, anime, 3D mascot, or abstract character into a photorealistic human, and NEVER refer to the avatar by a human first name.\n"
        "3) Produce ONE canonical `style_lock` (2-3 sentences) that will be prepended VERBATIM to EVERY chunk so style, background, lighting, locked-off tripod framing, AND facial expression/mood stay 100% IDENTICAL across all clips:\n"
        f"   - Required Mood & Expression Lock: {mood_text}\n"
        "   - Include art style + <Picture 1> features + scene/lighting + locked tripod framing (zero zoom/pan) + exact facial expression/emotion lock.\n"
        "4) Split the spoken script into chunks: if <=10s, output 1 chunk; if >10s, split verbatim at natural sentence boundaries into 6-9s chunks.\n"
        "5) For EACH chunk in `chunks`, output:\n"
        "   - `script`: exact verbatim text for this chunk.\n"
        "   - `duration`: number between 5 and 10.\n"
        "   - `action`: 1-2 sentences of lively presenter body language matching the locked mood (expressive head tilts, natural blinking, graceful arm/hand gestures, flowing hair/fabric) — NEVER contradict the locked expression (e.g. do NOT add 'smiling' if the locked mood is serious/intense!).\n"
        f"6) {dur_hint}\n"
        "Return strict JSON with keys: 'style_lock' (string) and 'chunks' (list of objects with 'script', 'action', 'duration')."
    )

    user_msg = (
        f"Avatar Notes: {avatar.description or 'None'}\n"
        f"Reference Tags: {tags['summary']}\n"
        f"Mood Lock: {mood} — {mood_text}\n"
        f"User Direction: {direction.strip() or 'Keep the exact art style, mood, and look of the reference image, expressive talking animation facing the viewer.'}\n"
        f"Spoken Script:\n{script.strip() or '(No spoken dialogue — silent expressive performance)'}"
    )

    parts: list[dict] = []
    preview_b64 = _encode_preview_image(avatar)
    if preview_b64:
        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": preview_b64}})
    parts.append({"text": user_msg})

    try:
        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={api_key}",
            json={
                "systemInstruction": {"parts": [{"text": system_inst}]},
                "contents": [{"parts": parts}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "temperature": 0.3,
                },
            },
            timeout=30,
        )
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        raw_list = parsed.get("chunks") or []
        style_lock = str(parsed.get("style_lock", "")).strip()
        if not raw_list:
            raise ValueError("Empty chunks from Gemini")
        plans: list[ChunkPlan] = []
        voice_clause = (
            f" in the exact voice of {tags['primary_voice_tag']}"
            if tags["primary_voice_tag"]
            else ""
        )
        for idx, item in enumerate(raw_list):
            dur = float(item.get("duration") or estimate_speech_seconds(item.get("script", "")))
            if requested_duration and len(raw_list) == 1:
                dur = float(requested_duration)
            dur = max(5.0, min(10.0, round(dur, 1)))
            chunk_script = str(item.get("script", "")).strip()
            action = str(item.get("action") or item.get("prompt") or "").strip()

            # Assemble every chunk from the EXACT SAME canonical style_lock + chunk action + single Audio line
            prompt_parts = []
            if style_lock:
                prompt_parts.append(style_lock)
            if action:
                prompt_parts.append(action)
            if chunk_script and chunk_script not in action:
                prompt_parts.append(
                    f'Audio: Clear studio voice{voice_clause} with synchronized lip movement, saying: "{chunk_script}"'
                )
            chunk_prompt = _ensure_no_text_rule(" ".join(prompt_parts))
            plans.append(
                ChunkPlan(
                    index=idx,
                    script=chunk_script,
                    prompt=chunk_prompt,
                    duration=dur,
                )
            )
        return EnhancePromptResponse(
            chunks=plans,
            tag_summary=tags["summary"],
            used_gemini=True,
            style_lock=style_lock,
        )
    except Exception:
        return plan_generation(avatar, script, direction, requested_duration=requested_duration, use_gemini=False, mood=mood)
