from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Optional
from PIL import Image


def probe_media(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate",
        "-of", "json",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    data = json.loads(out)
    streams = data.get("streams", [])
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    has_video = any(s.get("codec_type") == "video" for s in streams)
    dur = float(data.get("format", {}).get("duration") or 0.0)
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    return {"duration": dur, "has_audio": has_audio, "has_video": has_video, "width": v.get("width"), "height": v.get("height")}


def has_black_bars(path: Path) -> bool:
    """Whether over 5% of the width or height is black at the edges all through (the paid API draws bars at times)."""
    info = probe_media(path)
    log = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-vf", "cropdetect=24:2:0", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    crops = re.findall(r"crop=(\d+):(\d+):", log)
    if not crops or not info["width"]:
        return False
    w, h = map(int, crops[-1])   # reset=0: the largest area seen so far
    return w < info["width"] * 0.95 or h < info["height"] * 0.95


def normalize_image(src: Path, dst: Path, max_side: int = 2048) -> None:
    img = Image.open(src).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    img.save(dst, format="PNG")


def normalize_video(src: Path, dst: Path, thumb_dst: Path, max_seconds: float = 12.0) -> dict:
    """Normalize uploaded reference video to 24fps H.264 MP4 (2-12s) for MiniMax-H3."""
    info = probe_media(src)
    dur = min(max(info["duration"], 0.5), max_seconds)
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-i", str(src),
        "-t", f"{dur:.3f}",
        "-vf", "fps=24,scale='min(1280,iw)':-2:flags=lanczos",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
    ]
    cmd += ["-an"]   # its sound becomes a voice clip of its own (storage.add_avatar_asset): the model follows that far better
    cmd += ["-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True)
    extract_thumbnail(dst, thumb_dst)
    return probe_media(dst)


def normalize_audio(src: Path, dst: Path, max_seconds: float = 15.0) -> dict:
    """Normalize uploaded or recorded voice sample to 48kHz stereo WAV (<=15s)."""
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-i", str(src),
        "-t", f"{max_seconds:.3f}",
        "-vn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return probe_media(dst)


def extract_thumbnail(video_path: Path, thumb_path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(video_path),
            "-frames:v", "1",
            "-vf", "scale=640:-2",
            str(thumb_path),
        ],
        check=True,
    )


def extract_last_frame(video_path: Path, frame_path: Path) -> Path:
    """Extract the final frame of a video chunk as PNG for visual continuity into the next chunk."""
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-sseof", "-0.12",
            "-i", str(video_path),
            "-update", "1",
            "-frames:v", "1",
            str(frame_path),
        ],
        check=True,
    )
    return frame_path


def extract_audio_clip(video_path: Path, audio_path: Path, max_seconds: float = 10.0) -> Optional[Path]:
    """Extract up to max_seconds of 48kHz stereo WAV audio from chunk 0 to lock voice across chunks."""
    info = probe_media(video_path)
    if not info.get("has_audio"):
        return None
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(video_path),
            "-t", f"{max_seconds:.3f}",
            "-vn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(audio_path),
        ],
        check=True,
    )
    return audio_path


def extract_tail_clip(video_path: Path, tail_path: Path, frames: int = 22, fps: int = 24) -> dict:
    """Extract the exact last `frames` (e.g. 22 frames = 0.9167s at 24fps, a valid 17k+5 MiniMax-H3 guide clip)
    along with matching audio to anchor seamless fl2va continuation."""
    tail_path.parent.mkdir(parents=True, exist_ok=True)
    info = probe_media(video_path)
    total_dur = max(0.5, float(info.get("duration") or 0.0))
    tail_dur = frames / float(fps)
    start_sec = max(0.0, total_dur - tail_dur)
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-ss", f"{start_sec:.4f}",
        "-i", str(video_path),
        "-vf", f"fps={fps}",
        "-frames:v", str(frames),
        "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
    ]
    if info.get("has_audio"):
        cmd += ["-t", f"{tail_dur:.4f}", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", str(tail_path)]
    subprocess.run(cmd, check=True)
    return {"path": tail_path, "duration": tail_dur, "frames": frames, "has_audio": bool(info.get("has_audio"))}


def stitch_and_finalize(
    chunk_paths: list[Path],
    output_path: Path,
    upscale_1080p: bool = False,
    aspect_ratio: str = "16:9",
    crossfade_sec: float = 0.0,
    trim_starts: Optional[list[float]] = None,
) -> dict:
    """Concatenate one or more generated MP4 chunks (trimming anchored overlap starts) cleanly at 24fps."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scale_filter: Optional[str] = None
    if upscale_1080p:
        if aspect_ratio.startswith("9:16"):
            scale_filter = "scale=1080:1920:flags=lanczos,unsharp=5:5:0.35:5:5:0.0"
        elif aspect_ratio.startswith("1:1"):
            scale_filter = "scale=1080:1080:flags=lanczos,unsharp=5:5:0.35:5:5:0.0"
        else:
            scale_filter = "scale=1920:1080:flags=lanczos,unsharp=5:5:0.35:5:5:0.0"

    if len(chunk_paths) == 1 and not scale_filter:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(chunk_paths[0]),
                "-c", "copy", "-movflags", "+faststart",
                str(output_path),
            ],
            check=True,
        )
        return probe_media(output_path)

    if len(chunk_paths) == 1 and scale_filter:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(chunk_paths[0]),
                "-vf", scale_filter,
                "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                str(output_path),
            ],
            check=True,
        )
        return probe_media(output_path)

    trims = trim_starts or [0.0] * len(chunk_paths)
    infos = [probe_media(p) for p in chunk_paths]
    all_have_audio = all(i.get("has_audio") for i in infos)

    inputs: list[str] = []
    for p in chunk_paths:
        inputs += ["-i", str(p)]

    filters: list[str] = []
    filter_parts: list[str] = []
    for idx in range(len(chunk_paths)):
        t_start = float(trims[idx])
        start_frame = int(round(t_start * 24.0))
        v_trim = f"trim=start_frame={start_frame},setpts=PTS-STARTPTS," if start_frame > 0 else "setpts=PTS-STARTPTS,"
        a_trim = f"atrim=start={t_start:.4f},asetpts=PTS-STARTPTS," if t_start > 0 else "asetpts=PTS-STARTPTS,"
        filters.append(f"[{idx}:v:0]fps=24,{v_trim}format=yuv420p[v{idx}]")
        if all_have_audio:
            filters.append(f"[{idx}:a:0]{a_trim}aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a{idx}]")
            filter_parts.append(f"[v{idx}][a{idx}]")
        else:
            filter_parts.append(f"[v{idx}]")

    if all_have_audio:
        filters.append(f"{''.join(filter_parts)}concat=n={len(chunk_paths)}:v=1:a=1[vraw][aout]")
    else:
        filters.append(f"{''.join(filter_parts)}concat=n={len(chunk_paths)}:v=1:a=0[vraw]")
    filters.append(f"[vraw]{scale_filter}[vout]" if scale_filter else "[vraw]null[vout]")
    fc = ";".join(filters)

    cmd = ["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", fc, "-map", "[vout]"]
    if all_have_audio:
        cmd += ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    cmd += ["-r", "24", "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path)]
    subprocess.run(cmd, check=True)
    return probe_media(output_path)
