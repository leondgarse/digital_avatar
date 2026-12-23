from __future__ import annotations

import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from .config import AVATARS_DIR, DATA_DIR, JOBS_DIR, VIDEOS_DIR, ensure_dirs
from .media import normalize_audio, normalize_image, normalize_video, probe_media
from .models import Avatar, AvatarAsset, Consent, GenerationJob


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


ID = re.compile(r"[0-9a-f]{8,32}")


def _safe(id_: str) -> str:
    """An id becomes part of a path: nothing but our own ids."""
    if not ID.fullmatch(id_):
        return "none"
    return id_


def _avatar_dir(avatar_id: str) -> Path:
    return AVATARS_DIR / _safe(avatar_id)


def _avatar_meta(avatar_id: str) -> Path:
    return _avatar_dir(avatar_id) / "avatar.json"


def _job_meta(job_id: str) -> Path:
    return JOBS_DIR / f"{_safe(job_id)}.json"


def list_avatars() -> list[Avatar]:
    ensure_dirs()
    out: list[Avatar] = []
    for p in sorted(AVATARS_DIR.glob("*/avatar.json")):
        try:
            out.append(Avatar.model_validate_json(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    out.sort(key=lambda a: a.updated_at, reverse=True)
    return out


def get_avatar(avatar_id: str) -> Optional[Avatar]:
    p = _avatar_meta(avatar_id)
    if not p.exists():
        return None
    return Avatar.model_validate_json(p.read_text(encoding="utf-8"))


def save_avatar(avatar: Avatar) -> Avatar:
    ensure_dirs()
    d = _avatar_dir(avatar.id)
    d.mkdir(parents=True, exist_ok=True)
    avatar.updated_at = _now_iso()
    _avatar_meta(avatar.id).write_text(avatar.model_dump_json(indent=2), encoding="utf-8")
    return avatar


def create_avatar(name: str, description: str = "", by: str = "", consent: Optional[Consent] = None) -> Avatar:
    ensure_dirs()
    now = _now_iso()
    avatar = Avatar(
        id=uuid.uuid4().hex[:10],
        name=name.strip() or "Untitled Avatar",
        description=description.strip(),
        created_at=now,
        updated_at=now,
        by=by,
        consent=consent,
    )
    return save_avatar(avatar)


def update_avatar(avatar_id: str, name: Optional[str] = None, description: Optional[str] = None) -> Optional[Avatar]:
    avatar = get_avatar(avatar_id)
    if not avatar:
        return None
    if name is not None and name.strip():
        avatar.name = name.strip()
    if description is not None:
        avatar.description = description.strip()
    return save_avatar(avatar)


def delete_avatar(avatar_id: str) -> bool:
    d = _avatar_dir(avatar_id)
    if not d.exists():
        return False
    shutil.rmtree(d)
    return True


def _screen(screen, kind: str, path: Path, *others: Path) -> None:
    if screen:
        try:
            screen(kind, path)
        except Exception:
            for p in (path, *others):
                p.unlink(missing_ok=True)
            raise


FROM_VIDEO = "Voice from "   # original_name of a voice clip cut from an uploaded video


def add_avatar_asset(avatar_id: str, kind: str, original_name: str, raw_bytes: bytes,
                     screen: Optional[Callable[[str, Path], None]] = None) -> AvatarAsset:
    """screen(kind, file) may refuse the picture or video by raising; nothing of it is then kept."""
    avatar = get_avatar(avatar_id)
    if not avatar:
        raise ValueError("Avatar not found")

    if kind == "image" and len(avatar.images) >= 9:
        raise ValueError("Maximum 9 reference photos per avatar")
    if kind == "video" and len(avatar.videos) >= 3:
        raise ValueError("Maximum 3 reference videos per avatar")
    if kind == "audio" and len(avatar.audios) >= 3:
        raise ValueError("Maximum 3 voice clips per avatar")

    d = _avatar_dir(avatar_id)
    d.mkdir(parents=True, exist_ok=True)
    asset_id = uuid.uuid4().hex[:8]
    raw_ext = Path(original_name).suffix.lower() or ".bin"
    tmp_path = d / f"_tmp_{asset_id}{raw_ext}"
    tmp_path.write_bytes(raw_bytes)

    try:
        if kind == "image":
            filename = f"img_{asset_id}.png"
            dst = d / filename
            normalize_image(tmp_path, dst)
            _screen(screen, kind, dst)
            asset = AvatarAsset(
                id=asset_id,
                kind="image",
                filename=filename,
                original_name=original_name,
                rel_path=f"avatars/{avatar_id}/{filename}",
                thumbnail=f"avatars/{avatar_id}/{filename}",
            )
            avatar.images.append(asset)
        elif kind == "video":
            filename = f"vid_{asset_id}.mp4"
            thumb_name = f"vid_{asset_id}_thumb.jpg"
            dst = d / filename
            thumb_dst = d / thumb_name
            info = normalize_video(tmp_path, dst, thumb_dst)
            _screen(screen, kind, dst, thumb_dst)
            asset = AvatarAsset(
                id=asset_id,
                kind="video",
                filename=filename,
                original_name=original_name,
                rel_path=f"avatars/{avatar_id}/{filename}",
                has_audio=bool(info.get("has_audio")),
                duration=round(float(info.get("duration") or 0.0), 2),
                thumbnail=f"avatars/{avatar_id}/{thumb_name}",
            )
            avatar.videos.append(asset)
            if not avatar.audios and probe_media(tmp_path).get("has_audio"):
                voice_id = uuid.uuid4().hex[:8]
                voice_file = f"aud_{voice_id}.wav"
                voice = normalize_audio(tmp_path, d / voice_file)
                avatar.audios.append(AvatarAsset(
                    id=voice_id, kind="audio", filename=voice_file, original_name=FROM_VIDEO + original_name,
                    rel_path=f"avatars/{avatar_id}/{voice_file}", has_audio=True,
                    duration=round(float(voice.get("duration") or 0.0), 2),
                ))
        elif kind == "audio":
            filename = f"aud_{asset_id}.wav"
            dst = d / filename
            info = normalize_audio(tmp_path, dst)
            asset = AvatarAsset(
                id=asset_id,
                kind="audio",
                filename=filename,
                original_name=original_name,
                rel_path=f"avatars/{avatar_id}/{filename}",
                has_audio=True,
                duration=round(float(info.get("duration") or 0.0), 2),
            )
            # a voice the user gives replaces the one taken from a video
            for old in [x for x in avatar.audios if x.original_name.startswith(FROM_VIDEO)]:
                (DATA_DIR / old.rel_path).unlink(missing_ok=True)
                avatar.audios.remove(old)
            avatar.audios.append(asset)
        else:
            raise ValueError(f"Unsupported asset kind: {kind}")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    save_avatar(avatar)
    return asset


def delete_avatar_asset(avatar_id: str, asset_id: str) -> bool:
    avatar = get_avatar(avatar_id)
    if not avatar:
        return False
    removed = False
    d = _avatar_dir(avatar_id)
    for bucket in (avatar.images, avatar.videos, avatar.audios):
        for i, item in enumerate(bucket):
            if item.id == asset_id:
                p = d / item.filename
                if p.exists():
                    p.unlink()
                if item.thumbnail and item.thumbnail != item.rel_path:
                    tp = d / Path(item.thumbnail).name
                    if tp.exists():
                        tp.unlink()
                bucket.pop(i)
                removed = True
                break
    if removed:
        save_avatar(avatar)
    return removed


def save_job(job: GenerationJob) -> GenerationJob:
    ensure_dirs()
    job.updated_at = _now_iso()
    _job_meta(job.id).write_text(job.model_dump_json(indent=2), encoding="utf-8")
    return job


def get_job(job_id: str) -> Optional[GenerationJob]:
    p = _job_meta(job_id)
    if not p.exists():
        return None
    return GenerationJob.model_validate_json(p.read_text(encoding="utf-8"))


def list_jobs() -> list[GenerationJob]:
    ensure_dirs()
    out: list[GenerationJob] = []
    for p in JOBS_DIR.glob("*.json"):
        try:
            out.append(GenerationJob.model_validate_json(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    out.sort(key=lambda j: j.created_at, reverse=True)
    return out


def drop_working_files(job_id: str) -> None:
    shutil.rmtree(JOBS_DIR / f"{_safe(job_id)}_continuity", ignore_errors=True)


def delete_job(job_id: str) -> bool:
    p = _job_meta(job_id)
    if not p.exists():
        return False
    job = get_job(job_id)
    p.unlink()
    drop_working_files(job_id)
    if job:
        for rel in (job.output_video, job.thumbnail):
            if rel:
                fp = VIDEOS_DIR.parent / rel
                if fp.exists():
                    fp.unlink()
    return True
