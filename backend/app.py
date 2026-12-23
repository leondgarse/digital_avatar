from __future__ import annotations

import queue
import random
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from . import minimax_api, pilot, screening, speech
from .comfyui import (
    build_fl2va_continuation_workflow,
    build_ref2va_workflow,
    check_comfyui_health,
    forget,
    forget_prompt,
    rendering,
    run_comfy_prompt,
    wait_for_gpu,
)
from .config import ASPECT_PRESETS, BASE_DIR, DATA_DIR, VIDEOS_DIR, ensure_dirs
from .director import (
    describe_avatar_tags,
    inject_runtime_continuity,
    plan_generation,
    prepare_guided_ref2va_continuation_prompt,
)
from .media import extract_audio_clip, extract_tail_clip, extract_thumbnail, has_black_bars, stitch_and_finalize
from .models import (
    Avatar,
    ChunkStatus,
    EnhancePromptRequest,
    EnhancePromptResponse,
    GenerateRequest,
    GenerationJob,
)
from .storage import (
    add_avatar_asset,
    create_avatar,
    delete_avatar,
    delete_avatar_asset,
    delete_job,
    get_avatar,
    get_job,
    list_avatars,
    list_jobs,
    drop_working_files,
    save_job,
    update_avatar,
)

ensure_dirs()

app = FastAPI(title="Digital Avatar Studio", version="0.1.0",
              **({"docs_url": None, "redoc_url": None, "openapi_url": None} if pilot.ON else {}))


@app.middleware("http")
async def only_signed_in(request: Request, call_next):
    """In a pilot every request must come through the gateway, which says who it is and how they may use it."""
    if pilot.ON and not pilot.allowed(request):
        return JSONResponse({"detail": "Sign in first"}, status_code=403)
    return await call_next(request)


_job_queue: queue.Queue[tuple[str, GenerateRequest]] = queue.Queue()


def _worker_loop() -> None:
    while True:
        job_id, req = _job_queue.get()
        def _status(msg: str) -> None:
            cur = get_job(job_id)
            if cur:
                cur.message = msg
                save_job(cur)
        try:
            with rendering(_status):
                _execute_job(job_id, req)
        except Exception as e:
            job = get_job(job_id)
            if job:
                job.status = "failed"
                job.error = str(e)
                job.message = f"Failed: {e}"
                save_job(job)
        finally:
            if pilot.ON:   # the renderer keeps no copy of a customer's face, voice or video
                forget(req.avatar_id, job_id)
                drop_working_files(job_id)
            _job_queue.task_done()


def _execute_job(job_id: str, req: GenerateRequest) -> None:
    job = get_job(job_id)
    if not job:
        return
    avatar = get_avatar(req.avatar_id)
    if not avatar:
        raise RuntimeError("Avatar no longer exists")

    job.status = "planning"
    job.message = "Directing prompt & chunk plan..."
    job.progress = 0.03
    save_job(job)

    if req.custom_prompt and req.custom_prompt.strip():
        dur = max(5.0, min(10.0, float(req.duration or 6.0)))
        chunk_scripts = [req.script.strip()]
        chunk_plans = [ChunkStatus(index=0, prompt=req.custom_prompt.strip(), duration=dur)]
    else:
        plan = plan_generation(
            avatar=avatar,
            script=req.script,
            direction=req.direction,
            requested_duration=req.duration,
            use_gemini=req.use_gemini,
            mood=req.mood,
            share_picture=not pilot.ON,
        )
        chunk_scripts = [c.script for c in plan.chunks]
        chunk_plans = [
            ChunkStatus(index=c.index, prompt=c.prompt, duration=c.duration)
            for c in plan.chunks
        ]

    job.chunks = chunk_plans
    job.status = "running"
    job.message = f"Checking GPU headroom for {len(chunk_plans)} clip(s)..."
    save_job(job)

    def _gpu_status(msg: str) -> None:
        cur = get_job(job_id)
        if cur:
            cur.message = msg
            save_job(cur)

    wait_for_gpu(_gpu_status)

    chunk_outputs: list[Path] = []
    checks: list[speech.Check] = []
    takes = 1 + (speech.RETRIES if req.check_speech and speech.available() else 0)
    trim_starts: list[float] = []
    n_chunks = len(job.chunks)
    cont_dir = DATA_DIR / "jobs" / f"{job.id}_continuity"
    prev_tail: Optional[dict] = None
    locked_voice_wav: Optional[Path] = None
    avatar_has_voice = bool(avatar.audios) or any(v.has_audio for v in avatar.videos)
    GUIDE_FRAMES = 5  # 0.208s at 24fps (shortest valid 17k+5 MiniMax-H3 guide clip, avoids clipping opening words)

    for idx in range(n_chunks):
        ch = job.chunks[idx]
        ch.status = "running"
        ch.progress = 0.02
        job.message = f"Chunk {idx + 1}/{n_chunks}: Preparing workflow..."
        save_job(job)

        if idx == 0 or prev_tail is None:
            effective_prompt = inject_runtime_continuity(
                ch.prompt,
                avatar=avatar,
                chunk_idx=idx,
                total_chunks=n_chunks,
                has_prev_frame_ref=False,
                has_chunk0_voice_ref=False,
            )
            ch.prompt = effective_prompt
            save_job(job)
            wf = build_ref2va_workflow(
                avatar=avatar,
                prompt_text=effective_prompt,
                width=job.width,
                height=job.height,
                duration=ch.duration,
                turbo_mode=req.turbo_mode,
                steps=req.steps,
                seed=(req.seed + idx) if req.seed is not None else None,
                filename_prefix=f"digital_avatar/{job.id}_c{idx}",
            )
            trim_starts.append(0.0)
        else:
            overlap_sec = float(prev_tail["duration"])
            extra_auds = [locked_voice_wav] if (locked_voice_wav and not avatar_has_voice and len(avatar.audios) < 3) else []
            effective_prompt = prepare_guided_ref2va_continuation_prompt(
                ch.prompt,
                avatar=avatar,
                chunk_idx=idx,
                total_chunks=n_chunks,
                chunk_script=chunk_scripts[idx] if idx < len(chunk_scripts) else "",
                overlap_sec=overlap_sec,
                has_chunk0_voice_ref=bool(extra_auds),
            )
            ch.prompt = effective_prompt
            save_job(job)
            wf = build_ref2va_workflow(
                avatar=avatar,
                prompt_text=effective_prompt,
                width=job.width,
                height=job.height,
                duration=min(10.5, ch.duration + overlap_sec),
                turbo_mode=req.turbo_mode,
                steps=req.steps,
                seed=(req.seed + idx) if req.seed is not None else None,
                filename_prefix=f"digital_avatar/{job.id}_c{idx}",
                extra_ref_audios=extra_auds,
                guide_clip_path=prev_tail["path"],
                guide_has_audio=prev_tail["has_audio"],
            )
            trim_starts.append(overlap_sec)

        def _cb(frac: float, msg: str) -> None:
            cur = get_job(job_id)
            if not cur:
                return
            if frac >= 0:
                cur.chunks[idx].progress = frac
                cur.progress = round((idx + frac) / n_chunks * 0.92, 3)
            cur.message = f"Chunk {idx + 1}/{n_chunks}{f', take {take}' if take > 1 else ''}: {msg}"
            save_job(cur)

        # Render, hear it, and render again with another seed while the words are wrong; keep the best take. Done before
        # the next clip starts, since that one continues from this one's last frames.
        best: Optional[speech.Check] = None
        prompt_id, failure = "", None
        for take in range(1, takes + 1):
            if take > 1:
                for node in wf.values():
                    if "noise_seed" in node.get("inputs", {}):
                        node["inputs"]["noise_seed"] = random.randint(1, 2**50)
            try:
                pid, path = run_comfy_prompt(wf, on_progress=_cb)
                if pilot.ON:
                    forget_prompt(pid)
            except Exception as exc:
                failure = exc
                break
            if req.check_speech:
                _cb(1.0, "Checking the speech against the script...")
                got = speech.check_safely(path, chunk_scripts[idx] if idx < len(chunk_scripts) else "")
            else:
                got = speech.Check(path, checked=False)
            if best is None or (got.checked and len(got.faults) < len(best.faults)):
                best, prompt_id = got, pid
            if not best.faults:
                break
        if best is None:
            exc = failure
            cur = get_job(job_id)
            if cur:
                cur.chunks[idx].status = "failed"
                cur.chunks[idx].error = str(exc)
                cur.status = "failed"
                cur.error = str(exc)
                cur.message = f"Chunk {idx + 1} failed: {exc}"
                save_job(cur)
            return

        mp4_path = best.path
        checks.append(best)
        cur = get_job(job_id) or job
        cur.chunks[idx].comfy_prompt_id = prompt_id
        cur.chunks[idx].heard = best.heard
        cur.chunks[idx].takes = take
        cur.chunks[idx].status = "completed"
        cur.chunks[idx].progress = 1.0
        cur.chunks[idx].output_file = str(mp4_path)
        cur.progress = round((idx + 1) / n_chunks * 0.92, 3)
        save_job(cur)
        job = cur
        chunk_outputs.append(mp4_path)

        # Extract the exact last 5 frames (0.21s video + audio) to anchor seamless continuation,
        # plus up to 8s of Chunk 0's speech audio to lock the exact same voice across all later chunks
        if idx < n_chunks - 1:
            try:
                prev_tail = extract_tail_clip(mp4_path, cont_dir / f"c{idx}_tail5.mp4", frames=GUIDE_FRAMES)
            except Exception:
                prev_tail = None
            if idx == 0 and not avatar_has_voice:
                try:
                    locked_voice_wav = extract_audio_clip(mp4_path, cont_dir / "c0_voice.wav", max_seconds=8.0)
                except Exception:
                    locked_voice_wav = None

    job.status = "stitching"
    job.message = "Finalizing video..."
    job.progress = 0.95
    save_job(job)

    final_name = f"{job.id}.mp4"
    thumb_name = f"{job.id}_thumb.jpg"
    final_path = VIDEOS_DIR / final_name
    thumb_path = VIDEOS_DIR / thumb_name
    info = stitch_and_finalize(
        chunk_paths=chunk_outputs,
        output_path=final_path,
        upscale_1080p=req.upscale_1080p,
        aspect_ratio=req.aspect_ratio,
        crossfade_sec=0.06,
        trim_starts=trim_starts,
    )
    extract_thumbnail(final_path, thumb_path)
    if pilot.ON:
        try:
            screening.video(final_path, "The finished video did not pass our content check. Please change the script or the scene.")
        except Exception:
            final_path.unlink(missing_ok=True)
            thumb_path.unlink(missing_ok=True)
            raise

    job.status = "completed"
    job.progress = 1.0
    job.message = "Completed"
    job.output_video = f"videos/{final_name}"
    job.thumbnail = f"videos/{thumb_name}"
    job.duration = round(float(info.get("duration") or 0.0), 2)
    job.speech = speech.summary(checks) if req.script.strip() else ""
    save_job(job)


def _run_minimax_job(job_id: str, req: GenerateRequest, seconds: int) -> None:
    """One job through the paid API, in a thread of its own: it needs no GPU, so it does not wait for one."""
    job = get_job(job_id)
    if not job:
        return
    raw = VIDEOS_DIR / f"{job_id}_raw.mp4"
    started = False
    try:
        avatar = get_avatar(req.avatar_id)
        if not avatar:
            raise RuntimeError("Avatar no longer exists")
        body = minimax_api.build_request(avatar, req.script, req.direction, req.mood, req.aspect_ratio, seconds)
        job.status = "running"
        job.message = "Sending to MiniMax..."
        job.progress = 0.05
        job.chunks = [ChunkStatus(index=0, prompt=body["content"][0]["text"], duration=seconds, status="running")]
        save_job(job)
        task = minimax_api.start(body)
        started = True
        job.chunks[0].comfy_prompt_id = task

        def on_status(sec: float) -> None:
            if get_job(job_id):   # deleted meanwhile: do not write it back
                job.message = f"MiniMax is rendering ({int(sec)} s, usually about 5 minutes)..."
                job.progress = min(0.95, 0.05 + sec / 360)
                save_job(job)

        minimax_api.wait(task, raw, on_status)
        if not get_job(job_id):
            return
        final, thumb = VIDEOS_DIR / f"{job_id}.mp4", VIDEOS_DIR / f"{job_id}_thumb.jpg"
        got = speech.Check(raw, checked=False)
        if req.check_speech:   # paid: say what is wrong, never render again by itself
            job.message = "Checking the speech against the script..."
            save_job(job)
            got = speech.check_safely(raw, req.script)
        job.chunks[0].heard, job.speech = got.heard, speech.summary([got])
        info = stitch_and_finalize([got.path], final, upscale_1080p=req.upscale_1080p, aspect_ratio=req.aspect_ratio)
        extract_thumbnail(final, thumb)
        job.chunks[0].status = "completed"
        job.chunks[0].progress = 1.0
        job.status, job.progress = "completed", 1.0
        job.message = "Completed, but with black bars at the edges: generate it again" if has_black_bars(final) else "Completed"
        job.output_video, job.thumbnail = f"videos/{final.name}", f"videos/{thumb.name}"
        job.width, job.height = info.get("width") or job.width, info.get("height") or job.height
        job.duration = round(float(info.get("duration") or 0.0), 2)
        save_job(job)
    except Exception as e:
        if not started:
            minimax_api.book(-seconds)
        if get_job(job_id):
            job.status, job.error, job.message = "failed", str(e), f"Failed: {e}"
            save_job(job)
    finally:
        raw.unlink(missing_ok=True)
        raw.with_name(raw.stem + "_cut.mp4").unlink(missing_ok=True)


def _cleanup_orphaned_jobs() -> None:
    for job in list_jobs():
        if job.status in ("queued", "planning", "running", "stitching"):
            job.status = "failed"
            job.error = "Interrupted by service restart"
            job.message = "Interrupted by service restart"
            save_job(job)


_cleanup_orphaned_jobs()
_worker_thread = threading.Thread(target=_worker_loop, daemon=True)
_worker_thread.start()


def _screen_upload(kind: str, path: Path) -> None:
    if kind == "image":
        screening.picture(path)
    elif kind == "video":
        screening.video(path)


def _busy(avatar_id: str = "", job_id: str = "") -> bool:
    return any(j.status in pilot.ACTIVE and (j.avatar_id == avatar_id or (j.id == job_id and j.status != "queued")) for j in list_jobs())


def _job_out(job: GenerationJob) -> dict:
    return pilot.job_view(job) if pilot.ON else job.model_dump()


@app.get("/api/health")
def api_health() -> dict:
    h = check_comfyui_health()
    if pilot.ON:
        return {"status": "ok", "pilot": True, "ready": bool(h.get("online") and h.get("ref2va_ready")), "model": pilot.MODEL,
                "consent": pilot.CONSENT, "left_today": max(0, pilot.PER_DAY - pilot.made_today()), "max_script": pilot.MAX_SCRIPT}
    return {
        "status": "ok",
        "comfyui": h,
        "aspect_presets": ASPECT_PRESETS,
        "minimax": bool(minimax_api.api_key()),
    }


@app.get("/api/avatars", response_model=list[Avatar])
def api_list_avatars() -> list[Avatar]:
    return list_avatars()


@app.post("/api/avatars", response_model=Avatar)
def api_create_avatar(request: Request, name: str = Form(...), description: str = Form(""), consent: str = Form("")) -> Avatar:
    user = pilot.who(request)
    avatar = create_avatar(name=name[:80], description=description[:300], by=user, consent=pilot.consent(consent, user) if pilot.ON else None)
    if pilot.ON:
        pilot.note(user, "create avatar", avatar=avatar.id, consent=consent)
    return avatar


@app.get("/api/avatars/{avatar_id}")
def api_get_avatar(avatar_id: str) -> dict:
    avatar = get_avatar(avatar_id)
    if not avatar:
        raise HTTPException(status_code=404, detail="Avatar not found")
    return avatar.model_dump() if pilot.ON else {**avatar.model_dump(), "tags": describe_avatar_tags(avatar)}


# Changes and deletions are also POSTs: the gateway in front of a pilot passes on GET and POST only.
@app.post("/api/avatars/{avatar_id}/update", response_model=Avatar)
@app.patch("/api/avatars/{avatar_id}", response_model=Avatar)
def api_update_avatar(avatar_id: str, name: Optional[str] = Form(None), description: Optional[str] = Form(None)) -> Avatar:
    avatar = update_avatar(avatar_id, name=name and name[:80], description=description and description[:300])
    if not avatar:
        raise HTTPException(status_code=404, detail="Avatar not found")
    return avatar


@app.post("/api/avatars/{avatar_id}/delete")
@app.delete("/api/avatars/{avatar_id}")
def api_delete_avatar(request: Request, avatar_id: str) -> dict:
    if _busy(avatar_id=avatar_id):
        raise HTTPException(status_code=409, detail="A video of this avatar is being made; delete it when that is done")
    if not delete_avatar(avatar_id):
        raise HTTPException(status_code=404, detail="Avatar not found")
    forget(avatar_id=avatar_id)
    if pilot.ON:
        pilot.note(pilot.who(request), "delete avatar", avatar=avatar_id)
    return {"deleted": True}


@app.post("/api/avatars/{avatar_id}/assets")
def api_upload_asset(
    request: Request,
    avatar_id: str,
    kind: str = Form(...),
    file: UploadFile = File(...),
) -> dict:
    avatar = get_avatar(avatar_id)
    if not avatar:
        raise HTTPException(status_code=404, detail="Avatar not found")
    if pilot.ON and not avatar.consent:
        raise HTTPException(status_code=400, detail="First say whose face and voice this is, and that they agreed")
    data = file.file.read(pilot.MAX_UPLOAD + 1) if pilot.ON else file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if pilot.ON and len(data) > pilot.MAX_UPLOAD:
        raise HTTPException(status_code=413, detail=f"The file is too large: at most {pilot.MAX_UPLOAD // 1024 // 1024} MB")
    try:
        asset = add_avatar_asset(avatar_id, kind, file.filename or "upload.bin", data, screen=_screen_upload if pilot.ON else None)
    except screening.Unavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        if pilot.ON:
            pilot.note(pilot.who(request), "refused upload" if isinstance(e, screening.Refused) else "failed upload", avatar=avatar_id, kind=kind)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        if pilot.ON:   # the tool's own words name paths and commands
            print(f"upload of {kind} failed: {e!r}", flush=True)
            raise HTTPException(status_code=400, detail=f"This {kind} could not be read. Try a JPG or PNG photo, an MP4 or MOV video, or an MP3, M4A or WAV recording.")
        raise HTTPException(status_code=500, detail=f"Failed to process {kind}: {e}")
    if pilot.ON:
        pilot.note(pilot.who(request), "upload", avatar=avatar_id, kind=kind, asset=asset.id)
    avatar = get_avatar(avatar_id)
    return {"asset": asset.model_dump(), "avatar": avatar.model_dump() if avatar else None}


@app.post("/api/avatars/{avatar_id}/assets/{asset_id}/delete")
@app.delete("/api/avatars/{avatar_id}/assets/{asset_id}")
def api_delete_asset(request: Request, avatar_id: str, asset_id: str) -> dict:
    if _busy(avatar_id=avatar_id):
        raise HTTPException(status_code=409, detail="A video of this avatar is being made; delete it when that is done")
    if not delete_avatar_asset(avatar_id, asset_id):
        raise HTTPException(status_code=404, detail="Asset not found")
    forget(avatar_id=avatar_id)
    if pilot.ON:
        pilot.note(pilot.who(request), "delete upload", avatar=avatar_id, asset=asset_id)
    return {"deleted": True}


@app.post("/api/prompt/enhance", response_model=EnhancePromptResponse)
def api_enhance_prompt(req: EnhancePromptRequest) -> EnhancePromptResponse:
    if pilot.ON:
        raise HTTPException(status_code=404, detail="Not found")
    avatar = get_avatar(req.avatar_id)
    if not avatar:
        raise HTTPException(status_code=404, detail="Avatar not found")
    return plan_generation(
        avatar=avatar,
        script=req.script,
        direction=req.direction,
        requested_duration=req.duration,
        use_gemini=True,
        mood=req.mood,
    )


@app.post("/api/generate")
def api_generate(req: GenerateRequest, request: Request) -> dict:
    avatar = get_avatar(req.avatar_id)
    if not avatar:
        raise HTTPException(status_code=404, detail="Avatar not found")
    if not (avatar.images or avatar.videos):
        raise HTTPException(status_code=400, detail="Upload at least one photo or video to this avatar first")
    if pilot.ON:
        if not avatar.consent:
            raise HTTPException(status_code=400, detail="First say whose face and voice this is, and that they agreed")
        pilot.check_request(req.script, list_jobs())
        try:
            screening.words(req.script, req.direction, req.title)
        except screening.Refused as e:
            pilot.note(pilot.who(request), "refused script", avatar=avatar.id)
            raise HTTPException(status_code=400, detail=str(e))
        except screening.Unavailable as e:
            raise HTTPException(status_code=503, detail=str(e))
        # our own GPU, the planner, the fast mode and the speech check, whatever the request says
        req = GenerateRequest(avatar_id=avatar.id, title=req.title[:120], script=req.script, direction=req.direction[:1200], mood=req.mood,
                              aspect_ratio=req.aspect_ratio, upscale_1080p=req.upscale_1080p)

    seconds = 0
    if req.engine == "minimax":
        if not minimax_api.api_key():
            raise HTTPException(status_code=400, detail="MiniMax is not set up on this server")
        if not req.script.strip():
            raise HTTPException(status_code=400, detail="Write a script first")
        try:
            seconds = minimax_api.clip_seconds(req.script, req.duration)
            minimax_api.book(seconds)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    w, h = ASPECT_PRESETS.get(req.aspect_ratio, ASPECT_PRESETS["16:9"])
    now = datetime.now(timezone.utc).isoformat()
    job = GenerationJob(
        id=uuid.uuid4().hex[:10],
        avatar_id=avatar.id,
        avatar_name=avatar.name,
        title=req.title.strip() or (req.script.strip()[:48] or f"{avatar.name} Video"),
        script=req.script,
        direction=req.direction,
        aspect_ratio=req.aspect_ratio,
        width=w,
        height=h,
        turbo_mode=req.turbo_mode,
        upscale_1080p=req.upscale_1080p,
        model=minimax_api.MODEL_NAME if req.engine == "minimax" else "",
        by=pilot.who(request),
        created_at=now,
        updated_at=now,
    )
    save_job(job)
    if pilot.ON:
        pilot.note(job.by, "generate", avatar=avatar.id, job=job.id)
    if req.engine == "minimax":
        threading.Thread(target=_run_minimax_job, args=(job.id, req, seconds), daemon=True).start()
    else:
        _job_queue.put((job.id, req))
    return _job_out(job)


@app.get("/api/jobs")
def api_list_jobs() -> list[dict]:
    return [_job_out(j) for j in list_jobs()]


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> dict:
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return _job_out(job)


@app.post("/api/jobs/{job_id}/delete")
@app.delete("/api/jobs/{job_id}")
def api_delete_job(request: Request, job_id: str) -> dict:
    if _busy(job_id=job_id):
        raise HTTPException(status_code=409, detail="This video is being made; delete it when it is done")
    if not delete_job(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    forget(job_id=job_id)
    if pilot.ON:
        pilot.note(pilot.who(request), "delete video", job=job_id)
    return {"deleted": True}


# An avatar's own files and finished videos: nothing else of the data folder is served.
MEDIA = re.compile(r"avatars/[0-9a-f]{8,32}/(img|vid|aud)_[0-9a-f]{8}(_thumb)?\.(png|jpg|mp4|wav)|videos/[0-9a-f]{8,32}(_thumb)?\.(mp4|jpg)")


@app.get("/api/media/{path:path}")
@app.get("/media/{path:path}")
def media(path: str) -> FileResponse:
    if not MEDIA.fullmatch(path) or not (DATA_DIR / path).is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(DATA_DIR / path, headers={"Cache-Control": "private, no-cache"})


# The page. Every address in it is relative, so it works at / and under a gateway's /pilots/<id>/.
FRONTEND_DIR = BASE_DIR / "frontend"


@app.get("/styles.css")
@app.get("/app.js")
def page_file(request: Request) -> FileResponse:
    return FileResponse(FRONTEND_DIR / Path(request.url.path).name, headers={"Cache-Control": "no-cache"})


@app.get("/")
def serve_index() -> HTMLResponse:
    """The page, its files' addresses stamped with their change time: a browser kept an old stylesheet for hours."""
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    for name in ("styles.css", "app.js"):
        html = html.replace(f'"{name}"', f'"{name}?v={int((FRONTEND_DIR / name).stat().st_mtime)}"')
    if pilot.ON:
        html = re.sub(r"<!-- team -->.*?<!-- /team -->", "", html, flags=re.S).replace('class="studio-team"', 'class="studio-pilot"', 1)
    else:
        html = re.sub(r"<!-- pilot -->.*?<!-- /pilot -->", "", html, flags=re.S)
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})
