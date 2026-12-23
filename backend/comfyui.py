from __future__ import annotations

import contextlib
import fcntl
import json
import os
import random
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

import requests
import websocket

from .config import (
    COMFYUI_DIR,
    COMFYUI_INPUT_DIR,
    COMFYUI_OUTPUT_DIR,
    COMFYUI_URL,
    DATA_DIR,
    H3_AUDIO_VAE,
    H3_FL2VA_LORA,
    H3_FL2VA_UNET,
    H3_REF2VA_LORA,
    H3_REF2VA_UNET,
    H3_TEXT_ENCODER,
    H3_VIDEO_VAE,
)
from .models import Avatar


RENDER_LOCK = Path(os.environ.get("RENDER_LOCK", str(COMFYUI_DIR / ".studio_render.lock")))


def snap_h3_length(seconds: float) -> int:
    """Snap duration (seconds at 24fps) to MiniMax-H3's 17k + 5 frame grid: up, unless it is only the clip's 0.2 s of
    breath (5 frames) over the length below. Spare time at the end gets filled with made-up words."""
    raw = max(5, round(seconds * 24))
    over = (raw - 5) % 17
    raw += -over if over <= 5 else 17 - over
    return max(22, min(362, raw))


def check_comfyui_health() -> dict:
    try:
        r = requests.get(f"{COMFYUI_URL}/system_stats", timeout=4)
        r.raise_for_status()
        stats = r.json()
        q = requests.get(f"{COMFYUI_URL}/queue", timeout=4).json()
        devs = stats.get("devices") or []
        vram_free_gb = round(devs[0]["vram_free"] / (1024**3), 1) if devs else None
        vram_total_gb = round(devs[0]["vram_total"] / (1024**3), 1) if devs else None
        unet_info = requests.get(f"{COMFYUI_URL}/object_info/UNETLoader", timeout=4).json()
        unets = unet_info.get("UNETLoader", {}).get("input", {}).get("required", {}).get("unet_name", [[]])[0]
        return {
            "online": True,
            "ref2va_ready": H3_REF2VA_UNET in unets,
            "queue_running": len(q.get("queue_running", [])),
            "queue_pending": len(q.get("queue_pending", [])),
            "vram_free_gb": vram_free_gb,
            "vram_total_gb": vram_total_gb,
            "torch_gb": round(devs[0].get("torch_vram_total", 0) / (1024**3), 1) if devs else 0,
        }
    except Exception as e:
        return {"online": False, "ref2va_ready": False, "error": str(e)}


def _max_host_gpu_free_gb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        vals = [float(line.strip()) / 1024.0 for line in out.splitlines() if line.strip()]
        return max(vals) if vals else 0.0
    except Exception:
        return 0.0


def has_room(health: dict, min_free_gb: float = 26.0) -> bool:
    """Free memory for the models, or the models already in it (they fill the card themselves)."""
    return bool(health.get("online")) and ((health.get("vram_free_gb") or 0.0) >= min_free_gb or (health.get("torch_gb") or 0.0) >= 10)


@contextlib.contextmanager
def rendering(on_status: Callable[[str], None]):
    """One video at a time across every studio on this server: they share one ComfyUI, and changing its GPU restarts it."""
    with open(RENDER_LOCK, "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            on_status("Waiting for another video to finish")
            fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def wait_for_gpu(on_status: Callable[[str], None], minutes: float = 30.0) -> None:
    """A GPU with room, or say so: others use this server's GPUs too."""
    deadline = time.monotonic() + minutes * 60
    while True:
        health = ensure_comfyui_free_gpu(on_status=on_status)
        if has_room(health):
            return
        if time.monotonic() > deadline:
            raise RuntimeError(f"No GPU was free for {minutes:.0f} minutes. Please try again later.")
        on_status("Waiting for a free GPU (others are using them)")
        time.sleep(20)


def forget(avatar_id: str = "", job_id: str = "") -> None:
    """Delete the copies of an avatar's files and a job's clips that ComfyUI keeps, and its memory of the prompts."""
    if avatar_id:
        shutil.rmtree(COMFYUI_INPUT_DIR / "digital_avatar" / avatar_id, ignore_errors=True)
    if job_id:
        for f in (COMFYUI_OUTPUT_DIR / "digital_avatar").glob(f"{job_id}_c*"):
            f.unlink(missing_ok=True)


def forget_prompt(prompt_id: str) -> None:
    try:
        requests.post(f"{COMFYUI_URL}/history", json={"delete": [prompt_id]}, timeout=5)
    except requests.RequestException:
        pass


def ensure_comfyui_free_gpu(
    min_free_gb: float = 26.0,
    on_status: Optional[Callable[[str], None]] = None,
) -> dict:
    """If ComfyUI's current GPU has < min_free_gb free and another host GPU has more free VRAM,
    automatically restart comfyui-h3.service so it picks the freest GPU."""
    health = check_comfyui_health()
    cur_free = health.get("vram_free_gb") or 0.0
    if has_room(health, min_free_gb):
        return health
    if health.get("online") and (health.get("queue_running", 0) > 0 or health.get("queue_pending", 0) > 0):
        return health

    best_host = _max_host_gpu_free_gb()
    if best_host <= cur_free + 4.0:
        return health

    if on_status:
        on_status(f"Current GPU only has {cur_free:.1f} GB free; switching ComfyUI to a free GPU ({best_host:.1f} GB free)...")

    env = os.environ.copy()
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    subprocess.run(
        ["systemctl", "--user", "restart", "comfyui-h3.service"],
        env=env,
        check=True,
        timeout=30,
    )

    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        time.sleep(2.5)
        h = check_comfyui_health()
        if h.get("online"):
            if on_status:
                on_status(f"Switched ComfyUI to fresh GPU ({h.get('vram_free_gb')} GB free)")
            return h
    raise RuntimeError("Timed out waiting for comfyui-h3.service to come back after GPU switch")


def sync_asset_to_comfyui(src_path: Path, subfolder: str) -> str:
    """Copy asset directly into ComfyUI input dir (or upload via HTTP if running remotely)."""
    if COMFYUI_INPUT_DIR.exists():
        dst_dir = COMFYUI_INPUT_DIR / subfolder
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src_path.name
        if not dst.exists() or dst.stat().st_size != src_path.stat().st_size:
            shutil.copy2(src_path, dst)
        return f"{subfolder}/{src_path.name}"

    with open(src_path, "rb") as f:
        r = requests.post(
            f"{COMFYUI_URL}/upload/image",
            files={"image": (src_path.name, f)},
            data={"subfolder": subfolder, "overwrite": "true"},
            timeout=30,
        )
        r.raise_for_status()
        info = r.json()
        sub = info.get("subfolder", "")
        name = info["name"]
        return f"{sub}/{name}" if sub else name


def build_ref2va_workflow(
    avatar: Avatar,
    prompt_text: str,
    width: int,
    height: int,
    duration: float,
    turbo_mode: bool = True,
    steps: Optional[int] = None,
    seed: Optional[int] = None,
    filename_prefix: str = "digital_avatar/out",
    extra_ref_images: Optional[list[Path]] = None,
    extra_ref_audios: Optional[list[Path]] = None,
    guide_clip_path: Optional[Path] = None,
    guide_has_audio: bool = False,
) -> dict:
    """Build a complete ComfyUI API prompt dict for MiniMax-H3 ref2va."""
    length = snap_h3_length(duration)
    use_steps = int(steps) if steps else (4 if turbo_mode else 20)
    use_seed = int(seed) if seed is not None else random.randint(1, 2**50)
    subfolder = f"digital_avatar/{avatar.id}"

    nodes: dict[str, dict] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": H3_REF2VA_UNET,
                "weight_dtype": "default",
            },
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": H3_TEXT_ENCODER,
                "type": "minimax",
                "device": "default",
            },
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": H3_VIDEO_VAE},
        },
        "5": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": H3_AUDIO_VAE},
        },
    }

    model_ref = ["1", 0]
    if turbo_mode:
        nodes["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": H3_REF2VA_LORA,
                "strength_model": 1.0,
            },
        }
        model_ref = ["2", 0]

    ref_inputs: dict = {
        "clip": ["3", 0],
        "vae": ["4", 0],
        "audio_vae": ["5", 0],
        "prompt": prompt_text,
        "width": int(width),
        "height": int(height),
        "length": int(length),
        "ref_image_size": "match",
    }

    next_id = 30
    img_paths = [DATA_DIR / img.rel_path for img in avatar.images[:9]]
    for extra_img in (extra_ref_images or []):
        if len(img_paths) < 9:
            img_paths.append(extra_img)
    for i, img_path in enumerate(img_paths):
        nid = str(next_id)
        next_id += 1
        rel = sync_asset_to_comfyui(img_path, subfolder)
        nodes[nid] = {"class_type": "LoadImage", "inputs": {"image": rel}}
        ref_inputs[f"ref_images.ref_image_{i}"] = [nid, 0]

    for i, vid in enumerate(avatar.videos[:3]):
        vid_nid = str(next_id)
        comp_nid = str(next_id + 1)
        next_id += 2
        rel = sync_asset_to_comfyui(DATA_DIR / vid.rel_path, subfolder)
        nodes[vid_nid] = {"class_type": "LoadVideo", "inputs": {"file": rel}}
        nodes[comp_nid] = {"class_type": "GetVideoComponents", "inputs": {"video": [vid_nid, 0]}}
        ref_inputs[f"ref_videos.ref_video_{i}"] = [comp_nid, 0]
        if vid.has_audio:
            ref_inputs[f"ref_video_audios.ref_video_audio_{i}"] = [comp_nid, 1]

    aud_paths = [DATA_DIR / aud.rel_path for aud in avatar.audios[:3]]
    for extra_aud in (extra_ref_audios or []):
        if len(aud_paths) < 3:
            aud_paths.append(extra_aud)
    for i, aud_path in enumerate(aud_paths):
        nid = str(next_id)
        next_id += 1
        rel = sync_asset_to_comfyui(aud_path, subfolder)
        nodes[nid] = {"class_type": "LoadAudio", "inputs": {"audio": rel}}
        ref_inputs[f"ref_audios.ref_audio_{i}"] = [nid, 0]

    nodes["10"] = {
        "class_type": "MiniMaxH3ReferenceToVideo",
        "inputs": ref_inputs,
    }
    cond_ref = ["10", 0]
    if guide_clip_path is not None:
        guide_rel = sync_asset_to_comfyui(guide_clip_path, subfolder)
        nodes["20"] = {"class_type": "LoadVideo", "inputs": {"file": guide_rel}}
        nodes["21"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["20", 0]}}
        guide_inputs: dict = {
            "positive": ["10", 0],
            "vae": ["4", 0],
            "latent": ["10", 1],
            "image": ["21", 0],
            "frame_idx": 0,
        }
        if guide_has_audio:
            guide_inputs["audio_vae"] = ["5", 0]
            guide_inputs["audio"] = ["21", 1]
        nodes["22"] = {"class_type": "MiniMaxH3AddGuide", "inputs": guide_inputs}
        cond_ref = ["22", 0]

    nodes["11"] = {
        "class_type": "BasicGuider",
        "inputs": {"model": model_ref, "conditioning": cond_ref},
    }
    nodes["12"] = {
        "class_type": "KSamplerSelect",
        "inputs": {"sampler_name": "res_multistep"},
    }
    nodes["13"] = {
        "class_type": "BasicScheduler",
        "inputs": {
            "model": model_ref,
            "scheduler": "simple",
            "steps": use_steps,
            "denoise": 1.0,
        },
    }
    nodes["14"] = {
        "class_type": "RandomNoise",
        "inputs": {"noise_seed": use_seed},
    }
    nodes["15"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["14", 0],
            "guider": ["11", 0],
            "sampler": ["12", 0],
            "sigmas": ["13", 0],
            "latent_image": ["10", 1],
        },
    }
    nodes["16"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["15", 0], "vae": ["4", 0]},
    }
    nodes["17"] = {
        "class_type": "VAEDecodeAudio",
        "inputs": {"samples": ["15", 0], "vae": ["5", 0]},
    }
    nodes["18"] = {
        "class_type": "CreateVideo",
        "inputs": {
            "images": ["16", 0],
            "audio": ["17", 0],
            "fps": 24.0,
        },
    }
    nodes["19"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["18", 0],
            "filename_prefix": filename_prefix,
            "format": "auto",
            "codec": "auto",
        },
    }
    return nodes


def build_fl2va_continuation_workflow(
    avatar: Avatar,
    tail_clip_path: Path,
    tail_has_audio: bool,
    prompt_text: str,
    width: int,
    height: int,
    duration: float,
    turbo_mode: bool = True,
    steps: Optional[int] = None,
    seed: Optional[int] = None,
    filename_prefix: str = "digital_avatar/out_cont",
) -> dict:
    """Build a ComfyUI API workflow using MiniMax-H3 fl2va + MiniMaxH3AddGuide
    to seamlessly continue from the exact final 22 frames (video + audio) of the previous clip."""
    length = snap_h3_length(duration)
    use_steps = int(steps) if steps else (4 if turbo_mode else 20)
    use_seed = int(seed) if seed is not None else random.randint(1, 2**50)
    subfolder = f"digital_avatar/{avatar.id}"
    tail_rel = sync_asset_to_comfyui(tail_clip_path, subfolder)

    nodes: dict[str, dict] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": H3_FL2VA_UNET,
                "weight_dtype": "default",
            },
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": H3_TEXT_ENCODER,
                "type": "minimax",
                "device": "default",
            },
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": H3_VIDEO_VAE},
        },
        "5": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": H3_AUDIO_VAE},
        },
        "6": {
            "class_type": "EmptyMiniMaxH3LatentAV",
            "inputs": {
                "width": int(width),
                "height": int(height),
                "length": int(length),
            },
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["3", 0],
                "text": prompt_text,
            },
        },
        "8": {
            "class_type": "LoadVideo",
            "inputs": {"file": tail_rel},
        },
        "9": {
            "class_type": "GetVideoComponents",
            "inputs": {"video": ["8", 0]},
        },
    }

    model_ref = ["1", 0]
    if turbo_mode:
        nodes["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": H3_FL2VA_LORA,
                "strength_model": 1.0,
            },
        }
        model_ref = ["2", 0]

    guide_inputs: dict = {
        "positive": ["7", 0],
        "vae": ["4", 0],
        "latent": ["6", 0],
        "image": ["9", 0],
        "frame_idx": 0,
    }
    if tail_has_audio:
        guide_inputs["audio_vae"] = ["5", 0]
        guide_inputs["audio"] = ["9", 1]

    nodes["10"] = {
        "class_type": "MiniMaxH3AddGuide",
        "inputs": guide_inputs,
    }
    nodes["11"] = {
        "class_type": "BasicGuider",
        "inputs": {"model": model_ref, "conditioning": ["10", 0]},
    }
    nodes["12"] = {
        "class_type": "KSamplerSelect",
        "inputs": {"sampler_name": "res_multistep"},
    }
    nodes["13"] = {
        "class_type": "BasicScheduler",
        "inputs": {
            "model": model_ref,
            "scheduler": "simple",
            "steps": use_steps,
            "denoise": 1.0,
        },
    }
    nodes["14"] = {
        "class_type": "RandomNoise",
        "inputs": {"noise_seed": use_seed},
    }
    nodes["15"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["14", 0],
            "guider": ["11", 0],
            "sampler": ["12", 0],
            "sigmas": ["13", 0],
            "latent_image": ["6", 0],
        },
    }
    nodes["16"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["15", 0], "vae": ["4", 0]},
    }
    nodes["17"] = {
        "class_type": "VAEDecodeAudio",
        "inputs": {"samples": ["15", 0], "vae": ["5", 0]},
    }
    nodes["18"] = {
        "class_type": "CreateVideo",
        "inputs": {
            "images": ["16", 0],
            "audio": ["17", 0],
            "fps": 24.0,
        },
    }
    nodes["19"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["18", 0],
            "filename_prefix": filename_prefix,
            "format": "auto",
            "codec": "auto",
        },
    }
    return nodes


def run_comfy_prompt(
    workflow: dict,
    on_progress: Optional[Callable[[float, str], None]] = None,
) -> tuple[str, Path]:
    """Queue workflow on ComfyUI, track progress via WebSocket, and return (prompt_id, output_mp4_path)."""
    client_id = uuid.uuid4().hex
    ws_url = COMFYUI_URL.replace("http://", "ws://").replace("https://", "wss://") + f"/ws?clientId={client_id}"
    ws = websocket.create_connection(ws_url, timeout=15)
    try:
        r = requests.post(
            f"{COMFYUI_URL}/prompt",
            json={"prompt": workflow, "client_id": client_id},
            timeout=15,
        )
        if r.status_code != 200:
            raise RuntimeError(f"ComfyUI rejected prompt ({r.status_code}): {r.text[:600]}")
        prompt_id = r.json()["prompt_id"]

        if on_progress:
            on_progress(0.05, "Loading MiniMax-H3 ref2va models...")

        ws.settimeout(30)
        while True:
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                # Check history in case completion message was missed
                hist = requests.get(f"{COMFYUI_URL}/history/{prompt_id}", timeout=10).json()
                if prompt_id in hist:
                    break
                continue
            if not isinstance(raw, str):
                continue
            msg = json.loads(raw)
            mtype = msg.get("type")
            mdata = msg.get("data", {})
            if mdata.get("prompt_id") and mdata.get("prompt_id") != prompt_id:
                continue
            if mtype == "executing":
                node = mdata.get("node")
                if node is None:
                    break
                if on_progress:
                    labels = {
                        "1": "Loading ref2va DiT model...",
                        "2": "Applying 4-step Turbo LoRA...",
                        "3": "Loading Qwen3-VL text encoder...",
                        "10": "Encoding avatar photos, video & voice...",
                        "15": "Generating video & cloned speech...",
                        "16": "Decoding video frames...",
                        "17": "Decoding stereo speech audio...",
                        "18": "Muxing video & audio...",
                        "19": "Saving clip...",
                    }
                    on_progress(-1.0, labels.get(str(node), f"Running node {node}..."))
            elif mtype == "progress":
                val = float(mdata.get("value", 0))
                mx = max(1.0, float(mdata.get("max", 1)))
                if on_progress:
                    on_progress(0.15 + 0.75 * (val / mx), f"Denoising step {int(val)}/{int(mx)}...")
            elif mtype == "execution_error":
                exc = mdata.get("exception_message") or json.dumps(mdata)
                raise RuntimeError(f"ComfyUI execution error: {exc}")
    finally:
        ws.close()

    # Fetch output filename from SaveVideo node ("19") first, never picking LoadVideo ("input") previews
    time.sleep(0.3)
    hist = requests.get(f"{COMFYUI_URL}/history/{prompt_id}", timeout=15).json()
    entry = hist.get(prompt_id, {})
    outputs = entry.get("outputs", {})
    ordered_nodes = ([outputs["19"]] if "19" in outputs else []) + [
        v for k, v in outputs.items() if k != "19"
    ]
    for node_out in ordered_nodes:
        for key in ("images", "videos", "gifs"):
            items = node_out.get(key) or []
            for item in items:
                if item.get("type", "output") != "output":
                    continue
                fname = item.get("filename", "")
                if fname.endswith((".mp4", ".webm", ".mov", ".mkv")):
                    sub = item.get("subfolder", "")
                    local_path = COMFYUI_OUTPUT_DIR / sub / fname if sub else COMFYUI_OUTPUT_DIR / fname
                    if local_path.exists():
                        return prompt_id, local_path
                    # Remote fallback via /view
                    dl = requests.get(
                        f"{COMFYUI_URL}/view",
                        params={"filename": fname, "subfolder": sub, "type": "output"},
                        timeout=60,
                    )
                    dl.raise_for_status()
                    tmp_out = DATA_DIR / "videos" / f"raw_{prompt_id}_{fname}"
                    tmp_out.parent.mkdir(parents=True, exist_ok=True)
                    tmp_out.write_bytes(dl.content)
                    return prompt_id, tmp_out

    raise RuntimeError(f"No video output found in ComfyUI history for prompt {prompt_id}")
