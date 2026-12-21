import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

COMFYUI_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
COMFYUI_DIR = Path(os.environ.get("COMFYUI_DIR", "/mnt/raid10/gwwang/ComfyUI"))
COMFYUI_INPUT_DIR = Path(os.environ.get("COMFYUI_INPUT_DIR", str(COMFYUI_DIR / "input")))
COMFYUI_OUTPUT_DIR = Path(os.environ.get("COMFYUI_OUTPUT_DIR", str(COMFYUI_DIR / "output")))

DATA_DIR = Path(os.environ.get("AVATAR_DATA_DIR", str(BASE_DIR / "data")))
AVATARS_DIR = DATA_DIR / "avatars"
JOBS_DIR = DATA_DIR / "jobs"
VIDEOS_DIR = DATA_DIR / "videos"

# MiniMax-H3 ref2va & fl2va model filenames inside ComfyUI/models
H3_REF2VA_UNET = os.environ.get("H3_REF2VA_UNET", "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
H3_REF2VA_LORA = os.environ.get("H3_REF2VA_LORA", "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors")
H3_FL2VA_UNET = os.environ.get("H3_FL2VA_UNET", "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
H3_FL2VA_LORA = os.environ.get("H3_FL2VA_LORA", "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors")
H3_TEXT_ENCODER = os.environ.get("H3_TEXT_ENCODER", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
H3_VIDEO_VAE = os.environ.get("H3_VIDEO_VAE", "minimax_h3_sol_vae_fp16.safetensors")
H3_AUDIO_VAE = os.environ.get("H3_AUDIO_VAE", "minimax_h3_audio_vae_fp32.safetensors")

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

ASPECT_PRESETS = {
    "16:9": (960, 544),
    "16:9_hd": (1152, 640),
    "9:16": (544, 960),
    "9:16_hd": (640, 1152),
    "1:1": (736, 736),
}


def ensure_dirs() -> None:
    for d in (DATA_DIR, AVATARS_DIR, JOBS_DIR, VIDEOS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    for rc in (Path.home() / ".bashrc", Path.home() / ".zshrc"):
        if rc.exists():
            txt = rc.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"^export\s+GEMINI_API_KEY=['\"]?([^\s'\"]+)", txt, re.M)
            if m:
                return m.group(1).strip()
    return ""
