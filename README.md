# Digital Avatar Studio (MiniMax-H3 `ref2va`)

A HeyGen-like local AI avatar web application powered by **MiniMax-H3 `ref2va`** (via ComfyUI) and **Gemini AI Director**.

## Features
- **My Avatars:** Create reusable avatar profiles by uploading 1–9 photos, 1–3 reference videos (auto-normalized to 24 fps), and 1–3 voice clips (upload or record directly from your browser mic).
- **Script + Direction Studio:** Write what your avatar should say and direct each generation's scene, wardrobe, camera, and emotion.
- **Gemini AI Director:** Automatically binds `<Picture i> / <Video k> / <Audio j>` tags, enriches your direction prompt, and splits long scripts (>10s) into chunks that stitch seamlessly via `ffmpeg`.
- **4-Step Turbo LoRA & Optional 1080p Upscale:** Fast generation on a single 40 GB A100 with ComfyUI's 300s idle VRAM auto-unload.
- **MiniMax H3 paid API (optional):** "Made by" in the settings sends one take of up to 15 s to MiniMax instead of our GPU (about $0.08/s, 5 minutes). The avatar's photo and voice leave the server, so it is never the default. Key: `~/.config/digital_avatar/minimax_key` (mode 600) or `MINIMAX_API_KEY`. `MINIMAX_DAILY_SEC` (150) caps a day's use, counted in `data/minimax_usage.json`.
- **Speech check:** each clip is transcribed on the CPU (`backend/speech.py`, Qwen3-ASR 1.7B in `ASR_MODEL_DIR`) and compared with its script. Words added at the end are cut; other wrong words get a new render, twice at most (`SPEECH_RETRIES`), and the best take is kept. The verdict is on the video. Videos from the paid API are checked but never rendered again by themselves.
- **Each video names the model that made it**, in the library and under the player.

## Running on DGX (`ssh a100`)
The service runs as a systemd user unit on `:8190` backed by `comfyui-h3.service` (`:8188`):
```bash
systemctl --user status digital-avatar.service
```
Access from your local machine via SSH port forwarding:
```bash
ssh -L 8190:localhost:8190 a100
```
Then open `http://localhost:8190`.
