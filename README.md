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

## As a customer's pilot (`STUDIO_PILOT=1`)
A second copy of the same code, `deploy/digital-avatar-pilot.service`, with its own data folder
(`/mnt/raid10/gwwang/studio_pilot/data`). It listens on a socket only; case-demos opens an SSH tunnel to it and serves it, signed in, at
`/pilots/avatar-studio/`. What pilot mode does (`backend/pilot.py`, `backend/screening.py`):

- **Who:** every request needs the gateway's `X-Sv-User` and `X-Sv-Role`. All accounts given the pilot share its avatars and videos.
- **Consent:** an avatar is made only after saying whose face and voice it is (me, someone who agreed, not a real person). The answer,
  account and time are kept on the avatar; `data/events.jsonl` logs who created, uploaded, generated and deleted what (no scripts).
- **Content:** uploaded pictures and videos and each finished video go through a small classifier on the CPU (`NSFW_MODEL_DIR`,
  Falconsai/nsfw_image_detection; refused at 0.9, for a video two frames). The script and the direction are judged by the planner's
  model. A check that cannot run stops the request. Voices are not screened, and nothing proves that a person really agreed.
- **What leaves the server:** the script, the direction and the title, to the planner's API. No picture, voice or notes. The paid MiniMax API is off.
- **Limits:** `PILOT_VIDEOS_PER_DAY` 40, `PILOT_MAX_WAITING` 5, `PILOT_MAX_SCRIPT` 1200 characters, `PILOT_MAX_UPLOAD_MB` 100.
- **Files:** the copies ComfyUI keeps of a pilot's uploads and clips are deleted after each video; deleting an avatar deletes its uploads.
  Its finished videos are deleted in the library.
- **Turns:** both studios share one ComfyUI. A lock file lets one video render at a time, whichever studio it comes from.

Neither ComfyUI (`:8188`) nor the team studio (`:8190`) has a sign-in; both listen on 127.0.0.1 only. For ComfyUI's own page use `ssh -L 8188:localhost:8188 a100`.

The pilot page loads case-demos' `site.css`, `prefs.js` and `site.js` for the banner and the theme (`html.studio-pilot` in `styles.css` maps
the colours); the team studio keeps its own dark look. A new class name must not exist in `site.css`: use `st-`.
