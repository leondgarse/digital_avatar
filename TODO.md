# Digital Avatar Studio: work board

HeyGen-like AI avatar web app powered by MiniMax-H3 `ref2va` on ComfyUI and Gemini AI Director; service config and architecture live in `README.md`.

## Next
- [ ] **Lock down ComfyUI and add auth for Digital Avatar Studio.** Bind `comfyui-h3.service` to `127.0.0.1:8188` so clients cannot bypass FastAPI moderation, and add authentication plus rate limits on `:8190`.
  - Why: Exposing `:8188` on `0.0.0.0` lets callers skip input/output guardrails; auth ties uploads and renders to accountable users.
- [ ] **Add input moderation gate for uploads, scripts, and directions.** Implement `backend/moderation.py` to screen uploaded avatar photos/video frames (local NSFW classifier such as NudeNet or Falconsai) and script/direction text (Gemini safety or local Guard model on `llama-router :8080`) for NSFW, CSAM, fraud/impersonation, hate speech, violence, and illegal content.
  - Why: Must block abusive inputs before disk storage or GPU scheduling; raise a hard `ContentPolicyError` (HTTP 400) with no fallback to `_build_deterministic_prompt` in `backend/director.py`.
- [ ] **Add post-generation output NSFW keyframe check.** Sample 1–2 fps keyframes from rendered MP4s in `backend/app.py` before moving outputs to `videos/` and exposing `/media/videos/<job_id>.mp4`; quarantine/delete flagged clips.
  - Why: Diffusion models can still hallucinate unsafe visuals from benign-looking prompts.
- [ ] **Add consent verification for face and voice cloning.** Require a one-time spoken consent recording reading a random phrase before activating a user avatar/voice clone in multi-user deployments, verified via ASR + face embedding + speaker embedding similarity, plus minor/public-figure checks.
  - Why: Non-consensual impersonation (NCII, scams, public figures) is the primary legal risk for avatar/voice cloning apps.

## Later
- [ ] **Add provenance watermarking and audit logging.** Embed C2PA Content Credentials (`c2patool`) and/or invisible audio watermarks (e.g. AudioSeal) in `backend/media.py`, optional visible `AI Generated` badge for unverified tiers, and structured audit logs (`user_id`, `avatar_id`, script hash, moderation verdict, timestamp).
- [ ] **Add optional 1080p/fast preview presets and multi-GPU worker support.** Add a fast `768x448` preview preset in `backend/config.py` and allow parallel ComfyUI workers across free A100 GPUs.

## Done
- [x] **Build and deploy Digital Avatar Studio MVP on DGX.** Built FastAPI backend + HeyGen-style SPA (`backend/`, `frontend/`), `ref2va` + 5-frame `MiniMaxH3AddGuide` continuation, Chunk-0 `<Audio 1>` voice lock, canonical cross-clip `style_lock` + mood selector, auto GPU switching, and `digital-avatar.service` on `:8190` + PyTorch `cu130` (`cuda-compat-13-0`). — deployed on `hpc-slab-dgx1` (2026-12-21)
