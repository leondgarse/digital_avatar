# Digital Avatar Studio: work board

HeyGen-like AI avatar web app powered by MiniMax-H3 `ref2va` on ComfyUI and Gemini AI Director; service config and architecture live in `README.md`.

## Next

- [ ] **MiniMax API: scripts over 15 s.** Split a long script into takes and join them, as for our own renders; offer the API when no GPU has 26 GB free. Uploads are stored in the United States with no fixed deletion date (privacy policy, 22 Dec; the note by "Made by" says so); it gives no promise not to train on them.

## Waiting

## Later
- [ ] **Add provenance watermarking; audit logging in the team studio.** The pilot already logs who created, uploaded, made and deleted what (`events.jsonl`, `bbd754c`), without script hashes. Embed C2PA Content Credentials (`c2patool`) and/or invisible audio watermarks (e.g. AudioSeal) in `backend/media.py`, optional visible `AI Generated` badge for unverified tiers, and structured audit logs (`user_id`, `avatar_id`, script hash, moderation verdict, timestamp).
- [ ] **Add optional 1080p/fast preview presets and multi-GPU worker support.** Add a fast `768x448` preview preset in `backend/config.py` and allow parallel ComfyUI workers across free A100 GPUs.

## Done
- [x] **Team studio on :8190 has no sign-in.** Anyone on the internal network can open it and see our own test faces and voices. The pilot copy does not depend on it. — 127.0.0.1 in digital-avatar.service on a100 (2026-12-23) (2026-12-23)
  - Next: `--host 127.0.0.1` in `digital-avatar.service`, then `ssh -L 8190:localhost:8190 a100`.
- [x] **Closed ports and separate files (before a customer uses it).** Decided 23 Dec: the login comes from case-demos' Pilots page, so the studio needs no accounts of its own. All of it waits until the customer wants to go on; what the pilot page needs is in case-demos `TODO.md`. — bbd754c: :8188 on 127.0.0.1, the pilot's own service, socket and data folder; :8190 (the team's studio) still open inside the network (2026-12-23) (2026-12-23)
  - Next: `:8188` on `127.0.0.1`, `:8190` open only to that gateway (both answer anyone on the internal network now); a second studio with its own empty `AVATAR_DATA_DIR` for the customer (a copy like that made the 23 Dec recording); `/media` serves only avatars and videos, not the whole data folder (`minimax_usage.json` included); a rate limit.
  - Files kept apart per person only if the customer's own staff must not see each other's.
- [x] **Consent step for faces and voices (before a customer uses it).** First version: on upload, the user confirms that the person agreed, kept with the avatar (who, when), and again before a real person goes to the paid API. Then require a one-time spoken consent recording reading a random phrase before activating a user avatar/voice clone in multi-user deployments, verified via ASR + face embedding + speaker embedding similarity, plus minor/public-figure checks. — bbd754c, pilot mode: asked before uploads, kept with account and time (2026-12-23) (2026-12-23)
  - Why: Non-consensual impersonation (NCII, scams, public figures) is the primary legal risk for avatar/voice cloning apps.
- [x] **Add post-generation output NSFW keyframe check.** Sample 1–2 fps keyframes from rendered MP4s in `backend/app.py` before moving outputs to `videos/` and exposing `/media/videos/<job_id>.mp4`; quarantine/delete flagged clips. — bbd754c, pilot mode only: one frame a second of each finished video (2026-12-23) (2026-12-23)
  - Why: Diffusion models can still hallucinate unsafe visuals from benign-looking prompts.
- [x] **Add input moderation gate for uploads, scripts, and directions.** Implement `backend/moderation.py` to screen uploaded avatar photos/video frames (local NSFW classifier such as NudeNet or Falconsai) and script/direction text (Gemini safety or local Guard model on `llama-router :8080`) for NSFW, CSAM, fraud/impersonation, hate speech, violence, and illegal content. — bbd754c, pilot mode only: pictures and videos on our CPU, script and direction by the planner's model (2026-12-23) (2026-12-23)
  - Why: Must block abusive inputs before disk storage or GPU scheduling; raise a hard `ContentPolicyError` (HTTP 400) with no fallback to `_build_deterministic_prompt` in `backend/director.py`.
- [x] **Speech check: a real second take, and one-word doubts.** The new render on our GPU has only run with a stand-in renderer (all GPUs were full on 22 Dec). One clip judged clean by another run of the same recogniser had "clip" heard as "excerpt": a single changed word may be the check's mistake, and costs a render. — 9e9f123: five real renders on our GPU, two needed retakes; one changed word is heard again first (2026-12-23)
  - Next: with a free GPU, render the 32-word studio script a few times and count takes and time; hear a clip again (its sentence alone) before rendering again for one changed word.
- [x] **Check each clip's speech against the script.** After a render, transcribe the clip, compare it with its script, cut extra words at the end, and render again when words are missing, added or repeated (at most twice, then say so on the video). — 6fd2297: checked on 20 videos and one live API run (2026-12-22)
  - Why: 22 Dec, our GPU, one 32-word English script, three seeds: one clean, one with an added sentence at the end, one with two words repeated. Clip lengths and prompts are already tightened (`c987e33`, `f5e58ee`). MiniMax's API said every word right in 4 of 4.
  - Next: pick the speech recognition this server can reach, on our own machines, since clips can carry a real person's voice; keep the transcript on the job.
- [x] **MiniMax H3 paid API as a second renderer; each video names its model.** One take of up to 15 s, 150 s a day, never the default, a note on what leaves the server; videos with black bars are flagged. — 575a688, 525b67b, b46bc42 (2026-12-22)
- [x] **Build and deploy Digital Avatar Studio MVP on DGX.** Built FastAPI backend + HeyGen-style SPA (`backend/`, `frontend/`), `ref2va` + 5-frame `MiniMaxH3AddGuide` continuation, Chunk-0 `<Audio 1>` voice lock, canonical cross-clip `style_lock` + mood selector, auto GPU switching, and `digital-avatar.service` on `:8190` + PyTorch `cu130` (`cuda-compat-13-0`). — deployed on `hpc-slab-dgx1` (2026-12-21)
