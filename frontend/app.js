const state = {
  avatars: [],
  jobs: [],
  selectedAvatarId: null,
  activeJobId: null,
  editingAvatarId: null,
  mediaRecorder: null,
  recordedChunks: [],
  recording: false,
};

const $ = (sel) => document.querySelector(sel);
const PILOT = document.documentElement.classList.contains("studio-pilot");   // a customer's pilot: the server leaves some controls out of the page
const val = (sel, none = "") => ($(sel) ? $(sel).value : none);
const on = (sel, none) => ($(sel) ? $(sel).checked : none);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function toast(msg, ms = 3200) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), ms);
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (res.status === 401 || res.redirected) {   // signed out meanwhile
    location.reload();
    throw new Error("Please sign in again");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const j = await res.json();
      detail = typeof j.detail === "string" ? j.detail : j.error || "This could not be done";
    } catch {}
    throw new Error(detail);
  }
  return res.json();
}

function switchView(name) {
  $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
}

function estimateScript(text) {
  const t = text.trim();
  if (!t) return { sec: 5, chunks: 1 };
  const cjk = (t.match(/[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]/g) || []).length;
  const nonCjk = t.replace(/[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]/g, " ");
  const words = nonCjk.split(/\s+/).filter(Boolean).length;
  const sec = Math.max(5, Math.round(cjk / 3.8 + words / 2.4 + 1));
  const chunks = Math.max(1, Math.ceil(sec / 9));
  return { sec, chunks };
}

function avatarCoverUrl(av) {
  if (av.images && av.images.length) return `api/media/${av.images[0].rel_path}`;
  if (av.videos && av.videos.length && av.videos[0].thumbnail) return `api/media/${av.videos[0].thumbnail}`;
  return null;
}

function avatarTagsSummary(av) {
  const parts = [];
  if (av.images.length) parts.push(`${av.images.length} photo${av.images.length > 1 ? "s" : ""}`);
  if (av.videos.length) parts.push(`${av.videos.length} video${av.videos.length > 1 ? "s" : ""}`);
  if (av.audios.length) parts.push(`${av.audios.length} voice`);
  return parts.length ? parts.join(" · ") : "No media yet";
}

function renderStudioAvatarStrip() {
  const el = $("#studio-avatar-strip");
  if (!state.avatars.length) {
    el.innerHTML = `<div class="st-muted st-small" style="padding:12px 4px;grid-column:1/-1;">No avatars yet. Click <b>+ New Avatar</b> to upload your photos & voice.</div>`;
    $("#selected-avatar-tags").textContent = "No avatar selected";
    return;
  }
  if (!state.selectedAvatarId || !state.avatars.some((a) => a.id === state.selectedAvatarId)) {
    state.selectedAvatarId = state.avatars[0].id;
  }
  el.innerHTML = state.avatars
    .map((av) => {
      const cover = avatarCoverUrl(av);
      const selected = av.id === state.selectedAvatarId ? "selected" : "";
      return `
        <div class="avatar-chip ${selected}" data-id="${av.id}">
          ${cover ? `<img src="${cover}" alt="${escapeHtml(av.name)}" />` : `<div class="avatar-fallback">${escapeHtml(av.name[0] || "A").toUpperCase()}</div>`}
          <div class="avatar-chip-name">${escapeHtml(av.name)}</div>
          <div class="avatar-chip-meta">${avatarTagsSummary(av)}</div>
        </div>`;
    })
    .join("");

  const cur = state.avatars.find((a) => a.id === state.selectedAvatarId);
  $("#selected-avatar-tags").textContent = cur ? `${cur.name} · ${avatarTagsSummary(cur)}` : "No avatar selected";
  $("#btn-edit-selected-avatar").classList.toggle("hidden", !cur);

  el.querySelectorAll(".avatar-chip").forEach((card) => {
    card.addEventListener("click", () => {
      state.selectedAvatarId = card.dataset.id;
      renderStudioAvatarStrip();
    });
  });
}

function renderAvatarsGrid() {
  $("#nav-avatar-count").textContent = state.avatars.length;
  const el = $("#avatars-grid");
  if (!state.avatars.length) {
    el.innerHTML = `<div class="st-card st-muted">No avatars created yet. Click <b>+ Create Avatar</b> above to clone your first avatar from photos, video, and voice.</div>`;
    return;
  }
  el.innerHTML = state.avatars
    .map((av) => {
      const cover = avatarCoverUrl(av);
      return `
        <div class="grid-card">
          <div class="grid-thumb">
            ${cover ? `<img src="${cover}" alt="${escapeHtml(av.name)}" />` : `<div class="avatar-fallback" style="width:100%;height:100%;border-radius:0;">${escapeHtml(av.name[0] || "A").toUpperCase()}</div>`}
          </div>
          <div class="grid-body">
            <div class="grid-title">${escapeHtml(av.name)}</div>
            <div class="st-muted st-small">${escapeHtml(av.description || avatarTagsSummary(av))}</div>
            <div class="st-muted st-small">${avatarTagsSummary(av)}</div>
            <div class="grid-footer">
              <button class="st-btn btn-primary btn-sm use-avatar-btn" data-id="${av.id}">Use in Studio</button>
              <button class="st-btn btn-secondary btn-sm edit-avatar-btn" data-id="${av.id}">Manage Media</button>
            </div>
          </div>
        </div>`;
    })
    .join("");

  el.querySelectorAll(".use-avatar-btn").forEach((b) =>
    b.addEventListener("click", () => {
      state.selectedAvatarId = b.dataset.id;
      renderStudioAvatarStrip();
      switchView("studio");
    })
  );
  el.querySelectorAll(".edit-avatar-btn").forEach((b) =>
    b.addEventListener("click", () => openAvatarModal(b.dataset.id))
  );
}

function renderVideosGrid() {
  $("#nav-video-count").textContent = state.jobs.length;
  const el = $("#videos-grid");
  if (!state.jobs.length) {
    el.innerHTML = `<div class="st-card st-muted">No generated videos yet. Go to <b>Create Video</b> to render your first clip.</div>`;
    return;
  }
  el.innerHTML = state.jobs
    .map((job) => {
      const thumb = job.thumbnail ? `<img src="api/media/${job.thumbnail}" alt="" />` : `<div class="st-muted st-small">${job.status}</div>`;
      const videoUrl = job.output_video ? `api/media/${job.output_video}` : "";
      return `
        <div class="grid-card">
          <div class="grid-thumb">${thumb}</div>
          <div class="grid-body">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
              <div class="grid-title" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(job.title)}</div>
              <span class="status-pill status-${job.status}">${job.status}</span>
            </div>
            <div class="st-muted st-small">${escapeHtml(job.avatar_name)} · ${job.aspect_ratio}${job.duration ? ` · ${job.duration}s` : ""}</div>
            <div><span class="model-tag" title="The model that made this video">${escapeHtml(job.model)}</span></div>
            <div class="st-muted st-small">${escapeHtml(job.message)}</div>
            ${job.speech ? `<div class="st-small ${job.speech.startsWith("Speech differs") ? "speech-bad" : "st-muted"}">${escapeHtml(job.speech)}</div>` : ""}
            <div class="grid-footer">
              ${
                videoUrl
                  ? `<button class="st-btn btn-primary btn-sm play-job-btn" data-id="${job.id}">▶ Play</button>
                     <a class="st-btn btn-secondary btn-sm" href="${videoUrl}" download="${job.id}.mp4">⬇ MP4</a>`
                  : `<button class="st-btn btn-secondary btn-sm track-job-btn" data-id="${job.id}">Track</button>`
              }
              <button class="st-btn btn-ghost st-danger btn-sm del-job-btn" data-id="${job.id}" style="margin-left:auto;">Delete</button>
            </div>
          </div>
        </div>`;
    })
    .join("");

  el.querySelectorAll(".play-job-btn, .track-job-btn").forEach((b) =>
    b.addEventListener("click", () => {
      state.activeJobId = b.dataset.id;
      renderStage();
      switchView("studio");
    })
  );
  el.querySelectorAll(".del-job-btn").forEach((b) =>
    b.addEventListener("click", async () => {
      if (!confirm("Delete this video job?")) return;
      try {
        await api(`api/jobs/${b.dataset.id}/delete`, { method: "POST" });
      } catch (e) {
        return toast(e.message, 5000);
      }
      if (state.activeJobId === b.dataset.id) state.activeJobId = null;
      await refreshJobs();
      renderStage();
    })
  );
}

function renderStage() {
  const job = state.jobs.find((j) => j.id === state.activeJobId);
  const ph = $("#stage-placeholder");
  const vid = $("#stage-video");
  const prog = $("#stage-progress");
  const acts = $("#stage-actions");

  if (!job) {
    ph.classList.remove("hidden");
    vid.classList.add("hidden");
    prog.classList.add("hidden");
    acts.classList.add("hidden");
    return;
  }

  ph.classList.add("hidden");
  if (job.status === "completed" && job.output_video) {
    prog.classList.add("hidden");
    vid.classList.remove("hidden");
    acts.classList.remove("hidden");
    const src = `api/media/${job.output_video}`;
    if (vid.getAttribute("src") !== src) {
      vid.src = src;
    }
    $("#stage-download").href = src;
    $("#stage-download").download = `${job.title.replace(/[^a-z0-9_-]/gi, "_") || job.id}.mp4`;
    $("#stage-meta").textContent = `${job.avatar_name} · ${job.width}×${job.height} · ${job.duration || "?"}s · ${job.model}${job.speech ? ` · ${job.speech}` : ""}`;
  } else if (job.status === "failed") {
    vid.classList.add("hidden");
    acts.classList.add("hidden");
    prog.classList.remove("hidden");
    $("#progress-title").textContent = "Generation Failed";
    $("#progress-fill").style.width = "100%";
    $("#progress-msg").textContent = job.error || job.message;
  } else {
    vid.classList.add("hidden");
    acts.classList.add("hidden");
    prog.classList.remove("hidden");
    $("#progress-title").textContent = `${job.status.toUpperCase()} (${Math.round((job.progress || 0) * 100)}%)`;
    $("#progress-fill").style.width = `${Math.max(5, Math.round((job.progress || 0) * 100))}%`;
    $("#progress-msg").textContent = job.message || "Working...";
  }
}

async function refreshHealth() {
  try {
    const h = await api("api/health");
    const dot = $("#health-dot");
    if (h.pilot) {
      dot.className = "st-dot " + (h.ready ? "dot-ok" : "dot-err");
      $("#health-text").textContent = h.ready ? "Ready" : "Not ready";
      $("#health-meta").textContent = h.ready ? `${h.left_today} videos left today` : "The studio is starting or paused";
      $("#input-script").maxLength = h.max_script;
      renderConsent(h.consent);
      return;
    }
    const c = h.comfyui || {};
    $("#input-engine").options[1].disabled = !h.minimax;
    dot.className = "st-dot " + (c.online && c.ref2va_ready ? "dot-ok" : c.online ? "dot-warn" : "dot-err");
    if (!c.online) {
      $("#health-text").textContent = "ComfyUI Offline";
      $("#health-meta").textContent = c.error || "Check comfyui-h3.service";
    } else if (!c.ref2va_ready) {
      $("#health-text").textContent = "Downloading ref2va...";
      $("#health-meta").textContent = "ComfyUI online · waiting for ref2va weights";
    } else {
      $("#health-text").textContent = "Engine Ready";
      const vram = c.vram_free_gb != null ? `${c.vram_free_gb}/${c.vram_total_gb} GB VRAM free` : "MiniMax-H3 ref2va";
      $("#health-meta").textContent = vram;
    }
  } catch {
    $("#health-dot").className = "st-dot dot-err";
    $("#health-text").textContent = "Backend Unreachable";
  }
}

async function refreshAvatars() {
  state.avatars = await api("api/avatars");
  renderStudioAvatarStrip();
  renderAvatarsGrid();
  if (state.editingAvatarId) {
    renderModalAssets();
  }
}

async function refreshJobs() {
  state.jobs = await api("api/jobs");
  renderVideosGrid();
  renderStage();
}

/* Pilot: whose face and voice it is, asked before anything can be uploaded */
function renderConsent(options) {
  const el = $("#consent-options");
  if (!el || el.children.length) return;
  el.innerHTML = Object.entries(options)
    .map(([kind, text]) => `<label class="consent-option"><input type="radio" name="consent" value="${kind}" /> <span>${escapeHtml(text)}</span></label>`)
    .join("");
}

function showConsent(av) {
  if (!PILOT) return;
  $("#consent-step").classList.toggle("hidden", !!av);
  $("#consent-given").classList.toggle("hidden", !av);
  $$("input[name=consent]").forEach((r) => (r.checked = false));
  if (av && av.consent) $("#consent-given").textContent = `“${av.consent.text}” Confirmed by ${av.consent.by}, ${new Date(av.consent.at).toLocaleString()}.`;
}

/* Avatar Modal */
function openAvatarModal(avatarId = null) {
  state.editingAvatarId = avatarId;
  const modal = $("#avatar-modal");
  modal.classList.remove("hidden");
  showConsent(avatarId ? state.avatars.find((a) => a.id === avatarId) : null);

  if (avatarId) {
    const av = state.avatars.find((a) => a.id === avatarId);
    $("#avatar-modal-title").textContent = `Manage Avatar: ${av?.name || ""}`;
    $("#avatar-name-input").value = av?.name || "";
    $("#avatar-desc-input").value = av?.description || "";
    $("#avatar-create-step").classList.add("hidden");
    $("#avatar-assets-step").classList.remove("hidden");
    $("#btn-delete-avatar").classList.remove("hidden");
    renderModalAssets();
  } else {
    $("#avatar-modal-title").textContent = "Create New Avatar";
    $("#avatar-name-input").value = "";
    $("#avatar-desc-input").value = "";
    $("#avatar-create-step").classList.remove("hidden");
    $("#avatar-assets-step").classList.add("hidden");
    $("#btn-delete-avatar").classList.add("hidden");
  }
}

function closeAvatarModal() {
  $("#avatar-modal").classList.add("hidden");
  state.editingAvatarId = null;
}

function renderModalAssets() {
  const av = state.avatars.find((a) => a.id === state.editingAvatarId);
  if (!av) return;

  $("#modal-images-list").innerHTML = av.images.length
    ? av.images
        .map(
          (im, i) => `
          <div class="asset-thumb">
            <img src="api/media/${im.rel_path}" />
            <span class="asset-tag">Pic ${i + 1}</span>
            <button class="asset-del" data-aid="${im.id}">✕</button>
          </div>`
        )
        .join("")
    : `<span class="st-muted st-small">No photos uploaded yet.</span>`;

  $("#modal-videos-list").innerHTML = av.videos.length
    ? av.videos
        .map(
          (v, i) => `
          <div class="asset-thumb">
            <img src="api/media/${v.thumbnail}" />
            <span class="asset-tag">Vid ${i + 1} (${v.duration || "?"}s)</span>
            <button class="asset-del" data-aid="${v.id}">✕</button>
          </div>`
        )
        .join("")
    : `<span class="st-muted st-small">No reference videos uploaded.</span>`;

  $("#modal-audios-list").innerHTML = av.audios.length
    ? av.audios
        .map(
          (a, i) => `
          <div class="audio-item">
            <span class="st-small"><strong>Voice ${i + 1}</strong> (${a.duration || "?"}s)</span>
            <audio controls src="api/media/${a.rel_path}"></audio>
            <button class="st-btn btn-ghost st-danger btn-xs asset-del-btn" data-aid="${a.id}">✕</button>
          </div>`
        )
        .join("")
    : `<span class="st-muted st-small">No voice clips uploaded (optional — upload or record 3–15s of speech to clone voice).</span>`;

  $$("#avatar-modal .asset-del, #avatar-modal .asset-del-btn").forEach((btn) =>
    btn.addEventListener("click", async () => {
      try {
        await api(`api/avatars/${av.id}/assets/${btn.dataset.aid}/delete`, { method: "POST" });
      } catch (e) {
        return toast(e.message, 5000);
      }
      await refreshAvatars();
      toast("Asset removed");
    })
  );
}

async function uploadAssets(kind, files) {
  if (!state.editingAvatarId || !files.length) return;
  for (const file of files) {
    const fd = new FormData();
    fd.append("kind", kind);
    fd.append("file", file);
    toast(`Uploading ${file.name}...`);
    try {
      await api(`api/avatars/${state.editingAvatarId}/assets`, { method: "POST", body: fd });
      await refreshAvatars();
      toast(`Added ${file.name}`);
    } catch (e) {
      toast(`Upload failed: ${e.message}`, 5000);
    }
  }
}

async function toggleVoiceRecording() {
  const btn = $("#btn-record-voice");
  if (!state.recording) {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      state.recordedChunks = [];
      state.mediaRecorder = new MediaRecorder(stream);
      state.mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) state.recordedChunks.push(e.data);
      };
      state.mediaRecorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(state.recordedChunks, { type: "audio/webm" });
        const file = new File([blob], `voice_${Date.now()}.webm`, { type: "audio/webm" });
        await uploadAssets("audio", [file]);
      };
      state.mediaRecorder.start();
      state.recording = true;
      btn.textContent = "⏹ Stop Recording";
      toast("Recording voice... speak for 3–12 seconds, then click Stop.");
    } catch (e) {
      toast(`Microphone error: ${e.message}`, 4000);
    }
  } else {
    state.mediaRecorder.stop();
    state.recording = false;
    btn.textContent = "🎙 Record Voice";
  }
}

function escapeHtml(s) {
  return String(s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* Wire Events */
$$(".nav-item").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
$("#btn-quick-new-avatar").addEventListener("click", () => openAvatarModal(null));
$("#btn-edit-selected-avatar").addEventListener("click", () => {
  if (state.selectedAvatarId) openAvatarModal(state.selectedAvatarId);
});
$("#btn-open-create-avatar").addEventListener("click", () => openAvatarModal(null));
$("#btn-close-avatar-modal").addEventListener("click", closeAvatarModal);
$("#btn-done-avatar-modal").addEventListener("click", async () => {
  if (state.editingAvatarId) {
    const fd = new FormData();
    fd.append("name", $("#avatar-name-input").value.trim());
    fd.append("description", $("#avatar-desc-input").value.trim());
    await api(`api/avatars/${state.editingAvatarId}/update`, { method: "POST", body: fd });
    await refreshAvatars();
  }
  closeAvatarModal();
});

$("#btn-save-avatar-meta").addEventListener("click", async () => {
  const name = $("#avatar-name-input").value.trim();
  if (!name) return toast("Please enter an avatar name");
  const fd = new FormData();
  fd.append("name", name);
  fd.append("description", $("#avatar-desc-input").value.trim());
  if (PILOT) {
    const said = $("input[name=consent]:checked");
    if (!said) return toast("First say whose face and voice this is");
    fd.append("consent", said.value);
  }
  let av;
  try {
    av = await api("api/avatars", { method: "POST", body: fd });
  } catch (e) {
    return toast(e.message, 5000);
  }
  state.selectedAvatarId = av.id;
  await refreshAvatars();
  openAvatarModal(av.id);
  toast(`Created avatar "${av.name}" — now upload photos, video, or voice!`);
});

$("#btn-delete-avatar").addEventListener("click", async () => {
  if (!state.editingAvatarId || !confirm("Delete this avatar and all its uploaded assets?")) return;
  try {
    await api(`api/avatars/${state.editingAvatarId}/delete`, { method: "POST" });
  } catch (e) {
    return toast(e.message, 5000);
  }
  closeAvatarModal();
  await refreshAvatars();
  toast("Avatar deleted");
});

$("#upload-image-input").addEventListener("change", (e) => {
  uploadAssets("image", Array.from(e.target.files || []));
  e.target.value = "";
});
$("#upload-video-input").addEventListener("change", (e) => {
  uploadAssets("video", Array.from(e.target.files || []));
  e.target.value = "";
});
$("#upload-audio-input").addEventListener("change", (e) => {
  uploadAssets("audio", Array.from(e.target.files || []));
  e.target.value = "";
});
$("#btn-record-voice").addEventListener("click", toggleVoiceRecording);

$("#input-script").addEventListener("input", (e) => {
  const est = estimateScript(e.target.value);
  $("#script-est").textContent = `~${est.sec}s · ${est.chunks} clip${est.chunks > 1 ? "s" : ""}`;
});

$$("#direction-presets .chip").forEach((c) =>
  c.addEventListener("click", () => {
    $("#input-direction").value = c.dataset.dir;
  })
);

$("#btn-clear-preview").addEventListener("click", () => $("#prompt-preview-box").classList.add("hidden"));

if ($("#btn-enhance")) $("#btn-enhance").addEventListener("click", async () => {
  if (!state.selectedAvatarId) return toast("Select an avatar first");
  const btn = $("#btn-enhance");
  btn.disabled = true;
  btn.textContent = "✨ Directing...";
  try {
    const durVal = $("#input-duration").value;
    const res = await api("api/prompt/enhance", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        avatar_id: state.selectedAvatarId,
        script: $("#input-script").value,
        direction: $("#input-direction").value,
        mood: $("#input-mood").value,
        aspect_ratio: $("#input-aspect").value,
        duration: durVal ? Number(durVal) : null,
      }),
    });
    $("#prompt-preview-label").textContent = `${res.used_gemini ? "Gemini Director" : "Auto Plan"} · ${res.chunks.length} clip(s) · ${res.tag_summary}`;
    const lockHtml = res.style_lock
      ? `<div class="preview-chunk" style="border-color:var(--accent);"><strong>🔒 Locked Style &amp; Mood (Shared Across All Clips)</strong>\n${escapeHtml(res.style_lock)}</div>`
      : "";
    $("#prompt-preview-content").innerHTML =
      lockHtml +
      res.chunks
        .map(
          (c) => `<div class="preview-chunk"><strong>Clip ${c.index + 1} (${c.duration}s)</strong>\n${escapeHtml(c.prompt)}</div>`
        )
        .join("");
    $("#prompt-preview-box").classList.remove("hidden");
  } catch (e) {
    toast(`Prompt preview failed: ${e.message}`, 4000);
  } finally {
    btn.disabled = false;
    btn.textContent = "✨ Preview AI Prompt";
  }
});

$("#btn-generate").addEventListener("click", async () => {
  if (!state.selectedAvatarId) return toast("Create and select an avatar first");
  const durVal = val("#input-duration");
  const seedVal = val("#input-seed");
  const btn = $("#btn-generate");
  btn.disabled = true;
  try {
    const job = await api("api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        avatar_id: state.selectedAvatarId,
        title: $("#input-title").value,
        script: $("#input-script").value,
        direction: $("#input-direction").value,
        mood: $("#input-mood").value,
        aspect_ratio: $("#input-aspect").value,
        duration: durVal ? Number(durVal) : null,
        engine: val("#input-engine", "local"),
        check_speech: on("#input-check", true),
        turbo_mode: on("#input-turbo", true),
        use_gemini: on("#input-gemini", true),
        upscale_1080p: $("#input-upscale").checked,
        seed: seedVal ? Number(seedVal) : null,
      }),
    });
    state.activeJobId = job.id;
    toast("Video generation queued!");
    await refreshJobs();
    refreshHealth();
  } catch (e) {
    toast(e.message, 5000);
  } finally {
    btn.disabled = false;
  }
});

$("#btn-refresh-jobs").addEventListener("click", refreshJobs);

/* The paid API takes no steps, seed or director: grey out what it does not use, and say what leaves the server. */
function syncEngine() {
  const paid = $("#input-engine").value === "minimax";
  $("#engine-note").classList.toggle("hidden", !paid);
  ["#input-turbo", "#input-gemini", "#input-seed"].forEach((q) => ($(q).disabled = paid));
}
if ($("#input-engine")) {
  $("#input-engine").addEventListener("change", syncEngine);
  syncEngine();
}

/* Init & Polling */
async function init() {
  await Promise.all([refreshHealth(), refreshAvatars(), refreshJobs()]);
  if (state.jobs.length && !state.activeJobId) {
    state.activeJobId = state.jobs[0].id;
    renderStage();
  }
  setInterval(async () => {
    const hasActive = state.jobs.some((j) => !["completed", "failed"].includes(j.status));
    if (hasActive) await refreshJobs();
  }, 2500);
  setInterval(refreshHealth, 15000);
}

init();
