"use strict";
/* AVSync UI — talks to the Python Api either via pywebview (Windows desktop)
   or via HTTP POST /api/<method> (browser/dev server). Same method names. */

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

const nativeApi = () => (window.pywebview && window.pywebview.api) || null;

async function callApi(method, kwargs = {}, positional = []) {
  const api = nativeApi();
  if (api && typeof api[method] === "function") {
    return await api[method](...positional);
  }
  const res = await fetch("/api/" + method, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(kwargs),
  });
  return await res.json();
}

let BOOT = null;
let job = null;
let pollTimer = null;
let wizDlTimer = null;
let modelDlTimer = null;
let selectedProfile = "balanced";
const EMOTION_EMOJI = { happy: "😊", angry: "😠", sad: "😢", fearful: "😨", surprised: "😮", calm: "😌", neutral: "😐" };
const STAGES = [
  ["extract", "📦 Extract"], ["asr", "🎧 Listen"], ["speakers", "🗣️ Speakers"],
  ["emotion", "❤️ Emotions"], ["translate", "🌍 Translate"], ["review", "✏️ Review"],
  ["tts", "🎙️ Voices"], ["mix", "🎚️ Mix & mux"], ["done", "✅ Done"],
];
const wizard = { step: 0, target: "de", profile: "balanced", selections: new Set(), downloadIds: [], started: false };

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function fmtTime(sec) {
  sec = Math.max(0, sec || 0);
  const m = Math.floor(sec / 60), s = sec - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}
function fmtSize(mb) {
  if (!mb) return "included";
  return mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${Math.round(mb)} MB`;
}
function toast(msg, isError = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.toggle("error", isError);
  t.classList.remove("hidden");
  clearTimeout(t._hide);
  t._hide = setTimeout(() => t.classList.add("hidden"), 4500);
}
function compById(id) { return (BOOT.components || []).find((c) => c.id === id); }
function displaySize(comp) {
  if (comp.id === "asr-model") {
    const p = (BOOT.profiles || {})[wizard.profile] || (BOOT.profiles || {}).balanced;
    return p ? p.model_size_mb : comp.size_mb;
  }
  return comp.size_mb;
}
function selectedTotalMb() {
  let total = 0;
  for (const c of BOOT.components || []) {
    if (c.locked || wizard.selections.has(c.id)) total += displaySize(c) || 0;
  }
  return total;
}

/* ================= tabs ================= */
function gotoTab(name) {
  $$(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab-page").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
}
$$(".tab-btn").forEach((b) => b.addEventListener("click", () => gotoTab(b.dataset.tab)));
$$("[data-goto]").forEach((b) => b.addEventListener("click", () => gotoTab(b.dataset.goto)));

/* ================= bootstrap ================= */
async function init() {
  BOOT = await callApi("get_bootstrap");
  if (!BOOT || !BOOT.ok) throw new Error("bootstrap failed");
  selectedProfile = BOOT.settings.profile || BOOT.recommended_profile || "balanced";
  wizard.profile = BOOT.first_run_done ? selectedProfile : (BOOT.recommended_profile || selectedProfile);
  wizard.target = BOOT.settings.target_lang || "de";
  wizard.selections = new Set((BOOT.components || []).filter((c) => c.default_selected).map((c) => c.id));

  // badges
  const hw = BOOT.hardware;
  $("#hwBadge.textContent" in {} ? "#hwBadge" : "#hwBadge").textContent =
    `${hw.cpu_cores_logical} threads · ${Math.round((hw.ram_total_mb || 0) / 1024)} GB RAM`;
  $("#ffmpegBadge").textContent = BOOT.ffmpeg_found ? "FFmpeg ✓" : "FFmpeg → Models tab";
  $("#demoBadge").classList.toggle("hidden", !BOOT.demo_mode);
  $("#demoBtn").classList.toggle("hidden", !BOOT.demo_mode);
  $("#demoBtn2").classList.toggle("hidden", !BOOT.demo_mode);

  // language selects
  const srcSel = $("#sourceLang");
  srcSel.innerHTML = `<option value="auto">Auto-detect (recommended)</option>` +
    BOOT.languages.map((l) => `<option value="${l[0]}">${esc(l[1])}</option>`).join("");
  const tgtSel = $("#targetLang");
  tgtSel.innerHTML = BOOT.languages.map((l) => `<option value="${l[0]}">${esc(l[1])}</option>`).join("");
  srcSel.value = BOOT.settings.source_lang || "auto";
  tgtSel.value = BOOT.settings.target_lang || "de";
  tgtSel.addEventListener("change", async () => {
    await callApi("save_settings", { patch: { target_lang: tgtSel.value } }, [{ target_lang: tgtSel.value }]);
    BOOT = await callApi("get_bootstrap");
    renderModels();
    updateEmotionHdState();
    updateDirectmlState();
  });

  paintCreateProfiles();

  const rec = BOOT.recommendation;
  $("#hwExplain").textContent =
    `${hw.cpu_name} · ${hw.gpu_name} · ${hw.ram_total_mb ? Math.round(hw.ram_total_mb / 1024) + " GB RAM" : ""}. ` +
    `${rec.reason} ${rec.warnings.join(" ")}`;
  updateEmotionHdState();

  // settings form
  $("#setThreads").value = BOOT.settings.threads || 0;
  $("#setLoudness").value = String(BOOT.settings.loudness_lufs || -16);
  $("#bgMode").value = BOOT.settings.background_mode || "voice_only";
  $("#translatorSel").value = BOOT.settings.translator || "argos";
  $("#embedSubs").checked = BOOT.settings.embed_subtitles !== false;
  $("#diarizationChk").checked = BOOT.settings.diarization !== false;
  $("#emotionHdChk").checked = BOOT.settings.emotion_hd !== false;
  $("#directmlChk").checked = BOOT.settings.acceleration === "directml";
  $("#vulkanChk").checked = BOOT.settings.acceleration === "vulkan";
  $("#vulkanAdapter").value = String(BOOT.settings.vulkan_adapter || 0);
  updateDirectmlState();
  ["bgMode", "translatorSel", "embedSubs", "diarizationChk", "emotionHdChk", "directmlChk", "vulkanChk"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", clearPresetVisual);
  });
  $("#directmlChk").addEventListener("change", () => {
    if ($("#directmlChk").checked) $("#vulkanChk").checked = false;
    updateDirectmlState();
  });
  $("#vulkanChk").addEventListener("change", () => {
    if ($("#vulkanChk").checked) $("#directmlChk").checked = false;
    updateDirectmlState();
  });
  renderCalibration();

  renderModels();
  renderRecent();
  buildStepper();

  if (!BOOT.first_run_done) {
    $("#wizard").classList.remove("hidden");
    renderWizard();
  }
  if (BOOT.demo_mode) {
    const hd = compById("sensevoice-hd");
    if (hd) $("#emotionHdState").textContent = hd.installed ? "Emotion HD pack installed ✓" : "Get even better labels with the Emotion HD pack in Models.";
  }
}

function updateEmotionHdState() {
  const hd = compById("sensevoice-hd");
  const el = $("#emotionHdState");
  if (hd && el) el.textContent = hd.installed ? "SenseVoice HD labels are active ✓" : "Tip: the Emotion HD pack (Models tab) makes labels smarter for EN/ZH/JA/KO audio.";
}

function updateVulkanDeviceDiagnostics(status, vulkan) {
  const el = $("#vulkanDevices");
  if (!el) return;
  if (!vulkan.checked) { el.textContent = ""; return; }
  const devices = Array.isArray(status.ep_devices) ? status.ep_devices : [];
  if (!devices.length) {
    el.textContent = status.requested === "vulkan"
      ? "No physical WebGPU EP devices reported."
      : "Save or start to probe Vulkan devices.";
    return;
  }
  const lines = devices.map((device, index) => {
    const hardware = device.hardware || {};
    const metadata = hardware.metadata || {};
    const dxgi = metadata.DxgiAdapterNumber
      ? ` · DXGI adapter ${metadata.DxgiAdapterNumber}` : "";
    return `#${index}: ${hardware.vendor || device.ep_vendor || "unknown GPU"} · type ${hardware.type || "unknown"} · vendor ID ${hardware.vendor_id ?? "?"} · device ID ${hardware.device_id ?? "?"}${dxgi}`;
  });
  el.textContent = lines.join("\n") + "\nDawn adapter mapping: unverified";
}

function updateAccelerationStates() {
  const directmlEl = $("#directmlState");
  const directml = $("#directmlChk");
  const vulkanEl = $("#vulkanState");
  const vulkan = $("#vulkanChk");
  if (!directmlEl || !directml || !vulkanEl || !vulkan || !BOOT) return;
  const status = BOOT.acceleration || {};
  const saved = status.requested || "cpu";

  if (directml.checked) {
    if (status.active && saved === "directml") {
      directmlEl.textContent = "DirectML requested for Kokoro; CPU fallback is available.";
    } else if (saved === "directml" && status.eligible && status.provider_available) {
      directmlEl.textContent = "DirectML will be used for Kokoro when you start; CPU fallback remains available.";
    } else if (saved === "directml") {
      directmlEl.textContent = `DirectML requested, but ${status.message || "it is not available"} CPU will be used.`;
    } else {
      directmlEl.textContent = "DirectML selected for Kokoro; availability is checked when you save or start. CPU fallback remains available.";
    }
  } else if (saved === "directml") {
    directmlEl.textContent = "CPU/Vulkan mode selected; DirectML will be disabled when you save or start.";
  } else {
    directmlEl.textContent = "CPU mode (default). DirectML is optional for Kokoro only.";
  }
  directml.title = directmlEl.textContent;

  if (vulkan.checked) {
    if (status.active && saved === "vulkan") {
      vulkanEl.textContent = "Experimental Vulkan/WebGPU requested for Kokoro; CPU fallback is available. Hardware validation is still required.";
    } else if (saved === "vulkan") {
      vulkanEl.textContent = `Vulkan/WebGPU requested, but ${status.message || "it is not available"} CPU will be used.`;
    } else {
      vulkanEl.textContent = "Experimental Windows source prototype; availability is checked when you save or start. CPU fallback remains available.";
    }
  } else if (saved === "vulkan") {
    vulkanEl.textContent = "CPU/DirectML mode selected; Vulkan/WebGPU will be disabled when you save or start.";
  } else {
    vulkanEl.textContent = "Optional experimental Vulkan/WebGPU for Kokoro; not included in the default Windows package.";
  }
  vulkan.title = vulkanEl.textContent;
  updateVulkanDeviceDiagnostics(status, vulkan);
}

// Keep the existing refresh call sites working while updating both controls.
function updateDirectmlState() {
  updateAccelerationStates();
}

let applyingPreset = false;
function renderPresets() {
  const row = $("#presetRow");
  if (!row || !BOOT) return;
  const current = (BOOT.settings && BOOT.settings.preset) || "standard";
  row.innerHTML = (BOOT.presets || []).map((p) =>
    `<button type="button" class="preset-chip ${p.id === current ? "active" : ""}" data-preset="${p.id}" title="${esc(p.description)}">
      <span class="p-icon">${p.icon}</span><span class="p-label">${esc(p.label)}</span><span class="p-desc">${esc(p.description)}</span>
    </button>`).join("");
  row.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => applyPreset(b.dataset.preset)));
}
async function applyPreset(name) {
  const p = (BOOT.presets || []).find((x) => x.id === name);
  if (!p) return;
  const v = p.values;
  applyingPreset = true;
  if (v.profile) { selectedProfile = v.profile; paintCreateProfiles(); }
  if (v.background_mode) $("#bgMode").value = v.background_mode;
  if (v.translator) $("#translatorSel").value = v.translator;
  if (typeof v.embed_subtitles === "boolean") $("#embedSubs").checked = v.embed_subtitles;
  if (typeof v.diarization === "boolean") $("#diarizationChk").checked = v.diarization;
  if (typeof v.emotion_hd === "boolean") $("#emotionHdChk").checked = v.emotion_hd;
  const patch = { preset: name, loudness_lufs: v.loudness_lufs, background_mode: v.background_mode, translator: v.translator, embed_subtitles: v.embed_subtitles, diarization: v.diarization, emotion_hd: v.emotion_hd, profile: v.profile };
  await callApi("save_settings", { patch }, [patch]);
  BOOT.settings = { ...(BOOT.settings || {}), ...patch };
  if (v.loudness_lufs != null) $("#setLoudness").value = String(v.loudness_lufs);
  applyingPreset = false;
  renderPresets();
  toast(`${p.icon} ${p.label} preset applied.`);
}
function clearPresetVisual() {
  if (applyingPreset) return;
  $$("#presetRow .preset-chip").forEach((c) => c.classList.remove("active"));
}
function renderCalibration() {
  const el = $("#calibrationInfo");
  if (!el || !BOOT) return;
  const cal = (BOOT.settings && BOOT.settings.calibrated_cps) || {};
  const entries = Object.entries(cal);
  el.innerHTML = entries.length
    ? "🎚️ Learned speaking rates (used to fit translations to the timing):<br>" +
      entries.map(([k, v]) => `• ${esc((k.split("|")[0] || k))} (${esc(k.split("|")[1] || "")}) — ${v} chars/s`).join("<br>")
    : "🎚️ Learned speaking rates will appear here after your first render — AVSync tunes future translations to each voice's natural speed.";
}
function paintCreateProfiles() {
  if (!BOOT) return;
  renderProfileCards($("#profileCards"), selectedProfile, (p) => {
    selectedProfile = p;
    callApi("save_settings", { patch: { profile: p } }, [{ profile: p }]);
    paintCreateProfiles();
  });
}
function renderProfileCards(container, current, onPick) {
  const order = ["light", "balanced", "quality"];
  container.innerHTML = order.map((key) => {
    const p = BOOT.profiles[key];
    const rec = BOOT.recommended_profile === key;
    return `<div class="profile-card ${key === current ? "selected" : ""}" data-profile="${key}">
      ${rec ? '<span class="rec">RECOMMENDED</span>' : ""}
      <h4>${esc(p.label)}</h4>
      <p>${esc(p.description)}</p>
      <p style="margin-top:6px">Whisper “${esc(p.whisper_model)}” · ~${fmtSize(p.model_size_mb)} download · ~${(p.ram_mb / 1024).toFixed(1)} GB while listening</p>
    </div>`;
  }).join("");
  container.querySelectorAll(".profile-card").forEach((c) => {
    c.addEventListener("click", () => onPick(c.dataset.profile));
  });
}

/* ================= stepper / progress ================= */
function buildStepper() {
  $("#stepper").innerHTML = STAGES.map(([key, label]) =>
    `<span class="step-chip" data-stage="${key}">${label}</span>`).join("");
}
function updateJobUI(status) {
  const stageIdx = STAGES.findIndex(([k]) => k === status.stage);
  $$("#stepper .step-chip").forEach((chip, i) => {
    chip.classList.toggle("active", i === stageIdx && status.running);
    chip.classList.toggle("done", i < stageIdx || (!status.running && i <= stageIdx && status.stage === "done"));
  });
  const pct = Math.round((status.progress || 0) * 100);
  $("#progressBar").style.width = pct + "%";
  $("#jobMessage").textContent = status.message || "";
  const logEl = $("#jobLog");
  logEl.textContent = (status.log || []).join("\n");
  logEl.scrollTop = logEl.scrollHeight;
  const rp = $("#renderProgressBar");
  if (rp) {
    rp.style.width = pct + "%";
    $("#renderMessage").textContent = status.message || "";
    const rl = $("#renderLog");
    rl.textContent = (status.log || []).join("\n");
    rl.scrollTop = rl.scrollHeight;
  }
  if (status.stage === "error") $("#jobTitle").textContent = "Something went wrong";
  else if (status.stage === "cancelled") $("#jobTitle").textContent = "Cancelled";
  else if (status.phase === "render") $("#jobTitle").textContent = "Rendering your dubbed video…";
  else if (status.running) $("#jobTitle").textContent = "Working — this runs 100% locally on your CPU…";
}
function startPolling(onDone) {
  stopPolling();
  pollTimer = setInterval(async () => {
    try {
      const r = await callApi("get_status");
      if (!r.ok) return;
      updateJobUI(r.status);
      if (!r.status.running) {
        stopPolling();
        if (onDone) {
          try {
            await onDone(r.status);
          } catch (error) {
            toast(error.message || "Could not update the job view.", true);
          }
        }
      }
    } catch (e) { /* transient */ }
  }, 600);
}
function stopPolling() { if (pollTimer) { clearInterval(pollTimer); pollTimer = null; } }

/* ================= create flow ================= */
async function probeCurrent() {
  const path = $("#videoPath").value.trim();
  if (!path) { toast("Choose a video first (drop it, pick it, or paste its path).", true); return null; }
  const r = await callApi("probe_video", { path }, [path]);
  if (!r.ok) { toast(r.error || "Could not read that file.", true); return null; }
  $("#videoInfo").textContent = `⏱ ${r.duration_text} · ${r.has_video ? "video ✓" : "no video stream"} · ${r.has_audio ? "audio ✓" : "⚠ no audio stream found"}`;
  return r;
}
async function setVideo(path) {
  $("#videoPath").value = path;
  await probeCurrent();
}
$("#pickBtn").addEventListener("click", async () => {
  const r = await callApi("pick_video");
  if (r && r.path) setVideo(r.path);
  else if (!nativeApi()) toast("Browser mode: paste the full file path into the box below.");
});
$("#probeBtn").addEventListener("click", probeCurrent);

const dz = $("#dropzone");
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("dragover"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("dragover"); }));
dz.addEventListener("drop", async (e) => {
  const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (f && f.path) { setVideo(f.path); return; }
  const r = await callApi("pick_video");
  if (r && r.path) setVideo(r.path);
  else toast("Drag & drop path wasn't available — use “Choose video file” or paste the path.", true);
});
["dragover", "drop"].forEach((ev) => window.addEventListener(ev, (e) => e.preventDefault()));

function vulkanAdapterValue() {
  const input = $("#vulkanAdapter");
  const value = Number(input.value || "0");
  if (!Number.isInteger(value) || value < 0) {
    const message = "Vulkan adapter index must be a non-negative integer.";
    input.setCustomValidity(message);
    input.reportValidity();
    throw new Error(message);
  }
  input.setCustomValidity("");
  return value;
}

function currentConfigPatch() {
  return {
    source_lang: $("#sourceLang").value,
    target_lang: $("#targetLang").value,
    profile: selectedProfile,
    background_mode: $("#bgMode").value,
    translator: $("#translatorSel").value,
    embed_subtitles: $("#embedSubs").checked,
    diarization: $("#diarizationChk").checked,
    emotion_hd: $("#emotionHdChk").checked,
    acceleration: $("#vulkanChk").checked ? "vulkan" : $("#directmlChk").checked ? "directml" : "cpu",
    vulkan_adapter: vulkanAdapterValue(),
  };
}

$("#startBtn").addEventListener("click", async () => {
  const path = $("#videoPath").value.trim();
  if (!path) { toast("Drop a video first — anything you like, in any language.", true); return; }
  let patch;
  try {
    patch = { video_path: path, ...currentConfigPatch() };
  } catch (error) {
    toast(error.message, true);
    return;
  }
  const settingsPatch = {
    target_lang: patch.target_lang, profile: patch.profile,
    background_mode: patch.background_mode, translator: patch.translator,
    embed_subtitles: patch.embed_subtitles, diarization: patch.diarization,
    emotion_hd: patch.emotion_hd, source_lang: patch.source_lang,
    acceleration: patch.acceleration, vulkan_adapter: patch.vulkan_adapter,
  };
  let saved;
  try {
    saved = await callApi("save_settings", { patch: settingsPatch }, [settingsPatch]);
  } catch (error) {
    toast(error.message || "Could not save settings.", true);
    return;
  }
  if (!saved || !saved.ok) {
    toast((saved && saved.error) || "Could not save settings.", true);
    return;
  }
  $("#jobPanel").classList.remove("hidden");
  $("#jobTitle").textContent = "Transcribing…";
  buildStepper();
  const r = await callApi("start_transcribe", { config_patch: patch }, [patch]);
  if (!r.ok) { toast(r.error || "Could not start.", true); return; }
  startPolling(async (status) => {
    if (status.stage === "error") { toast(status.error || "Transcription failed — see log below.", true); return; }
    if (status.stage === "cancelled") { toast("Cancelled."); return; }
    await loadJob();
    gotoTab("review");
    toast("Ready! Review the lines and voices, then render.");
  });
});
$("#cancelBtn").addEventListener("click", async () => { await callApi("cancel_job"); });
$("#renderCancelBtn").addEventListener("click", async () => { await callApi("cancel_job"); });

// ---------------------------------------------------------------------------
// Batch queue: several videos dubbed back to back (no review step).
// ---------------------------------------------------------------------------
let batchPaths = [];
const batchStatuses = {}; // path -> queued|running|done|failed|cancelled
let batchTimer = null;

function renderBatchList() {
  const ul = $("#batchList");
  ul.innerHTML = "";
  batchPaths.forEach((p) => {
    const li = document.createElement("li");
    const name = document.createElement("span");
    name.className = "batch-name";
    name.textContent = "🎞️ " + (p.split(/[\\/]/).pop() || p);
    name.title = p;
    const chip = document.createElement("span");
    const st = batchStatuses[p] || "queued";
    chip.className = "batch-chip st-" + st;
    chip.textContent = st;
    li.append(name, chip);
    ul.appendChild(li);
  });
  $("#batchStartBtn").classList.toggle("hidden", batchPaths.length === 0 || !!batchTimer);
}

function addToBatch(paths) {
  let added = 0;
  (paths || []).forEach((p) => {
    if (p && !batchPaths.includes(p)) { batchPaths.push(p); added++; }
  });
  if (added) renderBatchList();
  return added;
}

$("#batchPickBtn").addEventListener("click", async () => {
  const r = await callApi("pick_videos");
  const added = addToBatch(r && r.paths);
  if (!added && (!r || !r.paths || !r.paths.length)) {
    toast("No file dialog in browser mode — load a video in the box above and use “＋ Add video…”.");
  }
});

$("#batchAddCurrentBtn").addEventListener("click", () => {
  const path = $("#videoPath").value.trim();
  if (!path) { toast("Paste or choose a video path in the box above first.", true); return; }
  if (!addToBatch([path])) toast("That video is already in the batch queue.");
});

function stopBatchPolling() {
  if (batchTimer) { clearInterval(batchTimer); batchTimer = null; }
}

async function pollBatch() {
  try {
    const r = await callApi("get_batch_status");
    if (!r || !r.ok) throw new Error((r && r.error) || "Could not read batch status.");
    (r.items || []).forEach((it) => { batchStatuses[it.video_path] = it.status; });
    renderBatchList();
    if (!r.running) {
      stopBatchPolling();
      $("#batchCancelBtn").classList.add("hidden");
      const items = r.items || [];
      const done = items.filter((i) => i.status === "done").length;
      const failed = items.filter((i) => i.status === "failed").length;
      const cancelled = items.filter((i) => i.status === "cancelled").length;
      const batchError = r.error || "";
      renderBatchList();
      if (batchError) toast(batchError, true);
      else if (cancelled) toast(`Batch cancelled — ${done} dubbed, ${cancelled} skipped.`);
      else if (failed) toast(`Batch finished: ${done} dubbed, ${failed} failed (see list).`, true);
      else toast(`Batch finished: ${done} video(s) dubbed.`);
    }
  } catch (error) {
    // Keep polling so a transient backend failure does not abandon a batch.
    toast(error.message || "Batch status failed.", true);
  }
}

$("#batchStartBtn").addEventListener("click", async () => {
  if (!batchPaths.length || batchTimer) return;
  let patch;
  try {
    patch = currentConfigPatch();
  } catch (error) {
    toast(error.message, true);
    return;
  }
  let saved;
  try {
    saved = await callApi("save_settings", { patch }, [patch]);
  } catch (error) {
    toast(error.message || "Could not save settings.", true);
    return;
  }
  if (!saved || !saved.ok) {
    toast((saved && saved.error) || "Could not save settings.", true);
    return;
  }
  Object.keys(batchStatuses).forEach((k) => delete batchStatuses[k]);
  const r = await callApi("start_batch", { video_paths: batchPaths, config_patch: patch },
    [batchPaths, patch]);
  if (!r.ok) { toast(r.error || "Could not start the batch.", true); return; }
  $("#batchCancelBtn").classList.remove("hidden");
  $("#batchStartBtn").classList.add("hidden");
  batchTimer = setInterval(pollBatch, 800);
  pollBatch();
});

$("#batchCancelBtn").addEventListener("click", async () => { await callApi("cancel_job"); });

async function loadDemo() {
  const r = await callApi("load_demo_project");
  if (!r.ok) { toast(r.error || "Demo failed to load.", true); return; }
  job = r.job;
  renderReview();
  gotoTab("review");
  toast("Demo project loaded — press Render to hear the time-fitted dub.");
}
$("#demoBtn").addEventListener("click", loadDemo);
$("#demoBtn2").addEventListener("click", loadDemo);

/* ================= review ================= */
async function loadJob() {
  const r = await callApi("get_job");
  if (r.ok && r.job) { job = r.job; renderReview(); }
  return job;
}
function voiceOptionsFor(speaker) {
  const target = job.config.target_lang;
  const pool = (BOOT.voices || []).filter((v) => v.lang === target || v.id === speaker.voice_id);
  let html = "";
  if (speaker.voice_id.startsWith("demo-")) {
    html += `<option value="demo-female" ${speaker.voice_id === "demo-female" ? "selected" : ""}>Demo voice (female)</option>`;
    html += `<option value="demo-male" ${speaker.voice_id === "demo-male" ? "selected" : ""}>Demo voice (male)</option>`;
  }
  html += pool.map((v) =>
    `<option value="${esc(v.id)}" ${v.id === speaker.voice_id ? "selected" : ""}>${esc(v.display)}${v.engine === "kokoro" ? " · Kokoro pack" : ""}</option>`).join("");
  const cloneId = `clone:${speaker.id}`;
  const cloneComp = (BOOT.components || []).find((c) => c.id === "chatterbox-pack");
  const cloneInstalled = !!(cloneComp && cloneComp.installed);
  html += `<option value="${esc(cloneId)}" ${speaker.voice_id === cloneId ? "selected" : ""} ${cloneInstalled ? "" : "disabled"}>🎙️ Clone original voice (Studio pack${cloneInstalled ? "" : " — download in Models"})</option>`;
  if (!html) html = `<option value="${esc(speaker.voice_id)}">${esc(speaker.voice_id || "(none — download in Models)")}</option>`;
  return html;
}
function renderReview() {
  if (!job) return;
  $("#reviewEmpty").classList.add("hidden");
  $("#reviewContent").classList.remove("hidden");
  $("#reviewMeta").textContent =
    `${job.segments.length} lines · ${job.detected_lang || "?"} → ${job.config.target_lang} · ${job.speakers.length} speaker(s)`;

  $("#speakerVoices").innerHTML = job.speakers.map((s) => `
    <div class="speaker-card">
      <h4>${esc(s.label || s.id)}</h4>
      <div class="muted small">${s.pitch_median_hz ? Math.round(s.pitch_median_hz) + " Hz · " : ""}${esc(s.gender_guess || "")}</div>
      <select data-speaker="${esc(s.id)}">${voiceOptionsFor(s)}</select>
    </div>`).join("");
  $$("#speakerVoices select").forEach((sel) => {
    sel.addEventListener("change", async () => {
      const r = await callApi("set_speaker_voice",
        { speaker_id: sel.dataset.speaker, voice_id: sel.value },
        [sel.dataset.speaker, sel.value]);
      if (r.ok) { toast("Voice updated — affected lines will re-render."); loadJob(); }
      else toast(r.error || "Could not set voice.", true);
    });
  });

  const emoOptions = ["neutral", "happy", "angry", "sad", "fearful", "surprised", "calm"];
  const tbody = $("#segTable tbody");
  tbody.innerHTML = job.segments.map((s) => {
    const em = s.emotion || {};
    const warns = (s.warnings || []).filter(Boolean);
    const fit = warns.length
      ? `<span class="fit-warn" title="${esc(warns.join("\n"))}">⚠</span>`
      : `<span class="fit-ok" title="Fits its time slot">✓</span>`;
    const spkOpts = job.speakers.map((sp) =>
      `<option value="${esc(sp.id)}" ${sp.id === s.speaker_id ? "selected" : ""}>${esc(sp.label || sp.id)}</option>`).join("");
    const emoOpts = emoOptions.map((e) =>
      `<option value="${e}" ${e === em.label ? "selected" : ""}>${EMOTION_EMOJI[e]} ${e}</option>`).join("");
    return `<tr data-id="${s.id}">
      <td>${s.id} ${s.dirty ? '<span class="dirty-dot" title="Needs rendering">●</span>' : ""}</td>
      <td class="time">${fmtTime(s.start)}–${fmtTime(s.end)}</td>
      <td><select class="spk">${spkOpts}</select></td>
      <td><div class="orig-text">${esc(s.source_text)}</div></td>
      <td><textarea class="tgt">${esc(s.target_text)}</textarea></td>
      <td class="emotion-cell">
        <select class="emo">${emoOpts}</select>
        <div class="emotion-bar"><span style="width:${Math.round((em.intensity || 0) * 100)}%"></span></div>
        <div class="emotion-src">${EMOTION_EMOJI[em.label] || ""} ${esc(em.label || "")} · ${Math.round((em.arousal || 0) * 100)}% energy · ${esc(em.source || "")}</div>
      </td>
      <td>${fit}</td>
    </tr>`;
  }).join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    const id = parseInt(tr.dataset.id, 10);
    tr.querySelector(".tgt").addEventListener("change", async (e) => {
      await callApi("update_segment", { segment_id: id, patch: { target_text: e.target.value } }, [id, { target_text: e.target.value }]);
      loadJob();
    });
    tr.querySelector(".emo").addEventListener("change", async (e) => {
      await callApi("update_segment", { segment_id: id, patch: { emotion_label: e.target.value } }, [id, { emotion_label: e.target.value }]);
      loadJob();
    });
    tr.querySelector(".spk").addEventListener("change", async (e) => {
      await callApi("update_segment", { segment_id: id, patch: { speaker_id: e.target.value } }, [id, { speaker_id: e.target.value }]);
      loadJob();
    });
  });
}
$("#renderBtn").addEventListener("click", async () => {
  if (!job) { toast("Nothing to render yet.", true); return; }
  $("#renderPanel").classList.remove("hidden");
  $("#renderResult").textContent = "";
  const r = await callApi("render");
  if (!r.ok) { toast(r.error || "Could not start rendering.", true); return; }
  startPolling(async (status) => {
    if (status.stage === "error") { toast(status.error || "Rendering failed — see log.", true); return; }
    if (status.stage === "cancelled") { toast("Rendering cancelled."); return; }
    await loadJob();
    const out = status.output_path || (job && job.config.output_path) || "";
    const dl = nativeApi() ? "" : ` <a href="/download" download style="color:var(--accent)">⬇ Download video</a>`;
    $("#renderResult").innerHTML = `✅ Done: <strong>${esc(out)}</strong>${dl}`;
    toast("Your dubbed video is ready!");
  });
});
$("#openFolderBtn").addEventListener("click", async () => {
  const r = await callApi("open_output_folder", { path: "" }, [""]);
  if (r.ok) toast(`Opened: ${r.folder}`);
});
$("#exportSrtBtn").addEventListener("click", () => {
  if (!job) return;
  const fmt = (sec) => {
    const ms = Math.round(sec * 1000);
    const p = (n, l = 2) => String(n).padStart(l, "0");
    const h = Math.floor(ms / 3600000), m = Math.floor(ms / 60000) % 60, s = Math.floor(ms / 1000) % 60, x = ms % 1000;
    return `${p(h)}:${p(m)}:${p(s)},${p(x, 3)}`;
  };
  let out = "", i = 1;
  for (const s of job.segments) {
    if (!s.target_text.trim()) continue;
    out += `${i++}\n${fmt(s.start)} --> ${fmt(s.end)}\n${s.target_text.trim()}\n\n`;
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([out], { type: "text/plain;charset=utf-8" }));
  a.download = "subtitles.srt";
  a.click();
  URL.revokeObjectURL(a.href);
});

/* ================= models tab ================= */
function licenseBadge(c) {
  if (c.license_status === "restricted") return '<span class="pill">⚠ License review</span>';
  if (c.license_status === "review_required") return '<span class="pill">⚠ Check license</span>';
  if (c.license_status === "public_domain") return '<span class="pill ok">Card audited</span>';
  return "";
}
function compRowHtml(c) {
  const pill = c.installed
    ? `<span class="pill ok">Installed</span>`
    : (c.category === "core" || c.locked ? `<span class="pill">Included</span>` : `<span class="pill">Not downloaded</span>`);
  const showDownload = !c.installed && !c.locked;
  const showDelete = c.installed && !c.locked && c.size_mb > 0;
  return `<div class="comp-row" data-comp="${esc(c.id)}">
    <div class="grow">
      <h4>${esc(c.name)} <span class="pill">${fmtSize(displaySize(c))}</span> ${licenseBadge(c)}</h4>
      <p>${esc(c.description)}</p>
      ${c.hint ? `<p class="hint">💡 ${esc(c.hint)}</p>` : ""}
      <div class="meta">${esc(c.license)}${c.status_detail ? " · " + esc(c.status_detail) : ""}</div>
      <div class="dl-msg muted small"></div>
    </div>
    <div class="comp-actions">
      ${pill}
      ${showDownload ? `<button class="btn primary" data-dl="${esc(c.id)}">Download</button>` : ""}
      ${showDelete ? `<button class="btn danger" data-del="${esc(c.id)}">Delete</button>` : ""}
    </div>
  </div>`;
}
function renderModels() {
  if (!BOOT) return;
  const groups = [
    ["core", "Core engine (always included)"],
    ["model", "Transcription model"],
    ["language", "Language packs — voices & translator"],
    ["optional", "Optional packs (download only if you want them)"],
  ];
  let html = "";
  for (const [cat, title] of groups) {
    const items = (BOOT.components || []).filter((c) => c.category === cat);
    if (!items.length) continue;
    html += `<div class="comp-group-title">${title}</div>` + items.map(compRowHtml).join("");
  }
  $("#componentGroups").innerHTML = html;
  $("#diskUsage").textContent = BOOT.app_data_mb != null ? `${BOOT.app_data_mb} MB` : "–";
  $$("#componentGroups [data-dl]").forEach((b) => b.addEventListener("click", () => downloadOne(b.dataset.dl)));
  $$("#componentGroups [data-del]").forEach((b) => b.addEventListener("click", async () => {
    const r = await callApi("delete_component", { component_id: b.dataset.del }, [b.dataset.del]);
    if (r.ok) { await refreshBoot(); toast("Deleted."); } else toast(r.error || "Delete failed.", true);
  }));
}
async function refreshBoot() {
  BOOT = await callApi("get_bootstrap");
  $("#directmlChk").checked = BOOT.settings.acceleration === "directml";
  $("#vulkanChk").checked = BOOT.settings.acceleration === "vulkan";
  $("#vulkanAdapter").value = String(BOOT.settings.vulkan_adapter || 0);
  renderModels();
  renderRecent();
  updateEmotionHdState();
  updateDirectmlState();
}
async function downloadOne(id) {
  let started;
  try {
    started = await callApi("download_component", { component_id: id, ctx_patch: {} }, [id, {}]);
  } catch (error) {
    toast(error.message || "Could not start download.", true);
    return;
  }
  if (!started || !started.ok) {
    toast((started && started.error) || "Could not start download.", true);
    return;
  }
  if (modelDlTimer) clearInterval(modelDlTimer);
  modelDlTimer = setInterval(async () => {
    try {
      const r = await callApi("get_download_status");
      if (!r || !r.ok) throw new Error((r && r.error) || "Could not read download status.");
      const items = r.items || {};
      const it = items[id];
      const row = document.querySelector(`[data-comp="${CSS.escape(id)}"] .dl-msg`);
      if (row && it) row.textContent = it.message || "";
      if (!r.running && r.results) {
        clearInterval(modelDlTimer); modelDlTimer = null;
        const res = r.results[id] || r.results._fatal;
        if (!res) toast(`Download finished without a result for ${id}.`, true);
        else if (!res.ok) toast(`Download failed: ${res.error}`, true);
        else toast("Downloaded ✓");
        await refreshBoot();
      }
    } catch (error) {
      clearInterval(modelDlTimer); modelDlTimer = null;
      toast(error.message || "Download status failed.", true);
    }
  }, 700);
}

/* ================= settings / recent ================= */
$("#saveSettingsBtn").addEventListener("click", async () => {
  let patch;
  try {
    patch = {
      threads: parseInt($("#setThreads").value || "0", 10),
      loudness_lufs: parseFloat($("#setLoudness").value),
      acceleration: $("#vulkanChk").checked ? "vulkan" : $("#directmlChk").checked ? "directml" : "cpu",
      vulkan_adapter: vulkanAdapterValue(),
    };
  } catch (error) {
    toast(error.message, true);
    return;
  }
  const r = await callApi("save_settings", { patch }, [patch]);
  if (r.ok && BOOT) {
    BOOT.settings.acceleration = patch.acceleration;
    BOOT = await callApi("get_bootstrap");
    $("#directmlChk").checked = BOOT.settings.acceleration === "directml";
    $("#vulkanChk").checked = BOOT.settings.acceleration === "vulkan";
    $("#vulkanAdapter").value = String(BOOT.settings.vulkan_adapter || 0);
    updateDirectmlState();
  }
  toast(r.ok ? "Saved ✓" : (r.error || "Save failed"), !r.ok);
});
$("#resetWizardBtn").addEventListener("click", async () => {
  let reset;
  try {
    reset = await callApi("reset_first_run");
  } catch (error) {
    toast(error.message || "Could not reset first-run setup.", true);
    return;
  }
  if (!reset || !reset.ok) {
    toast((reset && reset.error) || "Could not reset first-run setup.", true);
    return;
  }
  BOOT = await callApi("get_bootstrap");
  wizard.step = 0; wizard.started = false;
  wizard.selections = new Set((BOOT.components || []).filter((c) => c.default_selected).map((c) => c.id));
  $("#wizard").classList.remove("hidden");
  renderWizard();
});
function renderRecent() {
  const wrap = $("#recentJobs");
  const list = BOOT.recent_jobs || [];
  if (!list.length) { wrap.innerHTML = `<p class="muted small">None yet.</p>`; return; }
  wrap.innerHTML = list.map((j) => `
    <div class="recent-row">
      <div class="grow"><strong>${esc(j.video || "video")}</strong>
      <div class="muted small">${esc(j.created_at || "")} · → ${esc(j.target_lang || "")} · ${j.segments} lines</div></div>
      <button class="btn" data-open="${esc(j.workdir)}">Open</button>
    </div>`).join("");
  wrap.querySelectorAll("[data-open]").forEach((b) => b.addEventListener("click", async () => {
    const r = await callApi("open_job", { workdir: b.dataset.open }, [b.dataset.open]);
    if (r.ok) { job = r.job; renderReview(); gotoTab("review"); }
    else toast(r.error || "Could not open project.", true);
  }));
}

/* ================= wizard ================= */
const WIZ_TITLES = ["Welcome to AVSync 👋", "Choose quality for your laptop", "Components — pick what to download now", "Your dubbing language", "Downloading…"];
function openWizard() { $("#wizard").classList.remove("hidden"); renderWizard(); }
function closeWizard() { $("#wizard").classList.add("hidden"); stopWizPoll(); }

function wizDots() {
  $("#wizSteps").innerHTML = WIZ_TITLES.map((_, i) =>
    `<div class="wiz-dot ${i === wizard.step ? "active" : ""} ${i < wizard.step ? "done" : ""}">${i + 1}</div>`).join("");
}
function wizCheckHtml(c) {
  const locked = c.locked || c.category === "core";
  const checked = locked || wizard.selections.has(c.id);
  return `<label class="wiz-check-row ${locked ? "locked" : ""}">
    <input type="checkbox" data-comp="${esc(c.id)}" ${checked ? "checked" : ""} ${locked ? "disabled" : ""}>
    <div>
      <h4>${esc(c.name)} ${locked ? "🔒" : ""} ${licenseBadge(c)}</h4>
      <p>${esc(c.description)}</p>
      ${c.hint ? `<p class="hint">💡 ${esc(c.hint)}</p>` : ""}
      <div class="muted small">${esc(c.license)}</div>
    </div>
    <span class="size">${fmtSize(displaySize(c))}</span>
  </label>`;
}
function bindWizChecks() {
  $$("#wizBody [data-comp]").forEach((cb) => {
    cb.addEventListener("change", () => {
      if (cb.checked) wizard.selections.add(cb.dataset.comp);
      else wizard.selections.delete(cb.dataset.comp);
      updateWizSummary();
    });
  });
}
function updateWizSummary() {
  const el = $("#wizSummary");
  if (!el) return;
  el.textContent = wizard.step === 4 ? "" : `Total download: ~${fmtSize(selectedTotalMb())} · one time, then 100% offline`;
}
async function startWizardDownloads(ids) {
  const fail = (message) => {
    wizard.started = false;
    const next = $("#wizNext");
    next.disabled = false;
    next.textContent = "Retry download →";
    toast(message || "Could not start downloads.", true);
  };
  try {
    const r = await callApi("start_downloads",
      { component_ids: ids, ctx_patch: { target_lang: wizard.target, profile: wizard.profile } },
      [ids, { target_lang: wizard.target, profile: wizard.profile }]);
    if (!r || !r.ok) {
      fail(r && r.error);
      return;
    }
    startWizPoll();
  } catch (error) {
    fail(error.message || "Could not start downloads.");
  }
}

function renderWizard() {
  const step = wizard.step;
  $("#wizTitle").textContent = WIZ_TITLES[step];
  wizDots();
  $("#wizBack").disabled = step === 0 || step === 4;
  const next = $("#wizNext");
  next.disabled = false;
  next.textContent = ["Continue →", "Continue →", "Continue →", "⬇ Download selected", "Finish 🎉"][step];
  const body = $("#wizBody");
  const hw = BOOT.hardware, rec = BOOT.recommendation;

  if (step === 0) {
    body.innerHTML = `
      <p style="margin-top:0">Drop in a video in <strong>any language</strong> — AVSync transcribes it, translates every line,
      analyzes the <strong>emotion</strong> of each performance, and renders the same video with a brand-new voice speaking your language.
      Everything runs <strong>on your laptop</strong>: free, offline, no account, no GPU needed.</p>
      <div class="hw-grid">
        <div class="hw-cell"><div class="k">Processor</div><div class="v">${esc(hw.cpu_name)}</div></div>
        <div class="hw-cell"><div class="k">RAM</div><div class="v">${hw.ram_total_mb ? Math.round(hw.ram_total_mb / 1024) + " GB" : "—"} <span class="muted small">(runs happily on 8 GB)</span></div></div>
        <div class="hw-cell"><div class="k">Graphics</div><div class="v">${esc(hw.gpu_name)}</div></div>
        <div class="hw-cell"><div class="k">We recommend</div><div class="v">${esc((BOOT.profiles[rec.profile] || {}).label || rec.profile)}</div></div>
      </div>
      <p class="muted small">${esc(rec.reason)}</p>
      ${rec.warnings.map((w) => `<div class="banner warn-banner">⚠️ ${esc(w)}</div>`).join("")}
      <p class="muted small">Next you'll pick which (optional) components to download now. The core emotion engine is built in and always on — nothing here is a subscription, ever.</p>
      <button id="wizDemo" class="btn ghost">▶ Just show me the demo first</button>`;
    const d = $("#wizDemo");
    if (d) d.addEventListener("click", async () => { closeWizard(); await loadDemo(); });
  } else if (step === 1) {
    body.innerHTML = `<p style="margin-top:0" class="muted">This controls the transcription model size. On an 8 GB laptop the
      <strong>Balanced</strong> profile is the sweet spot; you can change it anytime in Models.</p>
      <div id="wizProfiles"></div>`;
    renderProfileCards($("#wizProfiles"), wizard.profile, async (p) => {
      wizard.profile = p;
      renderProfileCards($("#wizProfiles"), wizard.profile, (x) => { wizard.profile = x; });
      await callApi("save_settings", { patch: { profile: p } }, [{ profile: p }]);
      updateWizSummary();
    });
  } else if (step === 2) {
    const main = (BOOT.components || []).filter((c) => ["core", "model", "optional"].includes(c.category));
    body.innerHTML = `<p style="margin-top:0" class="muted">Core pieces are already in the app. Everything else is a one-time download —
      untick anything you don't need (you can add it later in the Models tab). Sizes and license notes are shown honestly, including slow/heavy packs.</p>` +
      main.map(wizCheckHtml).join("");
    bindWizChecks();
  } else if (step === 3) {
    const langs = (BOOT.components || []).filter((c) => c.category === "language");
    body.innerHTML = `
      <label style="max-width:340px">I mainly want to dub INTO
        <select id="wizTarget">${BOOT.languages.map((l) => `<option value="${l[0]}" ${l[0] === wizard.target ? "selected" : ""}>${esc(l[1])}</option>`).join("")}</select>
      </label>
      <p class="muted small">We preselect a male + female voice and the translator pair for this language (English pivoting covers most other source languages automatically).</p>` +
      (langs.length ? langs.map(wizCheckHtml).join("") : `<p class="muted">No language packs for this selection yet — AVSync will offer downloads when you transcribe.</p>`);
    bindWizChecks();
    const sel = $("#wizTarget");
    sel.addEventListener("change", async () => {
      wizard.target = sel.value;
      await callApi("save_settings", { patch: { target_lang: sel.value } }, [{ target_lang: sel.value }]);
      BOOT = await callApi("get_bootstrap");
      for (const id of [...wizard.selections]) {
        if (id.startsWith("voice-") || id.startsWith("argos-")) wizard.selections.delete(id);
      }
      (BOOT.components || []).filter((c) => c.category === "language" && c.default_selected)
        .forEach((c) => wizard.selections.add(c.id));
      renderWizard();
    });
  } else if (step === 4) {
    body.innerHTML = `<p style="margin-top:0">Downloading your selected components (~${fmtSize(selectedTotalMb())}). This happens once — after that AVSync works fully offline.</p>
      <div id="wizDownloads">${wizard.downloadIds.map((id) => {
        const c = compById(id);
        return `<div class="dl-row" data-dl="${esc(id)}"><div class="name"><span>${esc(c ? c.name : id)}</span><span class="muted dl-msg">queued…</span></div>
        <div class="mini-progress"><div style="width:0%"></div></div><div class="err"></div></div>`;
      }).join("")}</div>`;
    next.disabled = true;
    next.textContent = "Downloading…";
    if (!wizard.started) {
      wizard.started = true;
      const ids = (BOOT.components || []).filter((c) => c.locked || wizard.selections.has(c.id)).map((c) => c.id);
      wizard.downloadIds = ids;
      // re-render rows now that ids are known (first paint used previous list)
      renderWizardDownloads();
      startWizardDownloads(ids);
    } else {
      renderWizardDownloads();
      startWizPoll();
    }
    return;
  }
  updateWizSummary();
}
function renderWizardDownloads() {
  // Rows already exist from renderWizard step-4 initial paint if ids known;
  // rebuild if the id list changed.
  const wrap = $("#wizDownloads");
  if (!wrap) return;
  const rows = [...wrap.querySelectorAll("[data-dl]")].map((r) => r.dataset.dl);
  if (JSON.stringify(rows) !== JSON.stringify(wizard.downloadIds)) {
    wrap.innerHTML = wizard.downloadIds.map((id) => {
      const c = compById(id);
      return `<div class="dl-row" data-dl="${esc(id)}"><div class="name"><span>${esc(c ? c.name : id)}</span><span class="muted dl-msg">queued…</span></div>
      <div class="mini-progress"><div style="width:0%"></div></div><div class="err"></div></div>`;
    }).join("");
  }
}
function startWizPoll() {
  stopWizPoll();
  wizDlTimer = setInterval(async () => {
    try {
      const r = await callApi("get_download_status");
      if (!r || !r.ok) throw new Error((r && r.error) || "Could not read download status.");
      const items = r.items || {};
      for (const id of wizard.downloadIds) {
        const row = document.querySelector(`#wizDownloads [data-dl="${CSS.escape(id)}"]`);
        if (!row) continue;
        const it = items[id];
        const msg = row.querySelector(".dl-msg");
        const bar = row.querySelector(".mini-progress > div");
        const err = row.querySelector(".err");
        if (it) {
          if (it.frac != null) bar.style.width = Math.round(it.frac * 100) + "%";
          else if (bar.style.width === "0%") bar.style.width = "45%";
          msg.textContent = it.message || "";
        }
        if (r.results && r.results[id]) {
          const res = r.results[id];
          if (res.ok) { bar.style.width = "100%"; msg.textContent = "✓ done"; }
          else { err.textContent = res.error || "failed"; msg.textContent = "failed — you can retry in Models"; bar.style.width = "100%"; bar.style.background = "var(--danger)"; }
        }
      }
      if (!r.running && r.results) {
        stopWizPoll();
        const failed = Object.values(r.results).filter((x) => !x.ok).length;
        const next = $("#wizNext");
        next.disabled = false;
        next.textContent = failed ? "Finish anyway (retry later in Models) →" : "Finish 🎉";
        $("#wizSummary").textContent = failed ? `${failed} item(s) failed — everything else is ready.` : "All components ready ✓";
      }
    } catch (error) {
      stopWizPoll();
      toast(error.message || "Download status failed.", true);
    }
  }, 700);
}
function stopWizPoll() { if (wizDlTimer) { clearInterval(wizDlTimer); wizDlTimer = null; } }

$("#wizBack").addEventListener("click", () => {
  if (wizard.step > 0 && wizard.step < 4) { wizard.step--; renderWizard(); }
});
$("#wizNext").addEventListener("click", async () => {
  if (wizard.step === 4) {
    if (!wizard.started) {
      renderWizard();
      return;
    }
    let finished;
    try {
      const r = await callApi("get_download_status");
      if (!r || !r.ok) throw new Error((r && r.error) || "Could not read download status.");
      if (r.running) return;
      finished = await callApi("finish_first_run");
    } catch (error) {
      toast(error.message || "Could not finish setup.", true);
      return;
    }
    if (!finished || !finished.ok) {
      toast((finished && finished.error) || "Could not finish setup.", true);
      return;
    }
    closeWizard();
    BOOT = await callApi("get_bootstrap");
    selectedProfile = wizard.profile;
    $("#targetLang").value = wizard.target;
    paintCreateProfiles();
    renderModels();
    updateEmotionHdState();
    toast("AVSync is ready — drop a video to begin! 🎬");
    return;
  }
  wizard.step++;
  renderWizard();
});

/* ================= boot (with pywebview readiness) ================= */
let bootStarted = false;
let bootRetries = 0;
async function boot() {
  if (bootStarted) return;
  bootStarted = true;
  try {
    await init();
  } catch (e) {
    bootStarted = false;
    if (++bootRetries < 8) setTimeout(boot, 700);
    else toast("Could not start the app backend: " + e, true);
  }
}
window.addEventListener("pywebviewready", boot);
document.addEventListener("DOMContentLoaded", () => setTimeout(boot, 400));
