# AVSync implementation notes

How the app in this repo implements `CONCEPT.md`, with the revision-2
decisions from the product owner:

1. **Emotion analysis is mandatory and always on** (core stage, not an
   optional pack). The optional SenseVoice HD pack only *improves* labels.
2. **Optional dependencies are offered at first installation** — the wizard
   downloads what's selected, each item with size, license and a plain
   hint/warning. Anything can be added later in the Models tab.
3. **Hard target: laptop with iGPU + 8 GB DDR4.** CPU-only int8, sequential
   model loading, auto profile/thread recommendation.
4. **Extremely user-friendly:** drag & drop, auto language detection,
   auto speaker→voice matching, editable review screen, cancellable jobs,
   resumable projects (job.json), self-downloading missing voices.

---

## 1. Architecture

```
┌──────────────────────── UI (English, dark, vanilla JS) ────────────────────────┐
│ wizard · create · review & voices · models · settings                          │
└──────────────▲───────────────────────────────────▲─────────────────────────────┘
   pywebview (WebView2 window, Windows)      HTTP POST /api/<method> (dev/browser)
        └──────────────┬───────────────────────────────────┘
                       ▼
┌────────────────────────────── Api (api.py) ────────────────────────────────────┐
│ bootstrap/hardware · downloader control · job threads · segment editing         │
└──────────────┬───────────────────────────────────▲─────────────────────────────┘
               ▼                                    │
┌──────────────────────── Pipeline (pipeline.py) ───┴────────────────────────────┐
│ Phase 1: extract→ASR→speakers→❤️EMOTION→translate⇒job.json (review)            │
│ Phase 2: TTS+time-fit→mix/duck→loudnorm→mux⇒video.mp4+.srt                    │
└──┬───────────┬──────────────┬───────────────┬───────────────┬──────────────────┘
   ▼           ▼              ▼               ▼               ▼
 media.py   engines.py    engines.py     emotion.py      timefit.py
 FFmpeg     ASR/diariz.   translate/TTS  prosody engine  slot fitting
```

Everything user-specific lives in one app-data dir
(Windows `%LOCALAPPDATA%\AVSync`, `config.py`): `bin/` (FFmpeg),
`components/` (packs), `voices/`, `hf-cache/` (Whisper models),
`jobs/<timestamp>_<name>/job.json` (resumable projects), `config.json`,
`state.json` (first-run done + installed components).

Settings and state writes use a same-directory temporary file followed by an
atomic platform replacement, so readers never observe a partially written JSON
document.
Read-modify-write transactions combine a reentrant thread lock with an OS
sidecar-file lock per app-data directory. The stable sidecar coordinates
separate processes on Unix and Windows even when the JSON files are replaced.
Atomic visibility, transaction serialization, and crash durability are
separate guarantees. Each write flushes the temporary file before replacement;
POSIX then flushes the parent directory, while Windows uses
`MoveFileExW(MOVEFILE_WRITE_THROUGH)`. A post-replace flush error triggers a
best-effort rollback to the previous bytes; save/load paths hold the persistence
lock so API readers do not observe the intermediate state. If rollback itself
fails, the error is reported and durability remains uncertain. All production
settings/state mutations use
`update_settings()`/`update_state()` or the
corresponding API transaction: GUI patches and downloads, render and batch
calibration, single/batch CLI calibration, finish/reset, and
`mark_component_installed()`. The lower-level `save_settings()`/`save_state()`
functions are full-object atomic replacement helpers, not patch merge APIs.

Download payloads use the same file-flush and platform-replacement primitives.
An existing destination is preserved through a same-directory backup, and a
post-replace directory-flush error triggers best-effort restoration. Partial
download files are cleaned up on failures on a best-effort basis. This does not
serialize concurrent downloads or prove power-loss durability; a single-writer
download queue is still not implemented.

Download contexts refresh their settings snapshot under the same lock before
building a download plan. Loaders use defaults only when their file is absent;
read, UTF-8, and JSON
errors propagate so a transaction cannot silently overwrite known state with
default values.

### Why Python + pywebview (and not Tauri/Electron)?

* All AI runtimes ship as Windows wheels (`faster-whisper`, `sherpa-onnx`,
  `argostranslate`) — zero native compilation for us or the user.
* pywebview uses the **Edge WebView2 already on Windows 10/11** — same size
  argument as Tauri, no bundled Chromium (≈120–250 MB saved vs Electron).
* The identical Api is served over HTTP (`--dev-server`), which powers the
  live preview and headless CI. Pipeline logic is GUI-independent.

## 2. Emotion analysis in detail (`emotion.py`)

Mandatory stage between diarization and translation. For every segment:

**Features** (16 kHz mono slice, numpy/stdlib only — no models):
RMS energy & percentiles, frame-energy IQR, zero-crossing rate, spectral
centroid (brightness), F0 median / IQR (semitones) / final rise via
autocorrelation, tremor (frame-energy instability), speaking rate
(chars/sec), pause before/after, text cues (`? ! …`, caps ratio).

**Classification:** features are z-normalised against the *same speaker's*
medians (energy ÷7 dB, rate relative, pitch in semitones ÷6, brightness,
pitch-variation, final-rise…). A transparent scoring table maps them to
`angry / happy / surprised / fearful / sad / calm / neutral` with
`intensity` (confidence squash), `arousal` (0–1 activation) and `valence`
(−1…1). Neutral is the baseline that wins near the speaker's average —
so the classifier only fires when a line is *unusually* delivered.

**HD fusion:** if the SenseVoice pack is installed, each slice also gets a
neural tag (parsed from `result.emotion` or rich-text tokens like
`<|HAPPY|>`), blended 50/50 on arousal/valence with intensity floor 0.65,
`source="sensevoice+prosody"`. Prosody-only results are `source="prosody"`;
user overrides in Review are `source="user"`. The UI shows label, intensity
bar, arousal % and source per line.

**Delivery:** `delivery_for(label, intensity)` →
speed ×(0.93 sad … 1.10 fearful), gain (±2 dB), pitch (±2 semitones),
scaled by intensity. Applied in TTS (speed) + a gentle FFmpeg
`volume`/`asetrate+atempo` pass for real voices; the time-fitter treats the
delivery speed as its starting point and still guarantees the slot fit.

## 3. Time-fitting (`timefit.py`)

Per segment, with the original slot + up to 0.35 s borrowed from the
following pause:

1. Synthesize at the emotion speed.
2. Too short with room to spare and not a fast emotion → try 7% slower.
3. Too long → raise TTS speed stepwise (×1.08+0.02, max 1.30), max 4 synths.
4. Still long → `atempo` stretch ≤1.20.
5. Report remaining overflow as a warning — the Review screen shows ⚠
   *before* rendering; the character budget given to the translator
   (§4) prevents most cases upstream.

## 4. Translation budgeting

Before translating, each slot gets a character budget:
`slot_seconds × 13.5 cps × lang_factor × emotion_speed`
(German 0.92×, Spanish 1.06×, Chinese 0.55×…). Argos output longer than
115% of budget is flagged ⚠ in Review. The optional LLM translator
(Qwen2.5-1.5B via llama.cpp) receives the budget, ±2 neighbour lines,
speaker and emotion in its prompt (`engines.build_llm_prompt`).

## 5. 8 GB RAM strategy (`hardware.py`, `pipeline.py`)

* Profiles: Light=`base` int8 (145 MB / ~0.7 GB), Balanced=`small`
  (470 MB / ~1.2 GB), Quality=`medium` (1.5 GB / ~2.4 GB). Recommendation:
  ≥12 GB & ≥6 cores → Quality; ≥7.5 GB & ≥4 cores → **Balanced (the 8 GB
  target)**; otherwise Light (tiny model under 2.5 GB RAM).
* Threads: `min(cores−2, 8)` (leave the OS headroom); engines use ≤4.
* Stages run **sequentially**; each engine deletes its model and calls
  `gc.collect()` before the next stage loads.
* ASR audio is decoded once to an int16 buffer (~115 MB per hour) and
  sliced in memory for diarization/emotion — no repeated WAV reads.
* iGPU: detected and displayed, **never required**. DirectML is opt-in for
  Kokoro only on Windows with a detected integrated GPU and ≥16 GB RAM;
  CPU remains the default and fallback. Whisper, Piper, SenseVoice and
  Demucs stay on CPU. An experimental, source-only Vulkan/WebGPU Kokoro
  prototype is documented in the [Vulkan research and prototype plan](VULKAN.md);
  it is not in the default package and has no validated Vulkan inference yet.

## 6. First-run wizard & catalog (`catalog.py`)

Verified download sources (checked against the GitHub API, 2026-12-26):

| Item | Source |
|---|---|
| FFmpeg LGPL (Win) | BtbN/FFmpeg-Builds latest `win64-lgpl` asset (newest release searched at runtime) |
| Piper voices | k2-fsa/sherpa-onnx releases tag `tts-models` (`vits-piper-<lang>-<name>-medium.tar.bz2`) |
| SenseVoice int8 | sherpa-onnx releases tag `asr-models`, `…sense-voice-…-int8-2025-09-09.tar.bz2` |
| Diarization seg. | sherpa-onnx releases tag `speaker-segmentation-models` |
| Speaker embedding | HF `csukuangfj/sherpa-onnx-3dspeaker-speaker-embedding-models` (CAM++ 16k) |
| Kokoro int8 | thewh1teagle/kokoro-onnx release `model-files-v1.1` |
| llama.cpp (Win CPU) | ggml-org/llama.cpp recent releases `bin-win-cpu-x64.zip` |
| Whisper models | `Systran/faster-whisper-*` via huggingface_hub into app-data cache |
| Argos pairs | argostranslate package index (auto-pivot via English) |

Downloader: streaming progress, cancellation, `.part` files, optional
SHA-256, path-traversal-safe extraction, single-folder flattening.
Bundled-vs-downloaded core items are represented honestly in the UI
(“Included in the app” vs “Not downloaded” vs locked 🔒).

## 7. GUI/API (`api.py`, `ui/`)

* `Api` methods are the single contract for both transports. Job work runs
  on daemon threads; the UI polls `get_status` (stage, %, log) every
  600 ms. All methods return `{"ok": …}` dicts and never raise into JS.
* Wizard steps: Welcome/hardware → Quality profile → Components (locked
  core 🔒 + optional with hints) → Dubbing language (voices + translator
  pair preselected) → Download with per-item progress → Finish.
* Review: speaker cards with voice dropdowns (auto-matched by median
  pitch ≥165 Hz female / ≤130 Hz male), editable table (translation,
  speaker, emotion dropdown + intensity bar + source), fit warnings,
  SRT export, resumable via Settings → Recent projects.
* Dev server serves the same UI + `/download` for the rendered file.

## 8. Packaging (`packaging/`, workflows)

* `build_windows.bat` → venv → `pip install -r requirements.txt pyinstaller`
  → PyInstaller onedir spec (`collect_all` for faster-whisper/ctranslate2/
  sherpa-onnx/Kokoro/Demucs and their native audio/HF dependencies,
  pywebview; UI files as datas; no console). The Demucs exporter is excluded
  so torch is not pulled into the app bundle.
* `.github/workflows/build-windows.yml`: tests → PyInstaller →
  `AVSync-windows.zip` artifact. Unsigned by default (SmartScreen bypass
  documented) — a code-signing cert is the only optional paid item.
* FFmpeg note: the app downloads the **LGPL** BtbN build at first start
  (or uses a system FFmpeg). It never ships the GPL gyan.dev builds.

## 9. Testing

`python -m pytest -q` — 189 passed with development dependencies installed (core-only: 186 passed, 3 environment-dependent tests skipped); no model downloads:

* emotion: synthetic loud/fast (→happy/angry, arousal>0.72), quiet/slow
  monotone (→sad), at-reference (→neutral), short high question
  (→surprised), HD fusion/parsing, delivery scaling.
* time-fit: immediate fit, speed-up+stretch, overflow reporting,
  slow-to-fill, emotion speed as starting point.
* hardware: the 8 GB/4-core target → Balanced/small; thread caps;
  multi-adapter iGPU detection and DirectML eligibility/fallback policy.
* acceleration: CPU remains the default with a DirectML runtime installed;
  Kokoro session/inference failures retry once on CPU; Demucs always passes
  `providers="cpu"` because upstream reports unsafe DirectML stems. Vulkan
  tests cover explicit Dawn backend/adapter options, rejection of D3D12 or
  missing metadata, virtual-device filtering, adapter propagation, and recorded
  CPU fallback; they use fake ORT and do not claim hardware inference.
* catalog/downloader: unique ids, locked core, LLM dependency pull-in,
  file:// download + checksum, stream/replace failure cleanup and rollback,
  zip-slip blocked, char budgets.
* pipeline: FakeAsr segmentation, job.json round-trip, **full demo dub**
  (transcribe→emotion→translate→render→mp4+srt) when ffmpeg exists, and
  the Api demo project used by the preview.
* Demucs: real-API argument forwarding, HF-cache install/status/delete,
  native-rate WAV output and the `--demucs-check` report are tested with a
  fake runtime and real WAV files; the Windows job supplies the real-model
  packaged-exe proof.

## 10. Known limitations & roadmap

* **Real-model downloads need a network-connected runner or user PC.** The
  local sandbox cannot reliably download model files; Windows CI exercises
  real Piper, Kokoro and Demucs downloads/runtime paths, while the remaining
  optional models still need the golden-set validation from CONCEPT.md §11.
* sherpa-onnx embedding-config API differs between versions — the
  diarizer tries the known constructors and reports a clear error.
* Kokoro/Demucs engines wrap their pip packages defensively; if a package
  or its optional model pack is absent, Piper/ducking fallbacks keep the
  app functional. Demucs uses Python 3.11+ for its 0.3.x runtime.
* Per-voice Piper licenses: `docs/VOICE_LICENSES.md` records the shipped
  MODEL_CARD and training-chain review. Restricted/unclear entries are
  badged in the UI; default selection is not a commercial license approval.
* **Optional DirectML for Kokoro** (`acceleration.py`): persisted `cpu` /
  `directml` setting, Windows + ≥16 GB RAM + detected-iGPU gate, explicit
  provider selection and one CPU retry. On Windows with Python 3.11+, the
  build installs `onnxruntime-directml==1.24.4` after removing the plain
  runtime; source installs can use the `directml` extra. Python 3.10 keeps
  the plain CPU runtime because the compatible DirectML wheels require
  Python 3.11+. Demucs DirectML is deliberately excluded (upstream reports ~31 GB
  VRAM and incorrect stems). The separate experimental Vulkan/WebGPU source
  prototype is documented in `VULKAN.md`; it does not alter this DirectML path
  or the default package. Supertonic laughter tags remain a watch-list item.

### Implemented in v0.2

* **Presets** (`presets.py`): Standard, YouTube, Lecture, Film, Podcast —
  bundles of loudness/background/translator/subtitle defaults applied from
  the Create tab (visual hint only; any manual change clears the active chip).
* **Calibrated speaking rates**: `TimeFitter` reports the synthesised
  duration before `atempo`; the pipeline aggregates chars/sec per
  `voice|lang`, the Api persists them into `Settings.calibrated_cps`, and
  the next transcribe run uses them for translation char budgets
  (`engines.char_budget(..., base_cps=...)`). Demo/fake renders are excluded.
* **Studio pack** (`chatterbox-pack`, MIT): in-process when
  `chatterbox-tts` is importable, otherwise via a sidecar venv
  (`AVSYNC_CHATTERBOX_PYTHON`) running `chatterbox_sidecar.py`. The
  pipeline cuts a reference clip from each cloned speaker's longest line;
  emotion maps to Chatterbox `exaggeration`. Requires CUDA (≥8 GB VRAM);
  the Models tab says so in plain language and never auto-selects it.
* CI: tests run on Ubuntu **and** Windows; the build workflow runs on
  every branch push, builds `AVSync.exe`, and smoke-tests it with
  `AVSYNC_SMOKE_CHECK=1` (hardware JSON report, no GUI) on the runner.

### Implemented in v0.3 (real-runtime verification)

* **Headless real-engine modes** (`__main__.py`): `--install-voice <id>`
  runs the exact wizard download path (catalog → extract → flatten) from
  the CLI, and `--synth-check [voice-id]` synthesizes a test line and
  verifies audible output (duration + RMS). The Windows CI job now
  installs a real Piper voice through the packaged exe and synthesizes
  with the bundled sherpa-onnx runtime — the first end-to-end proof that
  the real TTS stack works inside the PyInstaller bundle.
* **Kokoro runtime ships in the app**: `kokoro-onnx` moved into the core
  requirements + spec `collect_all` (models still download via wizard).
  Missing optional packages (Kokoro/Demucs) fail with clear messages;
  Demucs degrades to background ducking with a job warning.
* **Startup can never block on cosmetics**: CPU/GPU *names* are read
  from the Windows registry with a thread timeout (no PowerShell/WMI
  subprocesses at start), after the CI runner showed WMI lookups can
  stall for minutes.
* **Packaging startup bug found by CI**: PyInstaller runs `__main__.py`
  without package context, so its relative imports crashed the exe on
  launch (`attempted relative import with no known parent package` —
  caught via an `AVSYNC_TRACE` faulthandler stack dump). All imports in
  `__main__.py` are absolute now, with a regression test that executes
  the file as a plain script. sherpa-onnx is pinned `<2.0`: 2.x renamed
  `generate(rate=)`→`speed=` and rejects Piper models natively
  ("sampling rate not specified").

### Implemented in v0.4 (full dub in CI)

* **Generic headless installer**: `--install-component <id>` runs any
  catalog component through the wizard download path and writes
  `install-component.json` (voice installs keep their own report).
* **End-to-end CI dub**: the Windows job stages BtbN ffmpeg, Whisper
  tiny, Argos EN→DE and an English Piper voice through the packaged
  exe, generates a demo video with *real synthesized English speech*
  (`scripts/make_demo_video.py` Piper mode; tone-burst fallback when
  no voice is present), then dubs it headlessly (`--cli-video`):
  EN speech → Whisper → Argos → German Piper → mux, verified by an
  ffprobe audio-stream check on the output. The headless installer uses the
  same profile-selected Whisper model as the CLI dub, and CI rejects the
  demo script's tone-burst fallback so the speech proof cannot silently
  degrade.
* **Argos via CTranslate2 directly**: recent `argostranslate` releases
  drag in torch (via stanza/spacy), which stays out of the bundle. The
  engine therefore downloads `.argosmodel` zips from the public argospm
  index itself, extracts them to `app-data/argos/<src>__<dst>`, and runs
  them with CTranslate2 + SentencePiece; sentence splitting is a light
  regex instead of stanza SBD. Same pair/pivot semantics as before.
* **E2E proof achieved** (Windows CI, packaged exe): staging, spoken demo
  and the `--cli-video` dub all pass, output verified with ffprobe. Three
  runner-only incompatibilities were found and fixed on the way:
  argos-net.com 403s the default Python-urllib UA (send `ArgosTranslate`
  UA, stream with retries); faster-whisper's PyAV decode path breaks with
  the Windows PyAV wheel (`av.open(metadata_errors=...)` rejected) —
  bypassed by passing a decoded float32 array; CTranslate2 needs
  SentencePiece *pieces*, not token ids.
* **Batch queue** (`batch.py`): sequential multi-video dubbing without
  the review step — GUI queue panel (`start_batch`/`get_batch_status`/
  `pick_videos`) and headless `--cli-videos` writing `batch-report.json`.
  Continue-on-error per item, cancel between items, duplicate outputs
  deduped with `_2` suffixes, calibrations merged across items. CI
  proves it by dubbing two videos back to back through the exe.
* **Kokoro proven in CI**: `--kokoro-check` headless mode mirrors the
  Piper `--synth-check`; CI installs the kokoro-pack (~140 MB) through
  the exe and synthesizes a line with `af_heart`. Fixes that came with
  it: per-voice espeak `lang` now passed to kokoro-onnx (en-us/en-gb/
  es/fr/it/pt-br by voice-id prefix — previously always en-us), and the
  spec now collects `espeakng_loader` + `phonemizer` so the bundled
  espeak-ng shared library/data actually ship in the exe.
* **Demucs hardened against the real API**: `DemucsSeparator` calls
  `separate(..., model="htdemucs", stems=["drums", "bass", "other"],
  cache_dir=...)` and sums the instrumental stems. The catalog installer
  uses `prewarm(["htdemucs"])` into `components/demucs`, with status/delete
  based on the resulting HF cache instead of a flat ONNX file. Output keeps
  the input's native sample rate (not a hard-coded 44.1 kHz), which matters
  for the pipeline's 48 kHz background. `--demucs-check` writes a JSON/WAV
  proof report; Windows CI installs the real ~320 MB pack and separates a
  48 kHz test mix through the packaged exe. The spec collects the inference
  runtime, `soundfile`/`_soundfile_data`, `soxr` and HF download dependencies,
  while excluding the torch-based model exporter. The noconsole entry point
  also supplies writable null stdout/stderr fallbacks, preventing tqdm/HF
  progress bars from crashing on `None` streams. demucs-onnx 0.3.x is
  declared for Python 3.11+; Python 3.10 core installs keep a clear fallback.
* **Legacy BPE Argos packages** supported: pairs whose `.argosmodel`
  ships `bpe.model` instead of `sentencepiece.model` now load too —
  Moses tokenize/normalize via sacremoses + a compact subword-nmt BPE
  segmenter (verified byte-identical against upstream argostranslate's
  BPETokenizer for codes v0.1 and v0.2). `_pair_installed` /
  `installed_pairs` accept either tokenizer model.
* **Piper voice-card review**: shipped MODEL_CARD license and training-chain
  findings are recorded in `docs/VOICE_LICENSES.md`; the catalog exposes a
  review status and the UI shows a warning badge. Public-domain alternatives
  are available for the real English demo/CI speech path.
* **Optional DirectML for Kokoro**: see `acceleration.py` and the testing
  section above. It is opt-in, Windows/iGPU/≥16 GB gated, and always retains
  a CPU fallback. Supertonic laughter tags remain a watch-list item.
