# AVSync — AI Video Audio Synchronizer

**Drag in a video in any language → get the same video back, re-dubbed in your language, with the emotion of every line preserved.**

Free forever. 100% offline after a one-time download. No GPU, no account, no subscription — built for a normal Windows laptop with an integrated GPU and **8 GB RAM**.

![Pipeline](https://img.shields.io/badge/pipeline-FFmpeg%20·%20Whisper%20·%20Emotion%20·%20Translate%20·%20Piper-blue)

## What it does

1. **Drop** any video file (mp4, mkv, mov, webm, avi…)
2. AVSync **transcribes** the speech (~99 languages, auto-detected), **detects speakers**, and **analyses the emotion of every single line** — loudness, speaking speed, pitch, brightness, pauses — labelling each line *happy / angry / sad / fearful / surprised / calm* with an intensity.
3. It **translates** all lines offline (with a per-line character budget so translations actually fit the timing), and you **review & edit** the result: every line, speaker, emotion and voice is fixable in a friendly table.
4. It **renders** the dub: each line is synthesized with a pitch-matched voice, performed with its emotion (faster, louder, higher…), time-fitted into its exact original slot, mixed, loudness-normalised and muxed back into your video — losslessly, in seconds or minutes depending on your laptop.

## Quick start (Windows)

1. Download/build the app (see *Building the Windows app* below).
2. First start opens the **setup wizard**: it reads your hardware, recommends a quality profile, and lets you pick which optional components to download once (transcription model, voices, translator pair, speaker detection, Emotion HD pack…). Everything shows size + license + a plain-English hint before downloading. **The core emotion engine is built in and always on — no download.**
3. Drop a video, choose the dubbing language, press **Transcribe & translate**, review, press **Render**.

User interface language: English.

## Designed for 8 GB laptops

| Profile | Transcription model | Download | RAM while listening | Best for |
|---|---|---|---|---|
| Light | Whisper `base` | ~145 MB | ~0.7 GB | Weak/older machines, clear speech |
| **Balanced** (recommended) | Whisper `small` | ~470 MB | ~1.2 GB | **8 GB DDR4 + iGPU laptops** |
| Quality | Whisper `medium` | ~1.5 GB | ~2.4 GB | Noisy audio/accents, patient users |

Key tricks that keep peak RAM ≈ 1–1.5 GB on the Balanced profile:

- **One AI model at a time.** Transcribe → unload → detect speakers → unload → emotion HD → unload → translate → unload → speak. Whisper, sherpa-onnx and Argos are never all resident.
- **CPU int8 everywhere**, no PyTorch, no CUDA. The iGPU is never needed (shared-memory iGPUs are poor AI accelerators).
- Thread counts are auto-capped (cores − 2) so Windows stays responsive.
- The installer is tiny; models/voices download only for the languages you use.

## ❤️ Emotion analysis (always on)

Emotion is a **mandatory core stage**, not an add-on:

- **Prosody engine (built in, every language):** per line it measures RMS energy, speaking rate, median pitch + pitch variation, spectral brightness, tremor and pause structure — normalised against *that speaker's own* median — and classifies the emotion with arousal/valence. Then the TTS voice *performs* it: angry lines come out faster, louder and brighter; sad lines slower and softer; surprises rise.
- **Emotion HD pack (optional download, SenseVoice):** a neural model adds emotion tags (happy/sad/angry/surprised…) fused with the prosody result — best for EN/ZH/JA/KO audio. If it's not installed, prosody labels are used; either way, **every line always has an emotion**.
- In the **Review screen** every emotion is a dropdown — if the machine misread a line, fix it with one click and the delivery follows.

Honest limits: no free CPU model re-enacts a performance 1:1 (no real laughter, no clone of the original actor). AVSync faithfully transfers timing, pauses, energy, speaker->voice matching and context-aware wording — that is 90% of what makes a dub feel acted.

## Components (all free)

| Stage | Component | License | Notes |
|---|---|---|---|
| Media | FFmpeg (LGPL build, downloaded by wizard) | LGPL-2.1+ | video stream-copied, never re-encoded |
| Speech-to-text | faster-whisper (Whisper int8, Silero VAD inside) | MIT | ~99 languages, word timings |
| Speakers | sherpa-onnx diarization (optional pack, 34 MB) | Apache-2.0 | who speaks when, per word |
| **Emotion (core)** | built-in prosody engine | MIT | always on, no download |
| Emotion HD (optional) | SenseVoice-Small int8 via sherpa-onnx | see upstream card | neural emotion tags |
| Translation | Argos Translate / OPUS-MT int8 | MIT/CC0 + CC-BY models | offline, English pivoting any→any |
| Translation+ (optional) | Qwen2.5-1.5B via llama.cpp | Apache-2.0/MIT | sees context + length budget |
| Text-to-speech | Piper voices via sherpa-onnx | Apache-2.0 runtime; per-voice dataset/training-chain review shown in-app | German/EN/ES/FR/IT/PT/NL/RU/ZH… |
| TTS quality (optional) | Kokoro-82M ONNX int8 | Apache-2.0 | more natural EN/ES/FR/IT/PT (no German); optional Windows DirectML for compatible iGPUs with ≥16 GB RAM |
| Music separation (optional) | Demucs ONNX | MIT | keep soundtrack, replace dialogue; CPU only (DirectML is unsafe for this graph) |
| GUI | Python + pywebview (Edge WebView2) | BSD/MIT | no Chromium bloat to download |

Excluded on purpose (license): NLLB-200, F5-TTS weights, XTTS-v2, Spark-TTS — all non-commercial. Voice-cloning “studio” engines are a roadmap item, not the default.

Piper voice cards are reviewed individually, including their training chain; restricted or unclear entries are badged in the Models tab. See [the voice license review](docs/VOICE_LICENSES.md) before commercial use or redistribution.

Optional **DirectML for Kokoro** is off by default. Enable it in Create/Settings only on a detected Windows iGPU with at least 16 GB RAM; AVSync falls back to CPU if the provider or inference fails. Whisper, Piper, SenseVoice and Demucs remain on CPU. Source installs with Python 3.11+ can use `pip install -e ".[directml]"` on Windows; packaged Windows builds include the runtime. Python 3.10 keeps the plain CPU runtime because the compatible DirectML 1.24 wheels require Python 3.11+.

## Run from source (Windows / Linux / macOS)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e ".[gui,dev]"
python -m avsync                 # desktop GUI (fallback: browser UI)
python -m avsync --check         # hardware report + recommendation
python -m avsync --dev-server    # browser UI on http://127.0.0.1:8765
python -m avsync --demo --dev-server   # UI + fake engines, zero downloads
```

Headless dubbing (no review step):

```bash
python -m avsync --cli-video talk.mp4 --target de --profile balanced --out talk_de.mp4
```

## Building the Windows app

On a Windows machine with Python 3.10+:

```bat
packaging\build_windows.bat
```

This creates a venv, installs dependencies and runs PyInstaller
(`packaging/AVSync.spec`) → `dist\AVSync\AVSync.exe`. The core still supports
Python 3.10; the optional Demucs and DirectML runtimes require Python 3.11+ (CI uses 3.12).
Zip the `dist\AVSync` folder to distribute. The repo's GitHub Actions workflow
(`build-windows.yml`) does the same on `windows-latest` and uploads
`AVSync-windows.zip` as an artifact. The app is unsigned unless you add a
code-signing certificate (SmartScreen: *More info → Run anyway*).

## Project layout

```
src/avsync/
  emotion.py      ❤️ mandatory emotion analysis (features, classifier, HD fusion, delivery)
  pipeline.py     two-phase orchestration (transcribe → review → render)
  engines.py      ASR / diarization / SenseVoice / translation / TTS adapters (+ fakes)
  timefit.py      fit every synthesized line into its time slot
  media.py        FFmpeg wrapper (extract, timeline, ducking, loudnorm, mux)
  catalog.py      component registry, first-run plan, downloader (verified sources)
  hardware.py     CPU/RAM/GPU detection + profile recommendation for 8 GB machines
  config.py       app-data paths (%LOCALAPPDATA%\AVSync), settings, first-run state
  api.py          GUI bridge (pywebview) + browser dev server — identical API
  ui/             English dark UI (wizard, create, review table, models, settings)
tests/            emotion / time-fit / hardware / catalog / end-to-end (fake engines)
packaging/        PyInstaller spec + Windows build scripts
docs/IMPLEMENTATION.md   architecture, budgets, decisions, roadmap
CONCEPT.md        the original research concept this app implements
```

## Tests

```bash
pip install -e ".[dev]"     # or just numpy + pytest + imageio-ffmpeg
python -m pytest -q
```

The suite covers the emotion classifier on synthetic prosody, time-fitting,
the 8 GB hardware recommendation table, the downloader (checksums, zip-slip
protection) and a full fake-engine dub of a synthetic video — no model
downloads required.

## Try the demo

`python -m avsync --demo --dev-server` (or the **Load demo project** button):
a canned EN→DE project with two speakers and eight emotional lines. Press
**Render** to hear time-fitting and mixing work end-to-end with zero downloads
(fake voices are speech-like tones — real voices come from the wizard packs).

## What's new in v0.4

* **Full dub proven end-to-end in CI** — the Windows build now stages real
  ffmpeg, Whisper, Argos and Piper voices *through the packaged exe*,
  generates a demo video with real synthesized English speech, and dubs it
  headlessly (English speech → Whisper → Argos → German Piper → mux),
  verifying an audio stream in the output. The whole real pipeline runs
  inside the shipped app — no fakes anywhere in the proof.
* **Leaner translation engine** — Argos models now run directly on
  CTranslate2 (downloaded from the public argospm index), dropping the
  `argostranslate`/torch dependency tree from the bundle entirely.
* **Batch queue** — dub several videos back to back without the review
  step (GUI queue panel, or headless `--cli-videos a.mp4 b.mp4` with a
  `batch-report.json`). A failing video is skipped and reported; the
  rest of the queue continues. The Windows CI proves it with two real
  dubs in sequence.
* **Demucs music separation hardened** — the optional pack now uses the
  real `demucs-onnx` `htdemucs` API and its managed Hugging Face cache;
  installation prewarms the model instead of expecting a flat ONNX file.
  Separation preserves the input's native sample rate (the pipeline uses
  48 kHz), and the Windows workflow includes a real `--demucs-check`
  packaged-exe proof after installing `demucs-pack` through the exe.

## What's new in v0.3

* **Real voices, proven by CI** — the Windows build now smoke-tests the
  *actual* speech engine: it downloads a real Piper voice through the app's
  own installer and synthesizes a test line inside the packaged exe
  (`--install-voice` / `--synth-check` headless modes, also handy for
  scripting). No more "works with fakes only" blind spots for TTS.
* **Kokoro voices actually work in the app** — the small Kokoro runtime
  now ships in the installer (models still download on demand).
* **Faster, safer start** — hardware detection no longer waits on
  PowerShell/WMI lookups; the app opens immediately on every machine.

## What's new in v0.2

* **🚀 One-click presets** — Standard, YouTube (−14 LUFS), Lecture
  (ducked room tone), Film & Series (broadcast −23 LUFS, keeps music & FX,
  context LLM translation), Podcast (clean voice-only). One click sets
  loudness, background mode, translator and subtitles; tweak anything after.
* **🎚️ Learned speaking rates** — after each real render AVSync measures
  each voice's natural chars/sec and uses it to size future translations,
  so lines fit their slots even better. Visible in Settings.
* **🎙️ Studio voice-cloning pack (optional)** — clones the *original*
  speaker's voice (Chatterbox, MIT) for GPUs with ≥8 GB VRAM / 16 GB RAM
  machines. Clearly badged in the Models tab; never auto-installed.
  The 8 GB iGPU laptop path stays Piper-first.
* CI now tests on **Ubuntu and Windows**, builds the Windows app on every
  push, and smoke-tests the packaged `AVSync.exe` on the runner.

## Status

v0.4 — complete pipeline + UI + wizard + packaging. With development dependencies installed, all 189 tests pass locally;
a core-only run has 186 passed and 3 environment-dependent tests skipped. The model-free suite runs on Ubuntu and Windows in CI. The Windows
CI job additionally runs real-engine proofs inside the packaged exe (ffmpeg + Whisper + Argos + Piper + Kokoro
+ Demucs, see above). Models/voices still download on the user's PC at
first start (by design — keeps the installer tiny and works offline
after). See `docs/IMPLEMENTATION.md` for the honest list of remaining
polish items, including the later laughter-tag roadmap item. Optional
Kokoro DirectML acceleration and its CPU fallback are implemented. An
experimental, source-only Vulkan/WebGPU Kokoro prototype is documented in
[the research and prototype plan](docs/VULKAN.md); it is not in the default
Windows package and has no validated Vulkan inference yet. Supertonic remains
a watch-list item. The completed Piper voice-card review is in
`docs/VOICE_LICENSES.md`.
