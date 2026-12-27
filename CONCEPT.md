# AI Video Audio Synchronizer — Concept

**Drag in a video in any language → get the same video back with fully re-dubbed audio in your chosen language. Free, offline, extremely lightweight, Windows.**

| | |
|---|---|
| Status | Concept v1.0 — researched 2026-12-26 · **implemented as v0.1** (see `docs/IMPLEMENTATION.md`). Revision 2: emotion analysis is a mandatory core stage; optional packs download at first start via wizard; hard target = iGPU laptop with 8 GB DDR4; UI = Python + pywebview (WebView2) instead of Tauri for wheel-based Windows packaging. |
| Target OS | Windows 10/11 (x64) |
| UI language | English |
| Running cost | **€0** — no APIs, no subscriptions, no GPU required, nothing leaves the machine |
| Privacy | 100 % offline after one-time model downloads |

---

## 1. Guiding principles

1. **CPU-only by default.** Every component in the default stack runs on a normal laptop CPU. A GPU is never required; it only speeds things up optionally.
2. **Small binaries, models on demand.** The installer stays tiny (~60–90 MB). Language/voice models (tens to a few hundred MB each) are downloaded once, only for the languages the user actually uses, from the built-in **Model Manager**.
3. **Free means free licenses.** Default components are MIT / Apache-2.0 / BSD / LGPL / CC-BY. Where a popular component is *non-commercial* (NC), it is either excluded from the default stack or clearly marked "personal use only". Every bundled component ships with its license text (see §9).
4. **Timing is a hard constraint.** Re-dubbed speech must fit the exact time slots of the original speech. The pipeline therefore works segment by segment and actively fits every synthesized sentence into its slot (see §5).
5. **Emotion is approximated honestly.** No free CPU model clones a performance 1:1. The app transfers what *can* be transferred: speaking speed, pauses, emphasis, loudness/pitch energy, speaker identity (voice matching), and — where available — detected emotion labels mapped to delivery presets (§6).

---

## 2. Recommended stack at a glance

| Stage | Component | License | Size | Why this one |
|---|---|---|---|---|
| Media I/O | **FFmpeg** (own LGPL build) | LGPL-2.1+ | ~30 MB | Extract audio, stream-copy video, mix, normalize. No re-encoding of video = fast and lossless. |
| Speech detection | **Silero VAD** (via whisper.cpp `--vad`) | MIT | ~1 MB | Skips music/silence → faster + fewer hallucinations. |
| Transcription (ASR) | **whisper.cpp** (ggml, quantized) | MIT | binary ~5 MB, models 75 MB–2.9 GB by tier | ~99 languages, automatic language detection, word timestamps, runs anywhere, no PyTorch. |
| Speaker diarization | **sherpa-onnx** segmentation + embeddings (ONNX) | Apache-2.0 | ~6 MB + 30–100 MB | "Who spoke when" without PyTorch (>1 GB) or Hugging-Face tokens. |
| Emotion tags (optional pack) | **SenseVoice-Small int8** via sherpa-onnx | check model card | ~228 MB | Returns emotion (happy/sad/angry/neutral…) + language per segment; very fast on CPU. Best for zh/en/ja/ko sources. |
| Translation | **Argos Translate** (OPUS-MT models, CTranslate2 int8) | MIT/CC0 code, CC-BY models | ~100–250 MB per language pair | Fully offline NMT, CPU int8, automatic pivoting via English for pairs without a direct model. |
| Translation "context pack" (optional) | **Qwen2.5-3B-Instruct Q4_K_M** via llama.cpp | Apache-2.0 | ~1.9 GB | Sees neighbouring sentences → idiomatic, emotional, length-aware translation. |
| Text-to-speech (default) | **Piper** voices (VITS/ONNX), run via its own binary or sherpa-onnx | engine MIT (original) / voices per-voice — checked in-app | ~60 MB per voice (medium) | Fastest CPU TTS (real-time factor ≈ 0.17 measured), 40+ languages incl. excellent German voices. |
| TTS "quality pack" (optional) | **Kokoro-82M** ONNX | Apache-2.0 | ~340 MB total | Noticeably more natural voices; English/ES/FR/IT/PT/JA/ZH/HI (no German), no cloning. |
| Voice-cloning "studio pack" (optional, GPU) | e.g. **Chatterbox** (MIT) / IndexTTS-2.5 / F5-TTS | MIT → custom/NC (see §5.7) | 1.5–6 GB | Only for users who want the *original speaker's* cloned voice and own a GPU. Never part of the default install. |
| Background-music separation (optional pack) | **Demucs ONNX** (htdemucs) | MIT (code + models) | ~166–316 MB | Keeps music/effects while replacing only the voice. |
| GUI shell | **Tauri 2** (Rust + WebView2) | MIT/Apache-2.0 | app ~3–10 MB | Uses the WebView2 already built into Windows 10/11 instead of bundling Chromium. Electron would add 120–250 MB. |
| Installer | NSIS (via Tauri) | zlib-style | — | Standard, free. |

**Base install budget: ~60–90 MB. Typical RAM while working: < 1.5 GB. No Python, no PyTorch, no CUDA, no admin rights needed.**

---

## 3. The pipeline, step by step

```
 video.mp4 ──► 1. Probe/extract ──► audio.wav (16 kHz mono for ASR, 44.1 kHz stereo kept for mixing)
                        │
                        ▼
              2. VAD (Silero) ──► speech regions only
                        │
                        ▼
              3. ASR (whisper.cpp) ──► segments[] {start, end, text, lang} (+ optional word times)
                        │
                        ▼
              4. Diarization (sherpa-onnx) ──► speaker id per segment ┐
              5. Emotion/prosody analysis (features ± SenseVoice) ────┤
                        │                                              ▼
                        ▼                                  enriched segments
              6. Translation (Argos; optional LLM context pack)
                 with character budget per segment (fits the time slot)
                        │
                        ▼
              7. REVIEW SCREEN — user can read/edit every translated line
                        │
                        ▼
              8. TTS per segment (Piper/Kokoro) + automatic time-fit (§5)
                        │
                        ▼
              9. Mix (duck/loudnorm) ──► mux into video (stream copy) ──► out.mp4 (+ .srt)
```

### Step 1 — Ingest & audio extraction
- Accept any container/codec FFmpeg understands (mp4, mkv, webm, avi, mov, ts…).
- Two extracts: `16 kHz mono WAV` for ASR; original stereo track kept for the final mix.
- `ffprobe` reads duration, streams, loudness; original video is **never re-encoded** (lossless, fast).

### Step 2 — Voice activity detection (Silero VAD, ~1 MB)
Passed to whisper.cpp with `--vad`. Music-only intros, silence and noise are skipped: faster transcription and far fewer Whisper hallucinations. Guard rails: `--no-speech-thold 0.6`, repetition penalty on.

### Step 3 — Transcription (whisper.cpp)
Recommended default model tiers (downloaded on demand, quantized = smaller + usually faster on CPU):

| Model | Size | RAM | Character | Use when |
|---|---|---|---|---|
| `base-q5_1` | 60 MB | ~0.4 GB | Fast, decent | Quick drafts, weak PCs |
| `small-q5_1` (default) | ~190 MB | ~0.9 GB | **Best size/quality balance, multilingual** | Everyday use |
| `large-v3-turbo-q5_0` | ~548 MB | ~1.6 GB | Near large-v3 accuracy, ~8× faster than large on GPU | Quality mode / noisy audio |

Output via `whisper-cli -ojf` (JSON with segment + word timestamps). Language auto-detected; user can override in the UI. Speed note: on a modern 8-core CPU, `small` transcribes roughly 2–5× faster than real time; `base` is near-instant. Always offer all tiers in the Model Manager and let the app benchmark on first run.

### Step 4 — Speaker diarization (sherpa-onnx, ONNX only)
- Segmentation model (pyannote-style, **5.8 MB**) + speaker embedding model (CAM++/3D-Speaker ≈ 27 MB or NeMo titanет ≈ 97 MB), executed by ONNX Runtime — **no PyTorch download (~1 GB saved), no Hugging Face account/token**.
- Speaker labels are assigned **per word**, then merged into segments, so a change of speaker mid-sentence is handled correctly.
- The user can also set the expected speaker count (1, 2, 3…, reduces errors).
- Fallback built into whisper.cpp (`small.en-tdrz` "tinydiarize") exists but is English-only, experimental and cannot assign global speaker IDs — only used if the sherpa pack is missing.
- Each speaker gets a target-language voice: the app estimates median pitch (simple autocorrelation, ~100 lines of Rust) → female/male class → pre-maps to a matching Piper/Kokoro voice. The user can override per speaker in the Review screen.

### Step 5 — Emotion & prosody analysis
Lightweight, computed from the isolated speech segments themselves:
- **Energy (RMS)** percentile, **speaking rate** (chars/sec of source), **pause structure**, punctuation (! ? …), ALL-CAPS emphasis in dialogue captions.
- Plus, optionally, **SenseVoice-Small** (228 MB int8): one fast pass returning language + emotion tag (happy / sad / angry / neutral / surprised…) + audio-event tags per segment. Excellent for zh/en/ja/ko source material; for other languages the feature heuristics above are used. No extra runtime — same ONNX Runtime as diarization.

### Step 6 — Translation
Default: **Argos Translate** (OPUS-MT models converted to CTranslate2 int8) —
- Fully offline, very fast on CPU, ~100–250 MB per language *direction* (downloaded on demand).
- 37+ languages (de, en, es, fr, it, pt, nl, pl, ru, zh, ja, ko, ar, hi, tr…); if no direct pair exists it **pivots automatically via English**, so any-to-any works as long as each hop exists.
- OPUS-MT models are CC-BY — free for private *and* commercial use.

Optional **Context pack** (for emotional/idiomatic quality): **Qwen2.5-3B-Instruct (Q4_K_M GGUF, 1.93 GB, Apache-2.0)** run by llama.cpp (~15 MB binary). It receives ±2 neighbouring segments, speaker name, a short tone instruction ("translate naturally, keep jokes and swearing natural, stay within NNN characters") and the character budget computed from the time slot (Step 8). This fixes the classic literal-translation problems: jokes, idioms, formality (with German: du/Sie), and lines that are far too long. CPU-slow but acceptable because it only translates text (seconds per minute of video), and it is a 100 % optional download.

*Not* used by default: Meta NLLB-200 distilled-600M (single model, 200 languages, 582 MB int8) — good quality, but its weights are **CC-BY-NC (non-commercial)**, so it would block commercial use of the app. Listed in the Model Manager only with an explicit "personal use only" warning, or not at all.

### Step 7 — Review screen (productivity feature)
Before rendering, the user sees all segments in a table: time, speaker, source text, translated text, emotion icon. Everything is editable. This one screen eliminates most "the translation says something wrong" complaints and lets users fix names, jokes, ASR mistakes. Rendering only starts on "Render video".

### Step 8 — TTS + automatic time fitting (the heart of the sync)
Default engine **Piper** (per-voice ~60 MB medium quality, 22.05 kHz; real-time factor ≈ 0.17 ⇒ ~6× faster than real time on a laptop CPU; 40+ languages, strong German voices such as *thorsten* (m) / *kerstin* (f)). Optional quality engine **Kokoro-82M ONNX** (Apache-2.0, 54 preset voices, ~340 MB total, RTF ≈ 0.16–0.6 CPU) for en/es/fr/it/pt/ja/zh/hi targets — more natural, but no German and no cloning.

**Time-fit algorithm (per segment, slot = [start, end] of original speech):**
1. *Budget before translating:* target chars ≈ slot duration × measured chars/sec of the chosen voice (calibrated once with a 3-sentence test). The LLM pack gets this budget directly; with Argos the length is checked after.
2. Synthesize at speed 1.0 → measured duration `d`.
3. If `d` exceeds the slot: raise speed in steps (Piper `length_scale` / Kokoro speed 1.0→1.25× max) and re-synthesize (Piper is fast enough that 2–3 attempts are cheap); remaining excess is removed with FFmpeg `atempo` (pitch-preserving WSOLA, internal LGPL code) chained in ≤20 % steps, total stretch capped at ±20 %.
4. If still too long: split the sentence at a clause boundary and place the parts back-to-back; borrow up to a few hundred ms from the following pause (never overlapping the next line's start). As a last resort the segment is flagged in the Review screen *before* rendering ("line 42 is 0.8 s too long — shorten?").
5. If `d` is shorter: slow down to 0.9× or stretch slightly; otherwise keep the silence — natural pauses are a feature, not a defect.
6. Continuous-speech scenes (no pauses): a global speed factor is computed first so the *total* speech fits, then per-segment micro-adjustments follow.

This yields lip-sync-*friendly* timing (segment-accurate, the standard for dubbed video) without any per-frame animation.

### Step 9 — Mix, normalize, mux
- Place each fitted clip sample-exactly on the timeline (FFmpeg `adelay` + `amix`/concat with silence).
- **Three background modes:**
  1. *Voice only* (default for interviews/talks): original audio dropped.
  2. *Keep background* (ducking): original track lowered ≈ −18 dB beneath the new voice via `sidechaincompress` keyed by the new voice. Simple, zero extra models; a faint "ghost" of the original voice can remain in loud scenes.
  3. *Keep music & effects* (optional **Demucs ONNX** pack, 166–316 MB, CPU via ONNX Runtime, no PyTorch): separates vocals/drums/bass/other; the vocal stem is discarded, the new voice is mixed over the "other" stem with light ducking. Best quality for films/series.
- **Loudness:** two-pass `loudnorm` to −16 LUFS (preset −14 LUFS "YouTube"), true-peak −1.5 dB → consistent, broadcast-safe output.
- **Mux:** video stream **copied** (`-c:v copy`, lossless, seconds), audio encoded AAC 192 kbps, output `.mp4` (or `.mkv`/`.webm` container matching the source). Optional soft subtitle track (target-language `.srt` embedded via `mov_text` for mp4) and/or sidecar `.srt` file. Enabled by default — costs nothing.

---

## 4. Component research in detail

### 4.1 FFmpeg (media engine) — *the only sane choice*
Anything else (GStreamer, custom decoders) is more work for less coverage. **License trap:** the popular Windows builds from gyan.dev are **GPLv3** (they statically include libx264/libx265/librubberband). Shipping them obliges you to publish corresponding source and license notices for the whole binary. Clean solution: build FFmpeg yourself with **`--disable-gpl`** (LGPL only): we never need GPL encoders because the video is stream-copied, and we avoid the `rubberband` filter (GPL) by using the built-in `atempo`. Result: ~30 MB static LGPL binary, freely redistributable. Tools used: `ffprobe`, `ffmpeg` (extract, `atempo`, `sidechaincompress`, `loudnorm`, `aresample`, mux).

### 4.2 ASR — whisper.cpp beats the alternatives for this use case
- **whisper.cpp** (MIT, C/C++): models 75 MB (tiny) → 548 MB (large-v3-turbo quantized); RAM 273 MB → ~1.6 GB. Binaries are a few MB; no Python/Torch stack. Quantization (q5) cuts size ~45 % and is usually *faster* on CPU with <0.5 % accuracy loss. 99 languages, auto-detection, `--vad`, word timestamps, JSON output. **Chosen.**
- *faster-whisper* (CTranslate2): ~2–3× faster than whisper.cpp on CPU for the same model, but drags a Python + CTranslate2 stack (~200 MB+) into a Tauri app. Rejected for the shipped app; fine for the Phase-0 prototype.
- *OpenAI whisper (PyTorch)*: multi-GB, GPU-oriented. Rejected.
- *SenseVoice via sherpa-onnx*: 228 MB int8, extremely fast (RTF 0.09–0.4), emotion tags included — but optimized for zh/en/ja/ko (+ more claimed). Offered as the optional emotion/ASR-quick pack, not the core ASR, because the user explicitly wants *arbitrary* languages.
- *Parakeet / Moonshine*: English-centric, tiny — wrong coverage.

### 4.3 VAD — Silero (~1 MB ggml)
Runs inside whisper.cpp before decoding. Removes silent/music stretches from processing ⇒big speed win on films and fewer invented lines during credits/music.

### 4.4 Diarization — sherpa-onnx ONNX vs pyannote
Classic **pyannote.audio** needs PyTorch (~1–2 GB installed), gated Hugging Face models and an account token. **sherpa-onnx** (Apache-2.0, ONNX Runtime, Rust/C++/Python bindings) ships the same class of models as plain files: segmentation 5.8 MB + embedding 27–97 MB, CPU-friendly, word-level assignment. **Chosen.** whisper.cpp's built-in tinydiarize is English-only, turn-detection only (no stable speaker IDs) — fallback only.

### 4.5 Emotion — SenseVoice (optional) + signal features (always)
SenseVoice-Small returns per-segment emotion (happy/sad/angry/neutral/fearful/surprised…) and audio events; measured emotion accuracy is model-dependent (~60 % on drama dialogue in one fine-tune study) — good enough to drive *presets*, not gospel. The always-on feature path (RMS energy, duration-vs-chars rate, punctuation) needs no model and works for every language. Both feed the mapping table in §6.

### 4.6 Translation — Argos/OPUS-MT (default), LLM pack (quality), NLLB (avoid)
- **Argos Translate / Helsinki OPUS-MT** (MIT/CC0 code; CC-BY models): bilingual int8 models via CTranslate2, pivoting via English, 37+ languages directly, hundreds of OPUS pairs convertible. Fast (<0.1 s/sentence), tiny RAM. Weakness: sentence-by-sentence, literal, no context. **Chosen as default.**
- **Qwen2.5-3B-Instruct Q4_K_M via llama.cpp** (Apache-2.0, 1.93 GB + ~15 MB binary): sees context, tone and length budget; far better jokes/idioms/formality. CPU-viable (a few tok/s–tens of tok/s depending on CPU) — acceptable for text-only workloads. **Optional pack.**
- **NLLB-200 distilled 600M int8** (582 MB, 200 languages in one model): attractive coverage, quality between Argos and LLM — but **CC-BY-NC-4.0** (Meta). Excluded from default to keep the app 100 % commercially clean. (Fine for purely private use; document the restriction if offered.)
- Cloud APIs (DeepL/Google/OpenAI): violate the €0 + offline requirements. Rejected.

### 4.7 TTS — Piper (default), Kokoro (quality), cloning engines (optional studio)
- **Piper** — VITS/ONNX, per-voice files (x_low ~28 MB/16 kHz, low ~63 MB, medium ~63 MB/22.05 kHz, high ~114 MB). Measured RTF ≈ 0.17 (≈6× real time) on a laptop Xeon; runs real-time even on a Raspberry Pi 5. 175 voices / 56 language codes in the index; German, English, Spanish, French, Italian, Portuguese, Dutch, Russian, Chinese, Arabic, Hindi… are covered. **Engineering note:** the original rhasspy/piper (MIT) was archived in Oct 2025; the maintained fork (OHF-Voice) is GPL-3.0. For a permissively-licensed product, either ship the stable MIT binary or run the same ONNX voices through **sherpa-onnx (Apache-2.0)** — and check each voice's `MODEL_CARD` license (most are permissive; a few are not). Voices are downloaded per language, so the *app* stays tiny.
- **Kokoro-82M** (Apache-2.0, ONNX ~310 MB + voices 27 MB): 54 fixed voices, 24 kHz, clearly more natural/expressive than Piper for English; CPU RTF measured 0.16–0.6 depending on machine. Limits: 510-phoneme chunks (manual splitting — our segment model already does this), **no German**, no cloning, non-English voices uneven. **Optional quality pack per target language.**
- **Supertonic 3** (99M params, 31 languages incl. German, single ~145–400 MB pack, ONNX CPU, MIT code / OpenRAIL-M weights, expression tags like `<laugh>`): genuinely interesting — but the upstream repo was **archived in Sep 2026** (unmaintained) and carries use-based license restrictions. Watch-list, not default.
- **Voice-cloning / emotional studio engines** (GPU, optional, never default):
  - *Chatterbox* (Resemble AI) — MIT weights, zero-shot cloning, English-focused; the most license-friendly cloning option.
  - *IndexTTS-2.5* (bilibili) — best emotion control (8-dim emotion vector, emotion text, reference clip; precise duration control) but ~6 GB weights, GPU ≥10 GB realistic, custom license.
  - *F5-TTS* — MIT code but **CC-BY-NC weights**, GPU, zh/en.
  - *XTTS-v2* (Coqui) — 17 languages cloning but **Coqui Public Model License = non-commercial weights**, ~11 GB total footprint.
  - *CosyVoice2 / Spark-TTS* — Apache code, weights CC-BY-NC-SA — same NC caveat.
  Verdict: offer at most one clearly-labeled "Studio (GPU, personal use)" integration later (Chatterbox for license cleanliness), driven by the *same* segment/emotion data. The core app must stay CPU-light and permissive.

### 4.8 Stem separation — Demucs ONNX (optional pack)
htdemucs exported to ONNX: 316 MB fp32 (or 166 MB fp16-weights) single model, all 4 stems, ONNX Runtime on CPU, no PyTorch; vocals SDR ≈ 8.8 dB (music-grade, occasionally artifacts under dialogue). FT 4-model bag (1.26 GB) rejected as too heavy. Used only in "Keep music & effects" mode.

### 4.9 GUI shell — Tauri 2 vs the field
- **Tauri 2** (MIT/Apache-2.0): Rust backend + system WebView2 (preinstalled on Windows 10/11; the NSIS installer can fetch the Evergreen bootstrapper only if missing — *not* bundled, saves ~127 MB). App itself ~3–10 MB, startup ~0.3–0.5 s. Frontend: vanilla TypeScript or a tiny framework; **no React needed** for this UI.
- *Electron*: +120–250 MB Chromium/Node. Rejected — the exact opposite of "extremely lightweight".
- *Python + PySide6/CustomTkinter + PyInstaller*: fastest to prototype, but a frozen app lands around 250–400 MB with a long dependency tail (this is how most existing dubbers end up). Acceptable for Phase 0 only.
- *.NET/WPF*: viable, framework-dependent installs complicate distribution. Tauri wins on size and on calling our native sidecars.

### 4.10 The "one runtime" bonus: sherpa-onnx
Diarization, SenseVoice emotion, Silero/FSMN-VAD and even Piper-voice TTS can *all* run through sherpa-onnx (Apache-2.0) + ONNX Runtime (~15–20 MB). If we adopt it for everything except whisper.cpp, the sidecar count collapses to: `ffmpeg`, `whisper-cli`, `sherpa-onnx` runtime (one small Rust/C++ helper binary), `piper` (or sherpa-TTS), `llama-cli` (optional pack). Fewer moving parts, one update channel.

---

## 5. Timing & emotion strategy (how "emotionally correct" is achieved — honestly)

Nobody can promise a perfect acted performance from free CPU tools. What *is* achievable — and what this design does — is a faithful transfer of the **delivery skeleton**:

| Signal from original | Detected how | Applied to new voice |
|---|---|---|
| Fast / excited line | chars/sec > 115 % of speaker average, high RMS | speed ×1.06–1.12, gain +1–2 dB |
| Slow / sad / tired line | chars/sec < 85 %, low RMS | speed ×0.92–0.97, gain −1–2 dB, longer pauses |
| Question | "?" + sentence-final rise (pitch slope) | keep "?", tiny final pitch lift via `asetrate`+`atempo` round-trip (≤ ±5 %) |
| Shouting / whispering | RMS percentile > 90 / < 10 | ±2–3 dB trim, speed tweak; Kokoro voice-pick toward brighter/softer preset |
| Laughter / sigh in text or audio event | SenseVoice event tag / "(laughter)" token | Supertonic `<laugh>` if installed; otherwise keep a short breath-like pause — Piper/Kokoro cannot laugh |
| Emphasis / interruptions | ALL-CAPS, "—" cut-offs | preserve punctuation; Piper reads the dash as a micro-pause |
| Emotion label (optional SenseVoice) | happy/angry/sad/neutral/surprised | maps to the rows above; with Kokoro pick a matching preset voice |

Plus the structural wins: **same speaker → same target voice**, **same pauses**, **same slot lengths**, **context-aware translation** (LLM pack) so the *words* carry the joke/anger/sorrow, and a **review screen** for the last 10 %.

Voice cloning (studio pack) is the only route to "sounds like the same person" — and even then the emotion comes from tags/vectors, not magic.

---

## 6. GUI concept (English, dark, drag-and-drop first)

**Screens**
1. **Drop zone / home** — big drop area ("Drop a video…"), recent jobs, hardware badge ("CPU: 8 threads · RAM 16 GB · recommended model: small-q5_1").
2. **Setup** — source language (Auto), target language (with download prompt if the pair/voices are missing), background mode (Voice only / Keep background / Keep music), output format (mp4/mkv), subtitles toggle, engine picks (ASR tier, TTS engine) with size labels.
3. **Progress** — pipeline stepper (Extract → Listen → Translate → Voices → Mix) with per-stage progress bars, elapsed/ETA, **Cancel** button. Jobs run as cancellable child processes.
4. **Review & edit** — segment table (time, speaker chip, original, translation, emotion dot, ⚠ length warning). Edit inline; "Re-time" happens automatically. Voice per speaker dropdowns at the top.
5. **Model Manager** — packs with sizes: Whisper models, VAD, Piper voices per language, Kokoro, Argos pairs, SenseVoice emotion pack, Demucs pack, LLM translation pack. Download (with SHA-256 verification), delete, disk usage. Nothing is bundled that isn't needed.
6. **Settings** — threads, output folder, loudness preset (−16 LUFS / −14 LUFS), hardware acceleration toggles (CPU by default; optional Windows DirectML for Kokoro on a compatible iGPU with ≥16 GB RAM, with CPU fallback; Demucs stays CPU), about/licenses page listing every bundled component.

**Interaction details:** drag-and-drop anywhere (file association for video extensions), keyboard-friendly table editing, all background work cancellable, crash-safe (partial renders kept in a temp job folder under `%LOCALAPPDATA%`).

---

## 7. Size & performance budget

| Piece | Installer | Downloaded on demand | RAM (typical) |
|---|---|---|---|
| Tauri app | 3–10 MB | — | window idle 30–80 MB |
| FFmpeg (LGPL static) | ~30 MB | — | <100 MB |
| whisper-cli | ~5 MB | models 60 MB–548 MB | 0.4–1.6 GB by tier |
| Silero VAD | ~1 MB | — | negligible |
| sherpa-onnx runtime + diarization | ~20 MB | 33–103 MB | ~0.3 GB |
| Piper engine | ~15 MB | ~63 MB per voice | ~0.3 GB |
| Argos + CTranslate2 | ~40 MB | 100–250 MB per pair | ~0.5 GB |
| **Base total** | **≈ 75–110 MB installer** | only what's used | **peak ≈ 1–1.5 GB** |
| Optional: Kokoro pack | — | ~340 MB | ~0.7 GB |
| Optional: SenseVoice emotion | — | ~228 MB | ~0.5 GB |
| Optional: Demucs ONNX | — | 166–316 MB | ~1 GB |
| Optional: LLM translation | — | ~1.9 GB | ~2.5 GB |

**Indicative runtime** (10-min video, modern 8-core CPU): ASR (`small`) ~1–3 min, diarization ~0.5–1 min, translation seconds (Argos) to ~1–2 min (LLM pack), TTS ~0.5 min, mix/mux <0.5 min ⇒ **roughly 3–6 minutes end-to-end**, fully CPU. Weaker 4-core machines: multiply by ~2–3. Everything is cancellable and resumable per stage.

**Minimum hardware:** Windows 10 22H2+, 4 CPU cores, 8 GB RAM, 2 GB free disk (+ models). Recommended: 8 cores, 16 GB RAM. A GPU is optional acceleration only (llama.cpp CUDA / studio TTS).

---

## 8. Build & packaging plan

- **Repo layout:** `src-tauri/` (Rust shell + pipeline commands + sidecar process management), `ui/` (vanilla TS + CSS, built to static assets), `sidecars/` (pinned `ffmpeg`, `whisper-cli`, `piper`/sherpa helper, `llama-cli` — downloaded at build time with checksums, or built in CI), `models/` (runtime downloads under `%LOCALAPPDATA%/AiVideoDubber/`), `pipeline/` (segment logic shared between GUI and a CLI mode `--headless` for testing/batch).
- **Tauri sidecars:** binaries declared per-target-triple (`ffmpeg-x86_64-pc-windows-msvc.exe`, …), spawned with streamed stdout/stderr → progress events via Tauri channels.
- **Installer:** NSIS via Tauri bundler; WebView2 Evergreen bootstrapper *downloaded only if missing* (offline installer would add ~127 MB — avoid).
- **Updates:** app updates via GitHub Releases (free); model index as a signed JSON on the repo (name, URL, SHA-256, size, license) fetched by the Model Manager.
- **Code signing:** an EV/OV certificate is the *only* paid item in this entire concept and only removes the SmartScreen warning. For a free/personal release: ship unsigned and document the one-click "More info → Run anyway". Zero cost maintained.
- **CI:** GitHub Actions (free for public repos) builds the LGPL FFmpeg + whisper.cpp sidecars from pinned sources, runs the pipeline test-suite (§10), and produces the NSIS installer.

---

## 9. Licensing compliance checklist (default stack = 100 % free, even commercially)

| Component | License | Action |
|---|---|---|
| Tauri 2 / Rust crates | MIT or Apache-2.0 | ship `LICENSE` files; generate notices |
| FFmpeg (own build `--disable-gpl`) | LGPL-2.1+ | build without GPL codecs; ship license + relinkable objects or shared libs note |
| whisper.cpp + models | MIT / model terms permissive | ship MIT text |
| Silero VAD | MIT | include notice |
| sherpa-onnx + ONNX Runtime | Apache-2.0 | include notice |
| Piper original binary | MIT (archived upstream) | or use sherpa-onnx TTS; **per-voice**: check each voice's MODEL_CARD before offering it (most permissive, some restricted) |
| Kokoro-82M | Apache-2.0 | include notice |
| Argos Translate | MIT/CC0 | include notice |
| OPUS-MT models | CC-BY (per pair) | attribution page in app |
| Demucs (optional pack) | MIT | include notice |
| Qwen2.5-3B GGUF (optional pack) | Apache-2.0 | include notice |
| SenseVoice (optional pack) | verify upstream model card before redistributing | gate behind license check |
| **Excluded from default** | NLLB-200 (CC-BY-NC), F5-TTS weights (CC-BY-NC), XTTS-v2 (CPML), Spark-TTS weights (CC-BY-NC-SA), IndexTTS (bilibili custom) | only as clearly-labeled "personal use" extras, off by default |

**Rule:** nothing enters the default installer unless its license allows free redistribution *and* commercial use. Personal-use-only packs are opt-in with a warning dialog.

---

## 10. Roadmap — the simplest path first

**Phase 0 — CLI prototype (validate quality, ~1–2 weeks of evenings)**
Python script (uv/pip) wiring the exact same binaries: `ffmpeg` extract → `whisper-cli` (`small-q5_1`, `--vad -ojf`) → Argos Translate → Piper → naive per-slot assembly with `atempo`. Goal: dub 3 sample videos (EN talk → DE, ES movie scene → DE, ZH clip → EN) and *listen*. No GUI yet. Tune the time-fit caps here — they're the cheapest thing to get right early.

**Phase 1 — MVP GUI**
Tauri 2 shell: drop zone, setup screen, pipeline runner with progress + cancel, Model Manager v1 (ASR tiers, VAD, Argos pairs, Piper voices). Output mp4 + optional .srt. Segment editing can be a plain text file export/import at this stage.

**Phase 2 — Review screen + speakers + emotion**
Segment table editor with length warnings, diarization (sherpa-onnx) + automatic voice matching, prosody presets from §5, loudnorm presets, background ducking mode.

**Phase 3 — Optional packs**
Kokoro quality pack, SenseVoice emotion pack, Demucs "keep music" mode, LLM translation pack (context/character budgets), batch queue (multiple files), MKV/WebM output.

**Phase 4 — Polish & publish**
Model-index updates, first-run benchmark wizard ("we recommend model X for your PC"), keyboard shortcuts, presets (YouTube/lecture/film), public beta on GitHub Releases, feedback loop on voices/time-fit.

Studio voice-cloning (Chatterbox/IndexTTS) is a Phase-5 stretch goal, deliberately last: it breaks the "lightweight CPU" promise and needs the license homework of §4.7.

---

## 11. Testing & acceptance criteria

- **Golden set:** 6 short clips (EN→DE interview, DE→EN lecture, ES→DE film scene with music, ZH→EN drama, multi-speaker podcast, noisy vlog). Expected: no crashes, output plays in VLC/browser, segment drift < 120 ms at segment ends, no word of the original voice audible in "voice only" mode.
- **Timing:** ≥ 95 % of segments fit their slot without manual edits; every violation is flagged in Review *before* rendering.
- **Loudness:** integrated loudness within ±0.5 LU of preset; true-peak ≤ −1.0 dB.
- **Size:** base installer ≤ 120 MB; idle RAM ≤ 250 MB; peak during `small` ASR ≤ 1.5 GB on the reference machine.
- **Offline proof:** airplane-mode test — after model download, full pipeline runs with networking disabled.
- **License audit:** script in CI verifies every bundled file against the allow-list of §9.

---

## 12. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Whisper hallucinates on music/silence | Silero VAD first, `--no-speech-thold`, repetition penalty, Review screen |
| Overlapping speakers / crosstalk | Word-level diarization, optional speaker-count setting, merge backchannels ("yeah", "mhm") |
| Translation much longer than slot (e.g. EN→DE +30 %) | Character budget to translator, speed-up + stretch ladder, split-at-clause, pre-render warnings, LLM pack rephrasing |
| Singing / heavy accents | Accept imperfection gracefully; suggest larger ASR tier; Review editing |
| Original voice bleeding through in ducking mode | Default to "voice only"; Demucs pack for music cases; warn in UI |
| Piper upstream archived / fork is GPL | Ship MIT original binary or sherpa-onnx (Apache) runtime; pin versions + checksums |
| Voice licenses vary | Per-voice license shown in Model Manager; only permissive voices offered by default |
| Windows SmartScreen on unsigned installer | Documented one-click bypass; optional paid certificate later |

---

## 13. Bottom line

A **~100 MB Tauri installer**, sidecars **FFmpeg (LGPL) + whisper.cpp + Piper/sherpa-onnx + Argos**, models downloaded only when needed, runs **100 % offline on any modern CPU laptop for €0** — and the optional packs (Kokoro, SenseVoice emotion, Demucs music-keeping, LLM context translation) layer quality on top without ever breaking the lightweight default. The honest ceiling for "emotional correctness" on CPU is *faithful delivery transfer* (timing, pauses, energy, speaker-matched voices, context-aware wording); true same-voice cloning exists in the free ecosystem but needs a GPU and license care, so it is an optional endgame — not the foundation.

### Key sources
- whisper.cpp models/quantization/VAD: <https://github.com/ggml-org/whisper.cpp>
- Piper voices, tiers, benchmarks: <https://rhasspy.github.io/piper-samples/> · <https://github.com/OHF-Voice/piper1-gpl>
- Kokoro-82M (Apache-2.0, 54 voices, ONNX sizes/speed): <https://huggingface.co/hexgrad/Kokoro-82M> · <https://github.com/thewh1teagle/kokoro-onnx>
- Supertonic 3 (99M, 31 languages incl. de, OpenRAIL-M, archived): <https://huggingface.co/Supertone/supertonic-3>
- sherpa-onnx (diarization, SenseVoice, VAD): <https://github.com/k2-fsa/sherpa-onnx>
- tinydiarize limits: <https://github.com/akashmjn/tinydiarize>
- Argos Translate / OPUS-MT: <https://github.com/argosopentech/argos-translate> · <https://github.com/Helsinki-NLP/OPUS-MT>
- NLLB-200 distilled int8 + CC-BY-NC: <https://huggingface.co/facebook/nllb-200-distilled-600M>
- Qwen2.5-3B-Instruct GGUF Q4_K_M (1.93 GB): <https://huggingface.co/Qwen/Qwen2.5-3B-Instruct>
- Demucs ONNX packs: <https://huggingface.co/StemSplitio/htdemucs-onnx>
- F5-TTS / IndexTTS-2 / XTTS licensing & VRAM: <https://github.com/SWivid/F5-TTS> · <https://github.com/index-tts/index-tts>
- FFmpeg Windows builds & GPLv3 note: <https://www.gyan.dev/ffmpeg/builds/>
- Tauri vs Electron size: <https://v2.tauri.app/concept/architecture/>
