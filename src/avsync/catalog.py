"""Component catalog, first-run download plan and the downloader.

Philosophy (per product requirements):

* The installer is tiny. Everything heavy — Whisper models, TTS voices,
  translation pairs, optional packs — is downloaded **once, at first start**,
  through a wizard that explains each item (size, license, what it is for)
  and lets the user opt in/out. Core pieces are locked; optional packs are
  clearly labelled with hints and warnings.
* Voice downloads come from the sherpa-onnx GitHub release ``tts-models``
  (the same Piper voices, Apache-2.0 *runtime*), FFmpeg from the BtbN
  **LGPL** Windows build, SenseVoice/diarization models from sherpa-onnx
  GitHub releases / Hugging Face, Kokoro from its GitHub release, and the
  optional LLM pack from llama.cpp + a Qwen2.5 GGUF.
* Every download verifies size/integrity where upstream publishes hashes and
  extracts archives defensively (path-traversal safe).

This module only uses the standard library at import time; heavy optional
integrations (faster-whisper model download, Argos) are imported lazily.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import threading
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .hardware import PROFILE_INFO

UA = "AVSync/0.1 (+https://github.com/AndrexTheDev/Ai-Video-audio-synchronizer)"

LANGUAGES = [
    ("en", "English"), ("de", "German"), ("es", "Spanish"), ("fr", "French"),
    ("it", "Italian"), ("pt", "Portuguese"), ("nl", "Dutch"), ("pl", "Polish"),
    ("ru", "Russian"), ("uk", "Ukrainian"), ("zh", "Chinese"), ("ja", "Japanese"),
    ("ko", "Korean"), ("ar", "Arabic"), ("hi", "Hindi"), ("tr", "Turkish"),
    ("sv", "Swedish"), ("da", "Danish"), ("fi", "Finnish"), ("cs", "Czech"),
]
LANG_NAMES = dict(LANGUAGES)

WHISPER_MODEL_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "Systran/faster-whisper-large-v3-turbo",
}

SHERPA_TTS_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models"


# --------------------------------------------------------------------------
# Voices
# --------------------------------------------------------------------------

@dataclass
class Voice:
    id: str                      # e.g. de_DE-thorsten-medium
    display: str
    lang: str                    # target language code
    gender: str                  # female | male
    engine: str = "piper"        # piper | kokoro
    size_mb: float = 63.0
    asset_name: str = ""         # sherpa-onnx tar.bz2 (piper only)
    default_selected: bool = False
    license_note: str = "Piper voice — see bundled MODEL_CARD; check before commercial redistribution of the voice itself."
    license_status: str = ""       # restricted | review_required | public_domain

    @property
    def component_id(self) -> str:
        return f"voice-{self.id}"


PIPER_VOICES = [
    Voice("de_DE-thorsten-medium", "Thorsten (male)", "de", "male", size_mb=65,
          asset_name="vits-piper-de_DE-thorsten-medium.tar.bz2", default_selected=True,
          license_status="restricted",
          license_note="Dataset CC0; shipped archive was finetuned from Lessac (research-only). Not cleared for commercial use; see bundled MODEL_CARD."),
    Voice("de_DE-kerstin-low", "Kerstin (female)", "de", "female", size_mb=62,
          asset_name="vits-piper-de_DE-kerstin-low.tar.bz2", default_selected=True,
          license_status="restricted",
          license_note="Dataset CC0; shipped archive was finetuned from Ryan (non-commercial). Not cleared for commercial use; see bundled MODEL_CARD."),
    Voice("de_DE-thorsten_emotional-medium", "Thorsten Emotional (male, expressive)", "de", "male", size_mb=65,
          asset_name="vits-piper-de_DE-thorsten_emotional-medium.tar.bz2", license_status="restricted",
          license_note="Dataset CC0; shipped archive was finetuned from Thorsten, whose shipped archive was finetuned from Lessac. Not cleared for commercial use; see bundled MODEL_CARD."),
    Voice("en_US-lessac-medium", "Lessac (male)", "en", "male", size_mb=63,
          asset_name="vits-piper-en_US-lessac-medium.tar.bz2", default_selected=True, license_status="restricted",
          license_note="Lessac Blizzard 2013 terms: research/exploration only; commercial use not cleared. See bundled MODEL_CARD."),
    Voice("en_US-amy-medium", "Amy (female)", "en", "female", size_mb=63,
          asset_name="vits-piper-en_US-amy-medium.tar.bz2", default_selected=True, license_status="restricted",
          license_note="Dataset license See URL; shipped archive was finetuned from Lessac. Not cleared for commercial use; see bundled MODEL_CARD."),
    Voice("en_US-ljspeech-medium", "LJ Speech (female)", "en", "female", size_mb=63,
          asset_name="vits-piper-en_US-ljspeech-medium.tar.bz2", license_status="public_domain",
          license_note="Public-domain dataset; shipped archive says trained from scratch. See bundled MODEL_CARD; not legal advice."),
    Voice("en_US-kristin-medium", "Kristin (female)", "en", "female", size_mb=63,
          asset_name="vits-piper-en_US-kristin-medium.tar.bz2", license_status="public_domain",
          license_note="Public-domain LibriVox dataset; shipped archive says trained from scratch. See bundled MODEL_CARD; not legal advice."),
    Voice("en_US-norman-medium", "Norman (male)", "en", "male", size_mb=63,
          asset_name="vits-piper-en_US-norman-medium.tar.bz2", license_status="public_domain",
          license_note="Public-domain LibriVox dataset; shipped archive says trained from scratch. See bundled MODEL_CARD; not legal advice."),
    Voice("es_ES-sharvard-medium", "Sharvard (male)", "es", "male", size_mb=63,
          asset_name="vits-piper-es_ES-sharvard-medium.tar.bz2", default_selected=True, license_status="restricted",
          license_note="Dataset CC BY 3.0; shipped archive was finetuned from Lessac. Attribution and Lessac restrictions apply; not cleared for commercial use; see bundled MODEL_CARD."),
    Voice("es_ES-carlfm-x_low", "CarlFM (male, low quality)", "es", "male", size_mb=28,
          asset_name="vits-piper-es_ES-carlfm-x_low.tar.bz2", license_status="public_domain",
          license_note="Public-domain dataset; shipped archive says trained from scratch. See bundled MODEL_CARD; not legal advice."),
    Voice("fr_FR-tom-medium", "Tom (male)", "fr", "male", size_mb=63,
          asset_name="vits-piper-fr_FR-tom-medium.tar.bz2", default_selected=True, license_status="restricted",
          license_note="Dataset AGPLv3; training section says See URL. Not cleared for commercial redistribution; see bundled MODEL_CARD."),
    Voice("it_IT-paola-medium", "Paola (female)", "it", "female", size_mb=63,
          asset_name="vits-piper-it_IT-paola-medium.tar.bz2", default_selected=True, license_status="restricted",
          license_note="Dataset license See URL; shipped archive was finetuned from Lessac. Not cleared for commercial use; see bundled MODEL_CARD."),
    Voice("it_IT-riccardo-x_low", "Riccardo (male, telephone quality)", "it", "male", size_mb=28,
          asset_name="vits-piper-it_IT-riccardo-x_low.tar.bz2", license_status="review_required",
          license_note="M-AILABS dataset; card says See URL; trained from scratch. Custom terms require review before commercial redistribution; see bundled MODEL_CARD."),
    Voice("pt_BR-jeff-medium", "Jeff (male)", "pt", "male", size_mb=63,
          asset_name="vits-piper-pt_BR-jeff-medium.tar.bz2", default_selected=True, license_status="restricted",
          license_note="Dataset CC0; shipped archive was finetuned from Lessac. Not cleared for commercial use; see bundled MODEL_CARD."),
    Voice("nl_NL-ronnie-medium", "Ronnie (male)", "nl", "male", size_mb=63,
          asset_name="vits-piper-nl_NL-ronnie-medium.tar.bz2", default_selected=True, license_status="restricted",
          license_note="Dataset CC0; shipped archive was finetuned from Lessac. Not cleared for commercial use; see bundled MODEL_CARD."),
    Voice("ru_RU-irina-medium", "Irina (female)", "ru", "female", size_mb=63,
          asset_name="vits-piper-ru_RU-irina-medium.tar.bz2", default_selected=True, license_status="restricted",
          license_note="Dataset license Unknown; shipped archive was finetuned from Lessac. Not cleared for commercial use; see bundled MODEL_CARD."),
    Voice("zh_CN-huayan-medium", "Huayan (female)", "zh", "female", size_mb=80,
          asset_name="vits-piper-zh_CN-huayan-medium.tar.bz2", default_selected=True, license_status="restricted",
          license_note="Dataset license Unknown; shipped archive was finetuned from Lessac. Not cleared for commercial use; see bundled MODEL_CARD."),
]

KOKORO_VOICES = [
    Voice("af_heart", "Kokoro Heart (female, EN)", "en", "female", engine="kokoro", size_mb=0,
          license_note="Kokoro-82M weights: Apache-2.0."),
    Voice("af_bella", "Kokoro Bella (female, EN)", "en", "female", engine="kokoro", size_mb=0,
          license_note="Kokoro-82M weights: Apache-2.0."),
    Voice("am_adam", "Kokoro Adam (male, EN)", "en", "male", engine="kokoro", size_mb=0,
          license_note="Kokoro-82M weights: Apache-2.0."),
    Voice("bf_emma", "Kokoro Emma (female, EN-GB)", "en", "female", engine="kokoro", size_mb=0,
          license_note="Kokoro-82M weights: Apache-2.0."),
    Voice("bm_george", "Kokoro George (male, EN-GB)", "en", "male", engine="kokoro", size_mb=0,
          license_note="Kokoro-82M weights: Apache-2.0."),
    Voice("ef_dora", "Kokoro Dora (female, ES)", "es", "female", engine="kokoro", size_mb=0,
          license_note="Kokoro-82M weights: Apache-2.0."),
    Voice("em_alex", "Kokoro Alex (male, ES)", "es", "male", engine="kokoro", size_mb=0,
          license_note="Kokoro-82M weights: Apache-2.0."),
    Voice("ff_siwis", "Kokoro Siwis (female, FR)", "fr", "female", engine="kokoro", size_mb=0,
          license_note="Kokoro-82M weights: Apache-2.0."),
    Voice("if_sara", "Kokoro Sara (female, IT)", "it", "female", engine="kokoro", size_mb=0,
          license_note="Kokoro-82M weights: Apache-2.0."),
    Voice("im_nicola", "Kokoro Nicola (male, IT)", "it", "male", engine="kokoro", size_mb=0,
          license_note="Kokoro-82M weights: Apache-2.0."),
    Voice("pf_dora", "Kokoro Dora (female, PT)", "pt", "female", engine="kokoro", size_mb=0,
          license_note="Kokoro-82M weights: Apache-2.0."),
    Voice("pm_alex", "Kokoro Alex (male, PT)", "pt", "male", engine="kokoro", size_mb=0,
          license_note="Kokoro-82M weights: Apache-2.0."),
]

ALL_VOICES = PIPER_VOICES + KOKORO_VOICES


def voices_for_lang(lang: str) -> list[Voice]:
    return [v for v in ALL_VOICES if v.lang == lang]


# --------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------

@dataclass
class FileSpec:
    url: str
    dest_rel: str                       # relative to app-data dir
    extract_to: str | None = None       # if set, extract archive there (flattened)


@dataclass
class Component:
    id: str
    name: str
    category: str                       # core | optional | language | model
    size_mb: float
    license: str
    description: str
    hint: str = ""
    locked: bool = False                # always installed in first-run plan
    default_selected: bool = False
    spec_kind: str = "bundled"          # bundled|files|github_latest|faster_whisper|argos
    files: list = field(default_factory=list)
    github_repo: str = ""
    asset_contains: list = field(default_factory=list)
    asset_excludes: list = field(default_factory=list)
    dest_rel: str = ""                  # extraction dir for archives
    whisper_size: str = ""              # for asr-model (resolved per profile)
    argos_pairs: list = field(default_factory=list)  # [(src,dst),...]
    pip_package: str = ""               # for spec_kind == "pip_install"
    license_status: str = ""            # optional voice-card review state

    def to_dict(self, status: dict | None = None, ctx: "DownloadContext | None" = None) -> dict:
        size = self.size_mb
        if self.id == "asr-model" and ctx is not None:
            size = PROFILE_INFO.get(ctx.profile, {}).get("model_size_mb", size)
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "size_mb": size,
            "license": self.license,
            "license_status": self.license_status,
            "description": self.description,
            "hint": self.hint,
            "locked": self.locked,
            "default_selected": self.default_selected,
            "installed": bool(status and status.get("installed")),
            "status_detail": (status or {}).get("detail", ""),
        }


@dataclass
class DownloadContext:
    target_lang: str = "de"
    source_lang: str = "en"
    profile: str = "balanced"
    whisper_model: str = "small"


def _seg_url() -> str:
    return ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2")


def _embed_url() -> str:
    return ("https://huggingface.co/csukuangfj/sherpa-onnx-3dspeaker-speaker-embedding-models/"
            "resolve/main/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx")


STATIC_COMPONENTS: list[Component] = [
    Component(
        id="ffmpeg", name="FFmpeg media engine (LGPL build)", category="core", size_mb=80,
        license="LGPL-2.1+ (custom build without GPL codecs)",
        description="Cuts audio from your video and muxes the result back. The video itself is copied losslessly, never re-encoded.",
        hint="Required. On Windows AVSync downloads the portable LGPL build once; a system FFmpeg (winget install ffmpeg) is used automatically if present.",
        locked=True, default_selected=True, spec_kind="github_latest",
        github_repo="BtbN/FFmpeg-Builds", asset_contains=["win64-lgpl"],
        asset_excludes=["shared"], dest_rel="components/ffmpeg",
    ),
    Component(
        id="emotion-core", name="Emotion analysis — prosody engine", category="core", size_mb=0,
        license="MIT (part of AVSync)",
        description="Mandatory core stage: measures loudness, speaking rate, pitch, brightness and pauses of every line and labels its emotion (happy, angry, sad, …) with intensity, then performs it with the new voice.",
        hint="Always on. No download, no GPU, works in every language. This is what makes the dub sound acted instead of read aloud.",
        locked=True, default_selected=True, spec_kind="bundled",
    ),
    Component(
        id="whisper-runtime", name="Speech recognition runtime (faster-whisper)", category="core", size_mb=0,
        license="MIT",
        description="Transcribes speech in ~99 languages with automatic language detection and word timings, CPU int8.",
        hint="Included in the app. The actual language model is the separate 'asr-model' download below.",
        locked=True, default_selected=True, spec_kind="bundled",
    ),
    Component(
        id="tts-runtime", name="Voice synthesis runtime (sherpa-onnx)", category="core", size_mb=0,
        license="Apache-2.0",
        description="Runs the Piper voices (and the optional packs) fully offline on CPU.",
        hint="Included in the app. Voice packs for your target language are listed below.",
        locked=True, default_selected=True, spec_kind="bundled",
    ),
    Component(
        id="vad", name="Silence/music detector (Silero VAD)", category="core", size_mb=0,
        license="MIT",
        description="Skips music-only and silent stretches before transcription — faster and far fewer invented lines.",
        hint="Included in the app (ships with faster-whisper).",
        locked=True, default_selected=True, spec_kind="bundled",
    ),
    Component(
        id="asr-model", name="Transcription model (Whisper)", category="model", size_mb=470,
        license="MIT (model weights)",
        description="The multilingual Whisper model chosen by your quality profile. Runs on CPU with int8 quantisation; sized for 8 GB laptops.",
        hint="Downloaded once from Hugging Face. You can switch size later in the Models tab (Light=base 145 MB, Balanced=small 470 MB, Quality=medium 1.5 GB).",
        default_selected=True, spec_kind="faster_whisper",
    ),
    Component(
        id="diarization-pack", name="Speaker detection pack", category="optional", size_mb=34,
        license="Apache-2.0 (sherpa-onnx) / model terms upstream",
        description="Detects *who* speaks when, so each person gets their own matched dubbing voice. Only ~34 MB thanks to ONNX models.",
        hint="Recommended if your videos contain conversations or interviews. Single-speaker videos work fine without it.",
        default_selected=True, spec_kind="files",
        files=[
            FileSpec(_seg_url(), "components/diarization/_seg.tar.bz2",
                     extract_to="components/diarization/segmentation"),
            FileSpec(_embed_url(), "components/diarization/embedding/campplus.onnx"),
        ],
    ),
    Component(
        id="sensevoice-hd", name="Emotion HD pack (SenseVoice)", category="optional", size_mb=230,
        license="Check upstream model card (FunASR/SenseVoice)",
        description="Neural emotion recognition per line (happy/sad/angry/surprised + speech events). Fused with the always-on prosody engine for more accurate labels.",
        hint="Strongly recommended — emotion is a headline feature. Best results for Chinese/English/Japanese/Korean audio; the prosody engine covers all other languages. Runs on CPU after transcription (models never overlap in RAM).",
        default_selected=True, spec_kind="files",
        files=[
            FileSpec(
                "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
                "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2",
                "components/sensevoice/_sense.tar.bz2",
                extract_to="components/sensevoice",
            ),
        ],
    ),
    Component(
        id="kokoro-pack", name="Kokoro voices pack (quality)", category="optional", size_mb=140,
        license="Apache-2.0",
        description="Noticeably more natural preset voices (82M model, ONNX int8) for English, Spanish, French, Italian and Portuguese.",
        hint="Optional quality upgrade. IMPORTANT: Kokoro has no German voices and cannot clone voices. Piper voices remain the default for German and flexibility.",
        default_selected=False, spec_kind="files",
        files=[
            FileSpec("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.int8.onnx",
                     "components/kokoro/kokoro-v1.0.int8.onnx"),
            FileSpec("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin",
                     "components/kokoro/voices-v1.0.bin"),
        ],
    ),
    Component(
        id="demucs-pack", name="Keep-music separation pack (Demucs)", category="optional", size_mb=320,
        license="MIT",
        description="Separates vocals from music/effects so the original soundtrack survives while only the dialogue is replaced.",
        hint="Optional. Only needed for films/series with loud music. WARNING: slow on older 8 GB laptops (can take several minutes per 10 min of video). The built-in 'ducking' mode is the lightweight alternative.",
        default_selected=False, spec_kind="demucs",
        files=[],
    ),
    Component(
        id="llm-runtime", name="Context translation runtime (llama.cpp)", category="optional", size_mb=15,
        license="MIT",
        description="Runs the optional context-aware translator. It sees neighbouring lines, speaker and emotion, and translates jokes/idioms/length-to-fit far better.",
        hint="Optional. Only needed together with the LLM model below. CPU-only build (no CUDA/iGPU needed).",
        default_selected=False, spec_kind="github_latest",
        github_repo="ggml-org/llama.cpp", asset_contains=["bin-win-cpu-x64"],
        asset_excludes=["arm64"], dest_rel="components/llama",
    ),
    Component(
        id="llm-model", name="Context translation model (Qwen2.5 1.5B)", category="optional", size_mb=990,
        license="Apache-2.0",
        description="Small multilingual LLM (GGUF Q4, ~1 GB) for smarter, emotional, length-aware translations. Sized to fit comfortably in 8 GB RAM.",
        hint="Optional. Big download and slower than the built-in offline translator (seconds per line on CPU). Needs the llama.cpp runtime above. The default translator is fully offline and instant — pick this only if translation *quality* matters more than speed.",
        default_selected=False, spec_kind="files",
        files=[
            FileSpec("https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
                     "components/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf"),
        ],
    ),
    Component(
        id="chatterbox-pack", name="🎙️ Studio voice cloning pack (Chatterbox)", category="optional", size_mb=4500,
        license="MIT (code and weights)",
        description="Clones the ORIGINAL speaker's voice (zero-shot from a few seconds of their speech), so the dub sounds like the same actor speaking your language. Emotion delivery still applies (exaggeration + speed/gain/pitch DSP).",
        hint="STUDIO PACK for powerful machines only: needs an NVIDIA GPU with at least 8 GB VRAM (16 GB RAM recommended) and ~4.5 GB for PyTorch + weights. On an 8 GB iGPU laptop this will NOT run well — Piper voices are the right default there. From source it installs into your Python env; in the packaged app use a sidecar venv via AVSYNC_CHATTERBOX_PYTHON (see docs).",
        default_selected=False, spec_kind="pip_install", pip_package="chatterbox-tts",
    ),
]


def _voice_component(voice: Voice) -> Component:
    url = f"{SHERPA_TTS_BASE}/{voice.asset_name}"
    return Component(
        id=voice.component_id,
        name=f"Voice: {voice.display} ({LANG_NAMES.get(voice.lang, voice.lang)})",
        category="language",
        size_mb=voice.size_mb,
        license=voice.license_note,
        license_status=voice.license_status,
        description=f"Offline Piper voice for {LANG_NAMES.get(voice.lang, voice.lang)} ({voice.gender}). Matched automatically to speakers by pitch.",
        hint="Download once; switch voices anytime in the Review screen.",
        default_selected=voice.default_selected,
        spec_kind="files",
        files=[FileSpec(url, f"voices/_pkg/{voice.id}.tar.bz2", extract_to=f"voices/{voice.id}")],
    )


def _argos_component(src: str, dst: str, default: bool) -> Component:
    return Component(
        id=f"argos-{src}-{dst}",
        name=f"Translator: {LANG_NAMES.get(src, src)} → {LANG_NAMES.get(dst, dst)}",
        category="language",
        size_mb=180,
        license="MIT/CC0 code · CC-BY models (OPUS-MT)",
        description="Offline neural translation pair (int8, CPU). Any-to-any works via automatic English pivoting when you install the needed hops.",
        hint="Downloaded once. Additional language pairs are fetched automatically the first time you transcribe a new source language.",
        default_selected=default,
        spec_kind="argos",
        argos_pairs=[(src, dst)],
    )


def all_components(ctx: DownloadContext) -> list[Component]:
    comps: list[Component] = list(STATIC_COMPONENTS)
    for voice in PIPER_VOICES:
        if voice.lang == ctx.target_lang:
            comps.append(_voice_component(voice))
    tgt = ctx.target_lang
    if tgt != "en":
        comps.append(_argos_component("en", tgt, default=True))
        comps.append(_argos_component(tgt, "en", default=False))
    return comps


def component_by_id(comp_id: str, ctx: DownloadContext) -> Component | None:
    for c in all_components(ctx):
        if c.id == comp_id:
            return c
    # Voice components for other languages may be requested by id (Models tab
    # for a previously selected target language).
    for voice in PIPER_VOICES:
        if voice.component_id == comp_id:
            return _voice_component(voice)
    for c in STATIC_COMPONENTS:
        if c.id == comp_id:
            return c
    return None


def build_first_run_plan(ctx: DownloadContext, selected_ids: set[str]) -> dict:
    """Ordered download plan + total size for the wizard."""
    plan: list[Component] = []
    seen: set[str] = set()

    # Dependency: LLM model needs the runtime.
    ids = set(selected_ids)
    if "llm-model" in ids:
        ids.add("llm-runtime")

    for comp in all_components(ctx):
        if comp.locked or comp.id in ids:
            if comp.id not in seen:
                plan.append(comp)
                seen.add(comp.id)
    total = 0.0
    for c in plan:
        if c.id == "asr-model":
            total += PROFILE_INFO.get(ctx.profile, {}).get("model_size_mb", c.size_mb)
        else:
            total += c.size_mb
    return {
        "ids": [c.id for c in plan],
        "total_mb": round(total),
        "items": [c.to_dict(ctx=ctx) for c in plan],
    }


# --------------------------------------------------------------------------
# Status checks
# --------------------------------------------------------------------------

def _glob_any(pattern: str) -> bool:
    return bool(list(config.app_data_dir().glob(pattern)))


def component_status(comp: Component, ctx: DownloadContext) -> dict:
    cid = comp.id
    try:
        if comp.spec_kind == "bundled":
            return {"installed": True, "detail": "Included in the app", "path": ""}
        if cid == "ffmpeg":
            from . import media

            exe = media.find_ffmpeg()
            if exe:
                return {"installed": True, "detail": f"Found: {exe}", "path": str(exe)}
            return {"installed": False, "detail": "Not downloaded yet", "path": ""}
        if cid == "asr-model":
            repo_dir = config.hf_cache_dir() / "hub" / ("models--" + WHISPER_MODEL_REPOS[ctx.whisper_model].replace("/", "--"))
            ok = repo_dir.exists() and any(repo_dir.rglob("*.bin"))
            return {"installed": ok, "detail": "Model cached" if ok else "Not downloaded yet", "path": str(repo_dir)}
        if cid.startswith("voice-"):
            voice_id = cid.removeprefix("voice-")
            ok = _glob_any(f"voices/{voice_id}/*.onnx")
            return {"installed": ok, "detail": "Downloaded" if ok else "Not downloaded yet", "path": ""}
        if cid == "diarization-pack":
            ok = _glob_any("components/diarization/**/*.onnx")
            return {"installed": ok, "detail": "Downloaded" if ok else "Not downloaded yet", "path": ""}
        if cid == "sensevoice-hd":
            ok = _glob_any("components/sensevoice/**/*.onnx")
            return {"installed": ok, "detail": "Downloaded" if ok else "Not downloaded yet", "path": ""}
        if cid == "kokoro-pack":
            ok = _glob_any("components/kokoro/*.onnx")
            return {"installed": ok, "detail": "Downloaded" if ok else "Not downloaded yet", "path": ""}
        if cid == "demucs-pack":
            # demucs_onnx uses huggingface_hub's cache layout, not a flat
            # components/demucs/htdemucs.onnx file.
            ok = _glob_any(
                "components/demucs/models--StemSplitio--htdemucs-onnx/snapshots/*/htdemucs.onnx"
            )
            return {"installed": ok, "detail": "Downloaded" if ok else "Not downloaded yet", "path": ""}
        if cid == "llm-runtime":
            ok = _glob_any("components/llama/**/llama-cli*")
            return {"installed": ok, "detail": "Downloaded" if ok else "Not downloaded yet", "path": ""}
        if cid == "llm-model":
            ok = _glob_any("components/llm/*.gguf")
            return {"installed": ok, "detail": "Downloaded" if ok else "Not downloaded yet", "path": ""}
        if cid == "chatterbox-pack":
            import importlib.util

            sidecar = os.environ.get("AVSYNC_CHATTERBOX_PYTHON")
            ok = bool(sidecar and Path(sidecar).exists())
            if not ok:
                try:
                    ok = importlib.util.find_spec("chatterbox") is not None
                except Exception:
                    ok = False
            if sidecar:
                detail = f"Sidecar python: {sidecar}"
            elif ok:
                detail = "Installed in app environment"
            else:
                detail = "Not installed (needs GPU + ~4.5 GB)"
            return {"installed": ok, "detail": detail, "path": ""}
        if cid.startswith("argos-"):
            return {"installed": _argos_pair_installed(comp), "detail": "", "path": ""}
    except Exception as exc:  # never let status checks crash the UI
        return {"installed": False, "detail": f"check failed: {exc}", "path": ""}
    return {"installed": False, "detail": "Not downloaded yet", "path": ""}


def _argos_pair_installed(comp: Component) -> bool:
    try:
        from .engines import ArgosTranslator  # lazy: engines imports catalog

        installed = ArgosTranslator().installed_pairs()
        # Argos codes: Portuguese is pt_BR; others plain ISO.
        def norm(code: str) -> str:
            return "pt_BR" if code == "pt" else code

        return any((norm(s), norm(d)) in installed for s, d in comp.argos_pairs)
    except Exception:
        return False


# --------------------------------------------------------------------------
# Downloader
# --------------------------------------------------------------------------

class DownloadError(RuntimeError):
    pass


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise DownloadError("Download cancelled by user.")


def download_file(url: str, dest: str | Path, progress=None, cancel: threading.Event | None = None,
                  sha256: str | None = None) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    hasher = hashlib.sha256() if sha256 else None
    done = 0
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0) or None
            while True:
                _check_cancel(cancel)
                chunk = resp.read(128 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                if hasher:
                    hasher.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
        if hasher and sha256 and hasher.hexdigest().lower() != sha256.lower():
            raise DownloadError(
                f"Checksum mismatch for {dest.name} (expected {sha256[:12]}…)."
            )
        config._durable_replace_file(tmp, dest)
    except urllib.error.URLError as exc:
        raise DownloadError(f"Download failed for {url}: {exc}") from exc
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            # Do not hide the download or replacement error with cleanup.
            pass
    return dest


def safe_extract(archive: str | Path, dest_dir: str | Path) -> Path:
    archive = Path(archive)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    base = dest_dir.resolve()

    def _safe_members(names):
        for name in names:
            target = (base / name).resolve()
            if base not in target.parents and target != base:
                raise DownloadError(f"Unsafe archive entry: {name}")

    suffixes = "".join(archive.suffixes).lower()
    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive) as zf:
            _safe_members(zf.namelist())
            zf.extractall(dest_dir)
    elif suffixes.endswith((".tar.bz2", ".tar.gz", ".tgz", ".tar.xz", ".tar")):
        with tarfile.open(archive, "r:*") as tf:
            _safe_members(tf.getnames())
            tf.extractall(dest_dir)
    else:
        raise DownloadError(f"Unsupported archive type: {archive.name}")
    return dest_dir


def _flatten_single_dir(dest_dir: Path) -> None:
    entries = list(dest_dir.iterdir())
    if len(entries) == 1 and entries[0].is_dir():
        inner = entries[0]
        for child in list(inner.iterdir()):
            shutil.move(str(child), str(dest_dir / child.name))
        inner.rmdir()


def _github_json(url: str) -> dict | list:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def github_latest_asset_url(repo: str, contains: list[str], excludes: list[str]) -> str:
    """Find the newest release asset matching all `contains` (and no
    `excludes`). Searches recent releases incl. prereleases (llama.cpp and
    BtbN publish binary builds that way)."""
    releases = _github_json(f"https://api.github.com/repos/{repo}/releases?per_page=10")
    if isinstance(releases, dict):  # single release object shape
        releases = [releases]
    for rel in releases:
        for asset in rel.get("assets") or []:
            name = asset.get("name", "")
            if not all(c in name for c in contains):
                continue
            if any(x in name for x in excludes):
                continue
            if not name.lower().endswith((".zip", ".tar.bz2", ".tar.gz", ".tgz")):
                continue
            return asset["browser_download_url"]
    raise DownloadError(
        f"No matching Windows asset found in recent {repo} releases "
        f"(wanted contains={contains}, excludes={excludes})."
    )


class DownloadManager:
    def __init__(self, progress=None, cancel: threading.Event | None = None):
        # progress(component_id, fraction_or_None, message)
        self.progress = progress or (lambda *_a: None)
        self.cancel = cancel

    # -- public ------------------------------------------------------------
    def run_plan(self, ctx: DownloadContext, component_ids: list[str]) -> dict:
        results = {}
        for cid in component_ids:
            _check_cancel(self.cancel)
            comp = component_by_id(cid, ctx)
            if comp is None:
                results[cid] = {"ok": False, "error": "Unknown component"}
                continue
            try:
                path = self.install(comp, ctx)
                config.mark_component_installed(cid, path)
                results[cid] = {"ok": True, "path": path}
            except DownloadError as exc:
                results[cid] = {"ok": False, "error": str(exc)}
                self.progress(cid, None, f"Failed: {exc}")
            except Exception as exc:  # keep wizard alive per-item
                results[cid] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                self.progress(cid, None, f"Failed: {exc}")
        return results

    def install(self, comp: Component, ctx: DownloadContext) -> str:
        kind = comp.spec_kind
        if kind == "bundled":
            self.progress(comp.id, 1.0, "Included in the app")
            return ""
        if kind == "faster_whisper":
            return self._install_whisper(comp, ctx)
        if kind == "argos":
            return self._install_argos(comp, ctx)
        if kind == "demucs":
            return self._install_demucs(comp, ctx)
        if kind == "github_latest":
            return self._install_github_latest(comp, ctx)
        if kind == "files":
            return self._install_files(comp, ctx)
        if kind == "pip_install":
            return self._install_pip(comp, ctx)
        raise DownloadError(f"Unknown component type: {kind}")

    def delete(self, comp: Component) -> None:
        base = config.app_data_dir().resolve()
        targets: list[Path] = []
        if comp.id == "ffmpeg":
            targets = [config.components_dir() / "ffmpeg"]
        elif comp.id.startswith("voice-"):
            targets = [config.voices_dir() / comp.id.removeprefix("voice-"),
                       config.voices_dir() / "_pkg" / f"{comp.id.removeprefix('voice-')}.tar.bz2"]
        elif comp.id == "diarization-pack":
            targets = [config.components_dir() / "diarization"]
        elif comp.id == "sensevoice-hd":
            targets = [config.components_dir() / "sensevoice"]
        elif comp.id == "kokoro-pack":
            targets = [config.components_dir() / "kokoro"]
        elif comp.id == "demucs-pack":
            targets = [config.components_dir() / "demucs"]
        elif comp.id == "llm-runtime":
            targets = [config.components_dir() / "llama"]
        elif comp.id == "llm-model":
            targets = [config.components_dir() / "llm"]
        elif comp.id == "asr-model":
            hub = config.hf_cache_dir() / "hub"
            targets = sorted(hub.glob("models--Systran--faster-whisper-*")) if hub.exists() else []
        for t in targets:
            resolved = t.resolve()
            if base in resolved.parents or resolved == base:
                if t.is_dir():
                    shutil.rmtree(t, ignore_errors=True)
                elif t.exists():
                    t.unlink(missing_ok=True)

    # -- implementations ---------------------------------------------------
    def _file_progress(self, comp_id: str):
        def _cb(done: int, total: int | None):
            frac = (done / total) if total else None
            self.progress(comp_id, frac, f"{done // (1024 * 1024)} MB" + (f" / {total // (1024 * 1024)} MB" if total else ""))
        return _cb

    def _install_files(self, comp: Component, ctx: DownloadContext) -> str:
        last_dest = ""
        for fspec in comp.files:
            _check_cancel(self.cancel)
            dest = config.app_data_dir() / fspec.dest_rel
            self.progress(comp.id, 0.0, f"Downloading {dest.name}…")
            download_file(fspec.url, dest, progress=self._file_progress(comp.id), cancel=self.cancel)
            last_dest = str(dest)
            if fspec.extract_to:
                out_dir = config.app_data_dir() / fspec.extract_to
                self.progress(comp.id, None, f"Extracting {dest.name}…")
                safe_extract(dest, out_dir)
                _flatten_single_dir(out_dir)
                dest.unlink(missing_ok=True)
                last_dest = str(out_dir)
            self.progress(comp.id, 1.0, "Done")
        return last_dest

    def _install_github_latest(self, comp: Component, ctx: DownloadContext) -> str:
        if comp.id == "ffmpeg" and os.name != "nt":
            self.progress(comp.id, 1.0, "Using system FFmpeg on this platform")
            return ""
        self.progress(comp.id, 0.0, "Finding latest release…")
        url = github_latest_asset_url(comp.github_repo, comp.asset_contains, comp.asset_excludes)
        dest_dir = config.app_data_dir() / comp.dest_rel
        archive_name = url.rsplit("/", 1)[-1]
        tmp_archive = dest_dir / archive_name
        download_file(url, tmp_archive, progress=self._file_progress(comp.id), cancel=self.cancel)
        self.progress(comp.id, None, "Extracting…")
        safe_extract(tmp_archive, dest_dir)
        _flatten_single_dir(dest_dir)
        tmp_archive.unlink(missing_ok=True)
        self.progress(comp.id, 1.0, "Done")
        return str(dest_dir)

    def _install_whisper(self, comp: Component, ctx: DownloadContext) -> str:
        config.apply_env_defaults()
        model = ctx.whisper_model or PROFILE_INFO[ctx.profile]["whisper_model"]
        self.progress(comp.id, 0.0, f"Downloading Whisper '{model}' model (one time)…")
        try:
            from faster_whisper.utils import download_model
        except Exception as exc:
            raise DownloadError(
                "faster-whisper is not installed in this environment. "
                "In the packaged Windows app it is bundled; in dev mode run: pip install faster-whisper"
            ) from exc
        _check_cancel(self.cancel)
        path = download_model(model)
        self.progress(comp.id, 1.0, "Model downloaded")
        return str(path)

    def _install_pip(self, comp: Component, ctx: DownloadContext) -> str:
        import sys

        if getattr(sys, "frozen", False):
            raise DownloadError(
                "The Studio pack can't pip-install into the packaged app. "
                "Create a sidecar venv (Python 3.11), run "
                "`pip install chatterbox-tts` inside it, then set the "
                "environment variable AVSYNC_CHATTERBOX_PYTHON to that "
                "venv's python.exe and restart AVSync. See docs/IMPLEMENTATION.md."
            )
        self.progress(comp.id, 0.0, f"Installing {comp.pip_package} — this downloads PyTorch too (several GB)…")
        _check_cancel(self.cancel)
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", comp.pip_package],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            tail = ((proc.stderr or "") + (proc.stdout or ""))[-1200:]
            raise DownloadError(f"pip install failed for {comp.pip_package}:\n{tail}")
        self.progress(comp.id, 1.0, "Installed")
        return ""

    def _install_argos(self, comp: Component, ctx: DownloadContext) -> str:
        from .engines import ArgosTranslator  # lazy: engines imports catalog for voices

        self.progress(comp.id, 0.0, f"Downloading translation pair {comp.argos_pairs}…")
        tr = ArgosTranslator()
        for src, dst in comp.argos_pairs:
            tr.ensure_packages(src, dst)
        self.progress(comp.id, 1.0, "Translator installed")
        return ""

    def _install_demucs(self, comp: Component, ctx: DownloadContext) -> str:
        """Download and precompile the single-file HTDemucs model.

        demucs-onnx manages its model through huggingface_hub. Passing
        our own cache directory keeps the ~320 MB model inside AVSync's
        app-data and makes delete/status use the same location.
        """
        _check_cancel(self.cancel)
        self.progress(comp.id, 0.0, "Downloading Demucs model (~320 MB)…")
        try:
            import demucs_onnx
        except Exception as exc:
            raise DownloadError(
                "The demucs-onnx runtime is not available in this build. "
                "Source installs need Python 3.11+ and: pip install demucs-onnx"
            ) from exc
        cache_dir = config.components_dir() / "demucs"
        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            demucs_onnx.prewarm(["htdemucs"], cache_dir=cache_dir, providers="cpu")
        except Exception as exc:
            raise DownloadError(f"Could not download the Demucs model: {exc}") from exc
        model_found = any(cache_dir.glob(
            "models--StemSplitio--htdemucs-onnx/snapshots/*/htdemucs.onnx"
        ))
        if not model_found:
            raise DownloadError(
                "demucs-onnx prewarm finished without caching htdemucs.onnx; "
                "the model pack is not usable yet"
            )
        _check_cancel(self.cancel)
        self.progress(comp.id, 1.0, "Demucs model installed")
        return str(cache_dir)
