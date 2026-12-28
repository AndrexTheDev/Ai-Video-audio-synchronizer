"""Engine adapters: ASR, diarization, HD emotion, translation, TTS.

Every heavy library (faster-whisper, sherpa-onnx, ctranslate2, kokoro-onnx,
demucs-onnx) is imported lazily inside the methods that need it, so:

* the core pipeline / emotion engine / tests run with only numpy installed;
* the packaged Windows app ships all runtimes, and the *models/voices* are
  downloaded by the first-run wizard (see catalog.py);
* a missing optional pack degrades gracefully (e.g. no diarization pack ->
  single speaker; no SenseVoice pack -> prosody-only emotion labels).

Fake engines provide deterministic, model-free implementations used by the
demo mode, the preview server and the end-to-end tests.
"""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import tempfile
import threading
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import acceleration as accel
from . import config
from .catalog import ALL_VOICES, voices_for_lang
from .emotion import parse_sensevoice_tags, read_wav_pcm16, to_float, write_wav_pcm16

# --------------------------------------------------------------------------
# Language helpers
# --------------------------------------------------------------------------

_NAME_TO_CODE = {
    "english": "en", "german": "de", "spanish": "es", "french": "fr", "italian": "it",
    "portuguese": "pt", "dutch": "nl", "polish": "pl", "russian": "ru", "ukrainian": "uk",
    "chinese": "zh", "mandarin": "zh", "japanese": "ja", "korean": "ko", "arabic": "ar",
    "hindi": "hi", "turkish": "tr", "swedish": "sv", "danish": "da", "finnish": "fi",
    "czech": "cs", "norwegian": "no", "hungarian": "hu", "greek": "el", "hebrew": "he",
    "indonesian": "id", "vietnamese": "vi", "thai": "th", "persian": "fa", "urdu": "ur",
}


def normalize_lang(value: str | None, fallback: str = "en") -> str:
    if not value:
        return fallback
    v = str(value).strip().lower()
    if v in _NAME_TO_CODE:
        return _NAME_TO_CODE[v]
    base = v.split("-")[0].split("_")[0]
    if base in ("zh", "cn", "chi"):
        return "zh"
    if base in _NAME_TO_CODE:
        return _NAME_TO_CODE[base]
    if len(base) == 2 and base.isalpha():
        return base
    return fallback


# Rough relative speaking-rate of written text (chars fit per second) by
# target language; used to give translators a length budget for each slot.
_LANG_CPS_FACTOR = {
    "de": 0.92, "en": 1.00, "es": 1.06, "fr": 1.02, "it": 1.06, "pt": 1.05,
    "nl": 0.95, "pl": 0.95, "ru": 1.00, "uk": 1.00, "zh": 0.55, "ja": 0.60,
    "ko": 0.70, "ar": 0.95, "hi": 0.95, "tr": 0.95, "sv": 1.00, "da": 1.00,
    "fi": 0.90, "cs": 0.95,
}
BASE_CHARS_PER_SECOND = 13.5


def chars_per_second(lang: str) -> float:
    return BASE_CHARS_PER_SECOND * _LANG_CPS_FACTOR.get(normalize_lang(lang, "en"), 1.0)


def char_budget(slot_seconds: float, target_lang: str, emotion_speed: float = 1.0,
                base_cps: float | None = None) -> int:
    """How many characters will fit into a time slot when spoken.

    `base_cps` overrides the language estimate with a rate *learned* from
    previous renders of the same voice (see pipeline calibration).
    """
    if slot_seconds <= 0:
        return 0
    cps = float(base_cps) if base_cps else chars_per_second(target_lang)
    return max(8, int(round(slot_seconds * cps * max(0.8, min(1.3, emotion_speed)))))


def length_warning(text: str, budget: int) -> str | None:
    if budget and len(text) > budget * 1.15:
        return (
            f"Translation is {len(text)} characters but only ~{budget} fit this "
            "line's time slot — shorten it or accept faster speech."
        )
    return None


def gender_from_pitch(pitch_hz: float) -> str:
    if pitch_hz >= 165:
        return "female"
    if 0 < pitch_hz <= 130:
        return "male"
    return "unknown"


def voice_installed(voice_id: str) -> bool:
    d = config.voices_dir() / voice_id
    return d.exists() and any(d.glob("*.onnx"))


def recommend_voice_for_speaker(pitch_hz: float, target_lang: str) -> str:
    """Pick a target-language voice for a speaker (pitch -> gender -> voice)."""
    gender = gender_from_pitch(pitch_hz)
    piper = [v for v in voices_for_lang(target_lang) if v.engine == "piper"]
    kokoro = [v for v in voices_for_lang(target_lang) if v.engine == "kokoro"]

    def pick(pool):
        if gender in ("female", "male"):
            same = [v for v in pool if v.gender == gender]
            installed = [v for v in same if v.engine != "piper" or voice_installed(v.id)]
            if installed:
                return installed[0].id
            if same:
                return same[0].id
        installed = [v for v in pool if v.engine != "piper" or voice_installed(v.id)]
        if installed:
            return installed[0].id
        return pool[0].id if pool else ""

    return pick(piper) or pick(kokoro)


# --------------------------------------------------------------------------
# ASR
# --------------------------------------------------------------------------

@dataclass
class AsrSegment:
    start: float
    end: float
    text: str
    words: list = field(default_factory=list)   # [{word,start,end}]
    lang: str = ""


class FasterWhisperAsr:
    """CPU int8 transcription via faster-whisper (Silero VAD built in)."""

    def __init__(self, model_size: str = "small", beam_size: int = 3, threads: int = 4,
                 log=lambda msg: None):
        self.model_size = model_size
        self.beam_size = beam_size
        self.threads = max(1, threads)
        self.log = log

    def transcribe(self, wav_path: str, language: str | None = None,
                   cancel: threading.Event | None = None) -> tuple[list[AsrSegment], str]:
        from faster_whisper import WhisperModel

        self.log(f"Loading Whisper model '{self.model_size}' (int8, CPU, {self.threads} threads)…")
        model = WhisperModel(self.model_size, device="cpu", compute_type="int8",
                             cpu_threads=self.threads)
        # Hand faster-whisper a float32 array instead of a path: with a path
        # it decodes via PyAV (av.open(..., metadata_errors="ignore")), and
        # the av wheel that resolves on Windows rejects that kwarg
        # (TypeError: open() got an unexpected keyword argument
        # 'metadata_errors'). Our pipeline already extracts 16 kHz mono WAV,
        # so decode it ourselves; fall back to the path for other rates.
        audio_input = wav_path
        try:
            samples, sr = read_wav_pcm16(wav_path)
            if sr == 16000:
                audio_input = to_float(samples)
        except Exception:
            pass  # not a PCM16 WAV -> let faster-whisper/PyAV handle it
        try:
            segments_iter, info = model.transcribe(
                audio_input,
                language=(language or None),
                beam_size=self.beam_size,
                vad_filter=True,
                word_timestamps=True,
            )
            detected = getattr(info, "language", "") or ""
            out: list[AsrSegment] = []
            for seg in segments_iter:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("cancelled")
                words = [
                    {"word": (w.word or "").strip(), "start": float(w.start), "end": float(w.end)}
                    for w in (seg.words or [])
                    if (w.word or "").strip()
                ]
                out.append(AsrSegment(
                    start=float(seg.start), end=float(seg.end),
                    text=(seg.text or "").strip(), words=words,
                    lang=detected,
                ))
            return out, detected
        finally:
            del model
            gc.collect()


DEMO_LINES_EN = [
    "Welcome back to the show, everyone!",
    "Today we are talking about something really important.",
    "I have to tell you a secret... but first, listen carefully.",
    "No way! Are you serious right now?!",
    "Hmm, let me think about this for a moment.",
    "That changes everything... absolutely everything.",
    "And that is exactly why this matters so much.",
    "Thank you so much for watching!",
]


class FakeAsr:
    """Energy-based segmentation + canned lines. Demo/tests only."""

    def transcribe(self, wav_path: str, language: str | None = None,
                   cancel: threading.Event | None = None) -> tuple[list[AsrSegment], str]:
        samples, sr = read_wav_pcm16(wav_path)
        x = to_float(samples)
        frame = max(1, int(sr * 0.05))
        n_frames = len(x) // frame
        if n_frames == 0:
            return [], "en"
        rms = np.sqrt(np.mean(x[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1) + 1e-12)
        voiced = rms > 0.02

        regions: list[tuple[int, int]] = []
        start = None
        for i, v in enumerate(voiced):
            if v and start is None:
                start = i
            elif not v and start is not None:
                regions.append((start, i))
                start = None
        if start is not None:
            regions.append((start, n_frames))

        # Merge gaps < 0.35 s, drop regions < 0.5 s.
        merged: list[tuple[float, float]] = []
        for a, b in regions:
            sa, sb = a * 0.05, b * 0.05
            if merged and sa - merged[-1][1] < 0.35:
                merged[-1] = (merged[-1][0], sb)
            else:
                merged.append((sa, sb))
        merged = [(a, b) for a, b in merged if b - a >= 0.5][:12]

        if not merged:  # fallback: thirds of the file
            total = len(x) / sr
            merged = [(total * i / 3, total * (i + 1) / 3) for i in range(3)]

        out: list[AsrSegment] = []
        for i, (a, b) in enumerate(merged):
            text = DEMO_LINES_EN[i % len(DEMO_LINES_EN)]
            words = []
            parts = text.split()
            step = (b - a) / max(1, len(parts))
            for j, w in enumerate(parts):
                words.append({"word": w, "start": a + j * step, "end": a + (j + 1) * step})
            out.append(AsrSegment(start=a, end=b, text=text, words=words, lang="en"))
        return out, "en"


# --------------------------------------------------------------------------
# Diarization (sherpa-onnx, optional pack)
# --------------------------------------------------------------------------

def _find_onnx_under(root: Path, prefer: tuple[str, ...] = ()) -> Path | None:
    if not root.exists():
        return None
    files = sorted(root.rglob("*.onnx"))
    for key in prefer:
        for f in files:
            if key.lower() in f.name.lower():
                return f
    return files[0] if files else None


class SherpaDiarizer:
    def __init__(self, threads: int = 2, num_speakers: int = 0):
        self.threads = max(1, threads)
        self.num_speakers = num_speakers

    def _paths(self) -> tuple[Path | None, Path | None]:
        base = config.components_dir() / "diarization"
        seg = _find_onnx_under(base / "segmentation")
        emb = _find_onnx_under(base / "embedding", prefer=("campplus", "eres2net", "tita"))
        return seg, emb

    def available(self) -> bool:
        try:
            import sherpa_onnx  # noqa: F401
        except Exception:
            return False
        seg, emb = self._paths()
        return seg is not None and emb is not None

    def diarize(self, samples_f32: np.ndarray, sample_rate: int) -> list[tuple[float, float, int]] | None:
        """Return [(start, end, speaker_index), ...] or None if unavailable."""
        seg_path, emb_path = self._paths()
        if seg_path is None or emb_path is None:
            return None
        import sherpa_onnx

        segmentation = sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_path))
        )
        embedding = None
        emb_errors: list[str] = []
        for builder in (
            lambda: sherpa_onnx.OfflineSpeakerEmbeddingModelConfig(
                tita=sherpa_onnx.OfflineSpeakerEmbeddingTitaModelConfig(model=str(emb_path))),
            lambda: sherpa_onnx.OfflineSpeakerEmbeddingModelConfig(model=str(emb_path)),
            lambda: sherpa_onnx.OfflineSpeakerEmbeddingModelConfig(
                nemo=sherpa_onnx.OfflineSpeakerEmbeddingNemoModelConfig(model=str(emb_path))),
        ):
            try:
                embedding = builder()
                break
            except Exception as exc:
                emb_errors.append(str(exc))
        if embedding is None:
            raise RuntimeError(
                "Speaker embedding model config not recognised by this sherpa-onnx "
                f"version ({emb_errors}). Please update sherpa-onnx."
            )

        if self.num_speakers and self.num_speakers > 0:
            clustering = sherpa_onnx.FastClusteringConfig(num_clusters=int(self.num_speakers))
        else:
            clustering = sherpa_onnx.FastClusteringConfig()
        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=segmentation,
            embedding=embedding,
            clustering=clustering,
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
        result = sd.process(samples_f32, sample_rate=sample_rate)
        try:
            segs = result.sort_by_start_time()
        except Exception:
            segs = list(result)
        return [(float(s.start), float(s.end), int(s.speaker)) for s in segs]


def _accumulate_speaker_votes(
    votes: dict[int, float],
    diar: list[tuple[float, float, int]],
    start: float,
    end: float,
) -> None:
    for ds, de, spk in diar:
        overlap = min(end, de) - max(start, ds)
        if overlap > 0:
            votes[spk] = votes.get(spk, 0.0) + overlap


def assign_speakers_to_segments(
    diar: list[tuple[float, float, int]],
    segments: list[AsrSegment],
) -> list[str]:
    """Majority speaker per ASR segment (word-level when words exist)."""
    labels: list[str] = []
    for seg in segments:
        votes: dict[int, float] = {}
        if seg.words:
            for word in seg.words:
                _accumulate_speaker_votes(
                    votes, diar, float(word["start"]), float(word["end"])
                )
        else:
            _accumulate_speaker_votes(votes, diar, seg.start, seg.end)
        best = max(votes.items(), key=lambda kv: kv[1])[0] if votes else 0
        labels.append(f"SPEAKER_{best:02d}")
    return labels


# --------------------------------------------------------------------------
# SenseVoice HD emotion (optional pack)
# --------------------------------------------------------------------------

class SenseVoiceEmotion:
    def __init__(self, threads: int = 2):
        self.threads = max(1, threads)
        self._factory = None

    def _model_path(self) -> Path | None:
        base = config.components_dir() / "sensevoice"
        for pat in ("model.int8.onnx", "*sense*.onnx", "*.onnx"):
            for f in sorted(base.rglob(pat)):
                return f
        return None

    def available(self) -> bool:
        if self._model_path() is None:
            return False
        try:
            import sherpa_onnx  # noqa: F401

            return True
        except Exception:
            return False

    def _recognizer(self):
        import sherpa_onnx

        model = self._model_path()
        if model is None:
            raise RuntimeError("SenseVoice model not downloaded (Emotion HD pack).")
        cfg = sherpa_onnx.OfflineRecognizerConfig(
            feat_config=sherpa_onnx.FeatureConfig(sample_rate=16000, dither=0.0),
            model_config=sherpa_onnx.OfflineModelConfig(
                sense_voice=sherpa_onnx.OfflineSenseVoiceModelConfig(
                    model=str(model), language="auto", use_itn=True)
            ),
            decoding_method="greedy_search",
            num_threads=self.threads,
        )
        return sherpa_onnx.OfflineRecognizer(cfg)

    @staticmethod
    def _resample_16k(samples: np.ndarray, sr: int) -> np.ndarray:
        if sr == 16000:
            return samples
        n_out = int(round(len(samples) * 16000 / sr))
        idx = np.linspace(0, len(samples) - 1, n_out)
        return np.interp(idx, np.arange(len(samples)), samples).astype(np.float32)

    def analyze_all(self, slices: list[tuple[np.ndarray, int]]) -> list[str | None]:
        """Neural emotion label per slice (None where unavailable)."""
        rec = self._recognizer()
        try:
            out: list[str | None] = []
            for samples, sr in slices:
                stream = rec.create_stream()
                stream.accept_waveform(16000, self._resample_16k(to_float(samples), sr))
                rec.decode_stream(stream)
                result = stream.result
                emo = getattr(result, "emotion", "") or ""
                label = None
                if isinstance(emo, str) and emo.strip():
                    label = emo.strip().lower()
                if not label:
                    label = parse_sensevoice_tags(getattr(result, "text", "") or "")
                out.append(label)
            return out
        finally:
            del rec
            gc.collect()


# --------------------------------------------------------------------------
# Translation
# --------------------------------------------------------------------------

def _argos_code(code: str) -> str:
    code = normalize_lang(code)
    return "pt_BR" if code == "pt" else code


# ---------------------------------------------------------------------------
# Legacy BPE tokenizer for Argos packages without SentencePiece.
# Mirrors upstream argostranslate's BPETokenizer: sacremoses Moses
# tokenize/normalize + subword-nmt style BPE segmentation (@@ continuation),
# verified byte-identical against upstream on synthetic codes (v0.1 + v0.2).
# ---------------------------------------------------------------------------

def _bpe_parse_codes(text: str) -> tuple[dict, tuple]:
    lines = text.splitlines()
    version = (0, 1)
    start = 0
    if lines and lines[0].startswith("#version:"):
        try:
            version = tuple(int(x) for x in lines[0].split()[-1].split("."))
        except ValueError:
            version = (0, 1)
        start = 1
    rank: dict[tuple[str, str], int] = {}
    for line in lines[start:]:
        parts = line.strip().split(" ")
        if len(parts) == 2 and parts[0] and parts[1]:
            rank.setdefault((parts[0], parts[1]), len(rank))  # first wins
    return rank, version


def _bpe_segment_word(word: str, rank: dict, version: tuple) -> list[str]:
    if not word:
        return []
    if version == (0, 2):
        symbols = tuple(word[:-1]) + (word[-1] + "</w>",)
    else:  # (0, 1)
        symbols = tuple(word) + ("</w>",)
    while len(symbols) > 1:
        pairs = {(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)}
        bigram = min(pairs, key=lambda p: rank.get(p, float("inf")))
        if bigram not in rank:
            break
        new: list[str] = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == bigram[0] and symbols[i + 1] == bigram[1]:
                new.append(bigram[0] + bigram[1])
                i += 2
            else:
                new.append(symbols[i])
                i += 1
        symbols = tuple(new)
    if symbols and symbols[-1] == "</w>":
        symbols = symbols[:-1]
    elif symbols and symbols[-1].endswith("</w>"):
        symbols = symbols[:-1] + (symbols[-1][:-4],)
    return list(symbols) if symbols else [word]


def _moses_lang(code: str) -> str:
    """sacremoses wants plain ISO codes; Argos uses e.g. pt_BR."""
    return code.replace("_", "-") if code else "en"


class _BpeTokenizer:
    """Moses + BPE encode/decode for one Argos BPE package (lazy sacremoses)."""

    def __init__(self, bpe_path: Path, from_code: str, to_code: str):
        self.bpe_path = Path(bpe_path)
        self.from_code = from_code
        self.to_code = to_code
        self._load = None  # (tokenizer, normalizer, detokenizer, rank, version)

    def _lazy(self):
        if self._load is None:
            from sacremoses.normalize import MosesPunctNormalizer
            from sacremoses.tokenize import MosesDetokenizer, MosesTokenizer

            def _safe(cls, code):
                for cand in (_moses_lang(code), code.split("_")[0].split("-")[0]):
                    try:
                        return cls(cand)
                    except Exception:
                        continue
                return cls("en")

            rank, version = _bpe_parse_codes(
                self.bpe_path.read_text(encoding="utf-8", errors="replace")
            )
            self._load = (
                _safe(MosesTokenizer, self.from_code),
                _safe(MosesPunctNormalizer, self.from_code),
                _safe(MosesDetokenizer, self.to_code),
                rank,
                version,
            )
        return self._load

    def encode(self, sentence: str) -> list[str]:
        tokenizer, normalizer, _, rank, version = self._lazy()
        tokenized = " ".join(tokenizer.tokenize(normalizer.normalize(sentence)))
        out: list[str] = []
        for word in tokenized.strip("\r\n ").split(" "):
            if not word:
                continue
            pieces = _bpe_segment_word(word, rank, version)
            for piece in pieces[:-1]:
                out.append(piece + "@@")
            if pieces:
                out.append(pieces[-1])
        return out

    def decode(self, tokens: list[str]) -> str:
        _, _, detokenizer, _, _ = self._lazy()
        return detokenizer.detokenize(" ".join(tokens).replace("@@ ", "").split(" "))


class ArgosTranslator:
    """Offline Argos Translate (OPUS-MT int8 models, English pivoting).

    Runs Argos .argosmodel packages directly on CTranslate2 instead of the
    argostranslate library: recent argostranslate releases drag in torch
    (via stanza/spacy), which we deliberately keep out of the bundle.
    The package format is a zip holding metadata.json, a tokenizer model
    (sentencepiece.model, or legacy bpe.model handled by _BpeTokenizer) and
    a CTranslate2 model directory; sentence splitting uses a light regex
    instead of stanza SBD. Models live under app-data/argos/<src>__<dst>.
    """

    _INDEX_URL = (
        "https://raw.githubusercontent.com/argosopentech/argospm-index/main/index.json"
    )

    def __init__(self) -> None:
        self._cache: dict = {}
        self._index_cache: list[dict] | None = None

    # -- paths -------------------------------------------------------------
    def _argos_dir(self) -> Path:
        return config.app_data_dir() / "argos"

    def _pair_dir(self, src: str, dst: str) -> Path:
        return self._argos_dir() / f"{src}__{dst}"

    @staticmethod
    def _has_tokenizer(d: Path) -> bool:
        return (d / "sentencepiece.model").exists() or (d / "bpe.model").exists()

    def _pair_installed(self, src: str, dst: str) -> bool:
        d = self._pair_dir(src, dst)
        return self._has_tokenizer(d) and (
            (d / "model").is_dir() or (d / "model.bin").exists()
        )

    def installed_pairs(self) -> set[tuple[str, str]]:
        """All locally installed (src, dst) Argos pairs (Argos codes)."""
        base = self._argos_dir()
        pairs: set[tuple[str, str]] = set()
        if not base.is_dir():
            return pairs
        for child in base.iterdir():
            if child.is_dir() and "__" in child.name and self._has_tokenizer(child):
                a, b = child.name.split("__", 1)
                pairs.add((a, b))
        return pairs

    # -- index / install ---------------------------------------------------
    # argos-net.com (the model CDN) rejects the default Python-urllib
    # User-Agent with HTTP 403; upstream argostranslate sends a fixed
    # "ArgosTranslate" UA. Mirror that for every request we make.
    _UA = "ArgosTranslate"

    def _index(self) -> list[dict]:
        if self._index_cache is not None:
            return self._index_cache
        import urllib.request

        req = urllib.request.Request(self._INDEX_URL, headers={"User-Agent": self._UA})
        try:
            with urllib.request.urlopen(req, timeout=120) as fh:
                data = json.loads(fh.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Could not fetch Argos package index ({self._INDEX_URL}): {exc}"
            ) from exc
        entries = data if isinstance(data, list) else data.get("packages", [])
        self._index_cache = entries
        return entries

    def _download_to(self, url: str, dest: Path) -> None:
        import shutil
        import urllib.request

        last: Exception | None = None
        for _attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": self._UA})
                with urllib.request.urlopen(req, timeout=600) as fh, open(dest, "wb") as out:
                    shutil.copyfileobj(fh, out, length=1024 * 256)
                return
            except Exception as exc:  # retry transient network/CDN errors
                last = exc
        raise RuntimeError(f"Download failed for {url}: {last}") from last

    def _install_pair(self, src: str, dst: str) -> bool:
        if self._pair_installed(src, dst):
            return True
        entry = None
        for e in self._index():
            if e.get("type") not in (None, "translate"):
                continue
            froms = {e.get("from_code")} | set(e.get("from_codes") or [])
            tos = {e.get("to_code")} | set(e.get("to_codes") or [])
            if src in froms and dst in tos and (e.get("links") or e.get("link")):
                entry = e
                break
        if entry is None:
            return False
        from .catalog import _flatten_single_dir, safe_extract

        urls = entry.get("links") or [entry.get("link")]
        dest = self._pair_dir(src, dst)
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            arc = Path(td) / "pkg.zip"  # .argosmodel is a zip; name drives safe_extract
            last: Exception | None = None
            for url in urls:  # try mirror/alternate links in turn
                try:
                    self._download_to(url, arc)
                    last = None
                    break
                except Exception as exc:
                    last = exc
            if last is not None:
                raise last
            safe_extract(arc, dest)
        _flatten_single_dir(dest)
        return self._pair_installed(src, dst)

    def ensure_packages(self, src: str, dst: str) -> None:
        """Install the language pair (pivoting through English if needed)."""
        s, d = _argos_code(src), _argos_code(dst)
        if s == d:
            return
        self._argos_dir().mkdir(parents=True, exist_ok=True)
        # Fully installed already? Stay offline-friendly.
        if self._pair_installed(s, d):
            return
        if s != "en" and self._pair_installed(s, "en") and self._pair_installed("en", d):
            return
        if self._install_pair(s, d):
            return
        ok_in = self._install_pair(s, "en") if s != "en" else True
        ok_out = self._install_pair("en", d) if d != "en" else True
        if not (ok_in and ok_out):
            raise RuntimeError(
                f"No offline translation route for {src} → {dst} (tried direct "
                f"and via English). Check your internet connection and retry, "
                "or install the language pair in the Models tab."
            )

    # -- translation -------------------------------------------------------
    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        # Lightweight sentence splitter replacing stanza SBD. Subtitles are
        # short; splitting on sentence-final punctuation is plenty.
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [p for p in parts if p.strip()]

    def _load_pair(self, src: str, dst: str):
        """Return (encode, decode, ct2) for an installed pair.

        encode(str) -> token pieces; decode(pieces) -> str. SentencePiece
        packages are preferred; legacy BPE packages (bpe.model) use the
        Moses+BPE tokenizer above, mirroring upstream argostranslate.
        """
        key = (src, dst)
        if key not in self._cache:
            import ctranslate2

            pair_dir = self._pair_dir(src, dst)
            model_dir = pair_dir / "model"
            if not model_dir.is_dir():
                model_dir = pair_dir
            if (pair_dir / "sentencepiece.model").exists():
                import sentencepiece as spm

                sp = spm.SentencePieceProcessor()
                sp.load(str(pair_dir / "sentencepiece.model"))
                # CTranslate2 wants token *pieces* (strings), not ids:
                # sp.encode() returns ints and pybind rejects them.
                encode = sp.encode_as_pieces
                decode = lambda toks: "".join(toks).replace("▁", " ")  # noqa: E731
            elif (pair_dir / "bpe.model").exists():
                from_code, to_code = src, dst
                meta_path = pair_dir / "metadata.json"
                if meta_path.exists():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        from_code = meta.get("from_code") or from_code
                        to_code = meta.get("to_code") or to_code
                    except Exception:
                        pass
                tok = _BpeTokenizer(pair_dir / "bpe.model", from_code, to_code)
                encode, decode = tok.encode, tok.decode
            else:
                raise RuntimeError(f"Argos package {src}__{dst} has no tokenizer "
                                   "(expected sentencepiece.model or bpe.model)")
            ct2 = ctranslate2.Translator(str(model_dir), device="cpu")
            self._cache[key] = (encode, decode, ct2)
        return self._cache[key]

    def _translate_pair(self, src: str, dst: str, texts: list[str]) -> list[str]:
        encode, decode, ct2 = self._load_pair(src, dst)
        flat: list[tuple[int, str]] = []
        for i, text in enumerate(texts):
            for sent in self._split_sentences(text):
                flat.append((i, sent))
        if not flat:
            return list(texts)
        tokenized = [encode(s) for _, s in flat]
        results = ct2.translate_batch(
            tokenized,
            beam_size=4,
            replace_unknowns=True,
            max_batch_size=32,
            length_penalty=0.2,
        )
        out_map: dict[int, list[str]] = {}
        # Keep the existing fallback for missing results below; this zip is
        # intentionally non-strict so a partial batch cannot discard the
        # original text for the affected segment.
        for (idx, _), res in zip(flat, results, strict=False):
            toks = res.hypotheses[0] if getattr(res, "hypotheses", None) else []
            out_map.setdefault(idx, []).append(decode(toks))
        out: list[str] = []
        for i, text in enumerate(texts):
            joined = " ".join(out_map.get(i, [])).strip()
            out.append(joined if joined else text)
        return out

    def translate(self, text: str, src: str, dst: str) -> str:
        if not text.strip():
            return text
        s, d = _argos_code(src), _argos_code(dst)
        if s == d:
            return text
        self.ensure_packages(s, d)
        if self._pair_installed(s, d):
            return self._translate_pair(s, d, [text])[0]
        mid = self._translate_pair(s, "en", [text])[0]
        return self._translate_pair("en", d, [mid])[0]


DEMO_TRANSLATIONS = {
    "Welcome back to the show, everyone!": {
        "de": "Willkommen zurück in der Show, Leute!",
        "es": "¡Bienvenidos de nuevo al programa, everyone!",
        "fr": "Bon retour dans l'émission,tout le monde !",
    },
    "Today we are talking about something really important.": {
        "de": "Heute sprechen wir über etwas wirklich Wichtiges.",
        "es": "Hoy hablaremos de algo realmente importante.",
        "fr": "Aujourd'hui, nous parlons d'un sujet très important.",
    },
    "I have to tell you a secret... but first, listen carefully.": {
        "de": "Ich muss dir ein Geheimnis verraten... aber hör erst gut zu.",
        "es": "Tengo que contarte un secreto... pero primero, escucha bien.",
        "fr": "Je dois te révéler un secret... mais d'abord, écoute bien.",
    },
    "No way! Are you serious right now?!": {
        "de": "Echt jetzt?! Ist das dein Ernst?!",
        "es": "¡No puede ser! ¿Hablas enserio ahora mismo?",
        "fr": "Pas possible ! Tu es sérieux là ?!",
    },
    "Hmm, let me think about this for a moment.": {
        "de": "Hmm, lass mich kurz darüber nachdenken.",
        "es": "Hmm, déjame pensar en esto un momento.",
        "fr": "Hmm, laisse-moi réfléchir un instant.",
    },
    "That changes everything... absolutely everything.": {
        "de": "Das ändert alles... einfach alles.",
        "es": "Eso lo cambia todo... absolutamente todo.",
        "fr": "Ça change tout... absolument tout.",
    },
    "And that is exactly why this matters so much.": {
        "de": "Und genau deshalb ist das so wichtig.",
        "es": "Y por eso importa tanto.",
        "fr": "Et c'est exactement pour ça que c'est si important.",
    },
    "Thank you so much for watching!": {
        "de": "Vielen Dank fürs Zuschauen!",
        "es": "¡Muchas gracias por mirar!",
        "fr": "Merci beaucoup d'avoir regardé !",
    },
}


class FakeTranslator:
    def translate(self, text: str, src: str, dst: str) -> str:
        if src == dst:
            return text
        mapping = DEMO_TRANSLATIONS.get(text.strip(), {})
        if dst in mapping:
            return mapping[dst]
        return f"[{dst}] {text}"


def build_llm_prompt(
    text: str,
    target_name: str,
    budget_chars: int,
    emotion_label: str,
    speaker: str,
    before: list[str],
    after: list[str],
) -> str:
    ctx_before = "\n".join(before[-2:]) if before else "(start of video)"
    ctx_after = "\n".join(after[:2]) if after else "(end of video)"
    return (
        "You are an expert dubbing translator. Translate the marked line into "
        f"{target_name} for a video dub.\n"
        "Rules:\n"
        "- Sound natural and emotional, like a human actor would say it — keep jokes, slang and swear words natural, don't translate word-for-word.\n"
        "- Match the speaker's tone and emotion.\n"
        "- "
        + (f"Stay at or under {budget_chars} characters if possible" if budget_chars else "Keep it concise")
        + " so it fits the time slot.\n"
        "- Keep names as-is. Output ONLY the translated line, no quotes, no explanations.\n\n"
        f"Context before:\n{ctx_before}\n\n"
        f"[SPEAKER {speaker} | emotion: {emotion_label}] LINE TO TRANSLATE:\n{text}\n\n"
        f"Context after:\n{ctx_after}\n\nTranslation:"
    )


class LlmTranslator:
    """Optional context-aware translator via a local llama.cpp binary."""

    def __init__(self, cli_path: str, model_path: str, threads: int = 4):
        self.cli_path = cli_path
        self.model_path = model_path
        self.threads = max(1, threads)

    def available(self) -> bool:
        return bool(self.cli_path and Path(self.cli_path).exists()
                    and self.model_path and Path(self.model_path).exists())

    def translate_segment(self, text: str, src: str, dst: str, *, budget_chars: int = 0,
                          emotion_label: str = "neutral", speaker: str = "SPEAKER_00",
                          before: list[str] | None = None, after: list[str] | None = None,
                          target_name: str = "") -> str:
        if not self.available():
            raise RuntimeError("LLM translator pack is not installed (Models tab → Context translation).")
        prompt = build_llm_prompt(
            text, target_name or dst, budget_chars, emotion_label, speaker,
            before or [], after or [],
        )
        argv = [
            self.cli_path, "-m", self.model_path,
            "-p", prompt, "-n", "512",
            "--temp", "0.3", "--top-p", "0.9", "-t", str(self.threads),
            "--seed", "42", "--no-display-prompt",
        ]
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=600)
        out = (proc.stdout or "").strip()
        if not out:
            raise RuntimeError(f"llama.cpp produced no output: {(proc.stderr or '')[-500:]}")
        # Defensive: strip any echoed prompt remainder.
        if "Translation:" in out:
            out = out.rsplit("Translation:", 1)[-1].strip()
        return out.strip().strip('"').strip()


# --------------------------------------------------------------------------
# Text-to-speech
# --------------------------------------------------------------------------

_VOICE_BY_ID = {v.id: v for v in ALL_VOICES}


class SherpaPiperTts:
    """Piper voices through sherpa-onnx (Apache-2.0 runtime, CPU ONNX)."""

    def __init__(self, threads: int = 2):
        self.threads = max(1, threads)
        self._cache: dict[str, object] = {}

    def _voice_files(self, voice_id: str) -> tuple[Path, Path, Path, Path] | None:
        d = config.voices_dir() / voice_id
        if not d.exists():
            return None
        onnx_files = sorted(d.glob("*.onnx"))
        tokens = d / "tokens.txt"
        if not onnx_files or not tokens.exists():
            return None
        lexicon = d / "lexicon.txt"
        data_dir = d / "espeak-ng-data"
        # The voice model is by far the largest .onnx in the pack; picking
        # alphabetically-first can grab a small auxiliary model in packs
        # that ship more than one (native error: "sampling rate not
        # specified" and similar).
        model = max(onnx_files, key=lambda p: p.stat().st_size)
        return model, tokens, lexicon, data_dir

    def available(self, voice_id: str) -> bool:
        if self._voice_files(voice_id) is None:
            return False
        try:
            import sherpa_onnx  # noqa: F401

            return True
        except Exception:
            return False

    def _tts(self, voice_id: str):
        if voice_id in self._cache:
            return self._cache[voice_id]
        files = self._voice_files(voice_id)
        if files is None:
            raise RuntimeError(f"Voice '{voice_id}' is not downloaded (Models tab → Voices).")
        onnx, tokens, lexicon, data_dir = files
        import sherpa_onnx

        kwargs = {
            "model": str(onnx),
            "lexicon": str(lexicon) if lexicon.exists() else "",
            "data_dir": str(data_dir) if data_dir.exists() else "",
            "tokens": str(tokens),
        }
        try:
            vits = sherpa_onnx.OfflineTtsVitsModelConfig(**kwargs)
        except TypeError:
            vits = sherpa_onnx.OfflineTtsVitsModelConfig(model=str(onnx), tokens=str(tokens))
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(
            vits=vits, provider="cpu", num_threads=self.threads,
        )
        cfg = sherpa_onnx.OfflineTtsConfig(model=model_cfg, rule_fsts="", max_num_sentences=1)
        tts = sherpa_onnx.OfflineTts(cfg)
        self._cache[voice_id] = tts
        return tts

    def synth(self, text: str, voice_id: str, speed: float, out_path: str) -> float:
        tts = self._tts(voice_id)
        try:
            audio = tts.generate(text, sid=0, rate=float(speed))
        except TypeError:
            # sherpa-onnx >= 2.0 renamed rate -> speed (requirements pin
            # <2.0 because 2.x native Piper handling changed incompatibly;
            # this fallback only matters for manual 2.x installs).
            audio = tts.generate(text, sid=0, speed=float(speed))
        samples = np.asarray(audio.samples, dtype=np.float32)
        sr = int(audio.sample_rate)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        write_wav_pcm16(out_path, samples, sr)
        return len(samples) / sr if sr else 0.0

    def clear_cache(self) -> None:
        self._cache.clear()
        gc.collect()


class PiperCliTts:
    """Fallback: the standalone `piper` binary, if the user has it installed."""

    def __init__(self, binary: str = "piper"):
        self.binary = binary

    def _files(self, voice_id: str):
        d = config.voices_dir() / voice_id
        onnx_files = sorted(d.glob("*.onnx")) if d.exists() else []
        if not onnx_files:
            return None
        onnx = onnx_files[0]
        cfg = Path(str(onnx) + ".json")
        return onnx, cfg

    def available(self, voice_id: str) -> bool:
        import shutil

        return self._files(voice_id) is not None and shutil.which(self.binary) is not None

    def synth(self, text: str, voice_id: str, speed: float, out_path: str) -> float:
        from . import media

        files = self._files(voice_id)
        if files is None:
            raise RuntimeError(f"Voice '{voice_id}' is not downloaded (Models tab → Voices).")
        onnx, cfg = files
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        length_scale = 1.0 / max(0.3, float(speed))
        subprocess.run(
            [self.binary, "--model", str(onnx), "--config", str(cfg),
             "--length-scale", f"{length_scale:.3f}", "--output-file", str(out_path)],
            input=text.encode("utf-8"), check=True, capture_output=True,
        )
        return media.wav_duration(str(out_path))


def _kokoro_lang(voice_id: str) -> str:
    """espeak-ng language code for a Kokoro voice id.

    kokoro-onnx phonemizes with espeak-ng, which needs codes like
    'en-us' / 'en-gb' / 'fr-fr'; the catalog voices carry plain ISO
    langs, so map the well-known voice-id prefixes explicitly.
    """
    if voice_id.startswith(("af_", "am_")):
        return "en-us"
    if voice_id.startswith(("bf_", "bm_")):
        return "en-gb"
    if voice_id.startswith(("ef_", "em_")):
        return "es-es"
    if voice_id.startswith("ff_"):
        return "fr-fr"
    if voice_id.startswith(("if_", "im_")):
        return "it-it"
    if voice_id.startswith(("pf_", "pm_")):
        return "pt-br"
    voice = _VOICE_BY_ID.get(voice_id)
    return (voice.lang if voice else "") or "en"


class KokoroTts:
    """Optional Kokoro pack with opt-in DirectML/Vulkan and CPU fallback.

    kokoro-onnx 0.7 can be constructed from an explicit ONNX Runtime session.
    That lets us force CPU by default even when an accelerator distribution is
    installed.  The Vulkan path is an experimental, Windows-only source
    prototype; older installations use ``ONNX_PROVIDER`` only for DirectML or
    CPU, never for the plugin-based Vulkan route.
    """

    _legacy_init_lock = threading.Lock()

    def __init__(self, acceleration: str = "cpu", hardware=None, log=None,
                 vulkan_adapter: int = 0):
        self._kokoro = None
        self.acceleration = accel.normalize_acceleration(acceleration)
        self.vulkan_adapter = accel.normalize_vulkan_adapter(vulkan_adapter)
        self.hardware = hardware
        self.log = log or (lambda _message: None)
        self.last_decision: dict | None = None
        self._using_directml = False
        self._using_vulkan = False

    def _files(self):
        base = config.components_dir() / "kokoro"
        onnx_files = sorted(base.glob("*.onnx")) if base.exists() else []
        bins = sorted(base.glob("*.bin")) if base.exists() else []
        if not onnx_files or not bins:
            return None
        return onnx_files[0], bins[0]

    def available(self, voice_id: str | None = None) -> bool:
        return self._files() is not None

    def _decision(self, requested: str | None = None) -> dict:
        requested = self.acceleration if requested is None else requested
        decision = accel.provider_decision(requested, self.hardware)
        self.last_decision = decision
        return decision

    @staticmethod
    def _legacy_kokoro(Kokoro, model_path: str, voices_path: str, provider: str):
        # kokoro-onnx < 0.7 has no from_session().  Its public provider
        # override is scoped to construction so it cannot leak into another
        # engine or a subsequent CPU fallback.
        with KokoroTts._legacy_init_lock:
            old = os.environ.get("ONNX_PROVIDER")
            os.environ["ONNX_PROVIDER"] = provider
            try:
                return Kokoro(model_path, voices_path)
            finally:
                if old is None:
                    os.environ.pop("ONNX_PROVIDER", None)
                else:
                    os.environ["ONNX_PROVIDER"] = old

    def _create_model(self, files, decision: dict):
        try:
            from kokoro_onnx import Kokoro
        except Exception as exc:
            raise RuntimeError(
                "The kokoro-onnx Python package is not installed in this "
                "environment (pip install kokoro-onnx). The emotion/core "
                "pipeline does not need it — Piper voices are the default."
            ) from exc

        model_path, voices_path = str(files[0]), str(files[1])
        providers = list(decision["providers"])
        requested = decision.get("requested", self.acceleration)
        if requested == "vulkan" and not decision.get("active"):
            reason = decision.get("message", "no Vulkan session can be attempted")
            self.log(f"Vulkan/WebGPU unavailable ({reason}); explicit CPU fallback.")
            cpu_decision = {
                **decision, "requested": "cpu", "active": False,
                "providers": [accel.CPU_PROVIDER],
            }
            model = self._create_model(files, cpu_decision)
            self.last_decision = {
                **self.last_decision,
                "requested": "vulkan",
                "fallback_from": "vulkan",
                "unavailable_reason": reason,
                "vulkan_adapter": self.vulkan_adapter,
            }
            return model
        use_vulkan = requested == "vulkan" and bool(decision.get("active"))
        using_dml = False
        using_vulkan = False

        if hasattr(Kokoro, "from_session"):
            import onnxruntime as ort

            if use_vulkan:
                session = accel.create_vulkan_session(
                    model_path, adapter_index=self.vulkan_adapter
                )
            else:
                session = ort.InferenceSession(model_path, providers=providers)
            try:
                actual = list(session.get_providers())
            except Exception as exc:
                if use_vulkan:
                    raise RuntimeError(
                        "Could not verify the Vulkan/WebGPU session provider."
                    ) from exc
                if requested == "directml" and decision.get("active"):
                    # Do not turn an unverifiable DirectML session into a
                    # claimed DirectML success.  The existing loader will
                    # explicitly retry with a CPU-only session instead.
                    raise RuntimeError(
                        "Could not verify the DirectML session provider."
                    ) from exc
                # For CPU, session creation may still be useful, but an empty
                # actual list is honest when the runtime cannot report it.
                actual = []
            if use_vulkan and accel.VULKAN_PROVIDER not in actual:
                raise RuntimeError(
                    "The WebGPU provider was not registered; refusing a non-WebGPU session."
                )
            model = Kokoro.from_session(session, voices_path)
            if use_vulkan:
                using_vulkan = True
            else:
                using_dml = bool(decision["active"]) and accel.DIRECTML_PROVIDER in actual
        else:
            if use_vulkan:
                raise RuntimeError(
                    "The Vulkan/WebGPU prototype requires kokoro-onnx with "
                    "Kokoro.from_session; retrying on CPU."
                )
            provider = accel.DIRECTML_PROVIDER if decision["active"] else accel.CPU_PROVIDER
            model = self._legacy_kokoro(Kokoro, model_path, voices_path, provider)
            actual = [provider]
            using_dml = bool(decision["active"])

        self._using_directml = using_dml
        self._using_vulkan = using_vulkan
        self.last_decision = {
            **decision, "actual_providers": actual,
            "vulkan_adapter": self.vulkan_adapter,
        }
        if requested == "directml" and decision["active"] and not using_dml:
            self.last_decision.update({
                "active": False,
                "providers": [accel.CPU_PROVIDER],
                "fallback_from": "directml",
            })
            self.log("DirectML session creation fell back to CPU; continuing on CPU.")
        return model

    def _load_model(self, files, requested: str | None = None):
        decision = self._decision(requested)
        try:
            self._kokoro = self._create_model(files, decision)
        except Exception as exc:
            self._kokoro = None
            self._using_directml = False
            self._using_vulkan = False
            if not decision["active"]:
                raise
            accelerator = "Vulkan/WebGPU" if decision.get("requested") == "vulkan" else "DirectML"
            self.log(f"{accelerator} could not load Kokoro ({exc}); retrying once on CPU.")
            self._load_cpu_fallback(files, decision)
        return self._kokoro

    def _load_cpu_fallback(self, files, requested_decision: dict):
        """Load CPU explicitly while retaining the original request in reports."""
        requested = requested_decision.get("requested", self.acceleration)
        cpu_decision = {
            **requested_decision, "requested": "cpu", "active": False,
            "providers": [accel.CPU_PROVIDER],
        }
        self._kokoro = self._create_model(files, cpu_decision)
        self.last_decision = {
            **self.last_decision,
            "requested": requested,
            "fallback_from": requested,
        }
        return self._kokoro

    def _synth_once(self, text: str, voice_id: str, speed: float):
        lang = _kokoro_lang(voice_id)
        try:
            result = self._kokoro.create(
                text, voice=voice_id, speed=float(speed), lang=lang
            )
        except TypeError:
            result = self._kokoro.create(text, voice_id, float(speed))
        if isinstance(result, tuple) and len(result) == 2:
            samples, sr = result
        else:
            samples, sr = result, 24000
        return np.asarray(samples, dtype=np.float32).reshape(-1), int(sr)

    def synth(self, text: str, voice_id: str, speed: float, out_path: str) -> float:
        files = self._files()
        if files is None:
            raise RuntimeError("Kokoro pack is not downloaded (Models tab → Kokoro voices pack).")
        try:
            if self._kokoro is None:
                self._load_model(files)
            samples, sr = self._synth_once(text, voice_id, speed)
        except Exception as exc:
            if not (self._using_directml or self._using_vulkan):
                raise
            accelerator = "Vulkan/WebGPU" if self._using_vulkan else "DirectML"
            requested = (self.last_decision or {}).get("requested", self.acceleration)
            self.log(f"{accelerator} inference failed ({exc}); retrying once on CPU.")
            self._kokoro = None
            self._using_directml = False
            self._using_vulkan = False
            self._load_cpu_fallback(files, {
                "requested": requested,
                "active": True,
            })
            samples, sr = self._synth_once(text, voice_id, speed)

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        write_wav_pcm16(out_path, samples, sr)
        return len(samples) / sr if sr else 0.0

    def clear_cache(self) -> None:
        self._kokoro = None
        self._using_directml = False
        self._using_vulkan = False
        gc.collect()


class FakeTts:
    """Deterministic speech-like blips. Demo/tests only (no models)."""

    _EMOTION_PITCH = {
        "happy": 1.12, "angry": 1.05, "surprised": 1.18, "fearful": 1.10,
        "sad": 0.90, "calm": 0.97, "neutral": 1.0,
    }

    def synth(self, text: str, voice_id: str, speed: float, out_path: str,
              pitch_hz: float = 0.0, emotion_label: str = "neutral") -> float:
        voice = _VOICE_BY_ID.get(voice_id)
        if pitch_hz and pitch_hz > 0:
            f0 = pitch_hz
        elif voice_id == "demo-female" or (voice and voice.gender == "female"):
            f0 = 205.0
        elif voice_id == "demo-male" or (voice and voice.gender == "male"):
            f0 = 120.0
        else:
            f0 = 160.0
        f0 *= self._EMOTION_PITCH.get(emotion_label, 1.0)

        duration = max(0.35, len(text) / (13.0 * max(0.3, float(speed))))
        sr = 22050
        n = int(duration * sr)
        t = np.arange(n) / sr
        excitement = 0.10 if emotion_label in ("happy", "surprised", "angry") else 0.04
        f_inst = f0 * (1.0 + excitement * np.sin(2 * np.pi * 0.8 * t))
        if emotion_label == "surprised":
            f_inst = f_inst * (1.0 + 0.10 * (t / max(duration, 0.01)))
        phase = 2 * np.pi * np.cumsum(f_inst) / sr
        signal = np.sin(phase) + 0.40 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)
        env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.2 * t)
        env = np.clip(env, 0.08, 1.0)
        fade = min(int(0.03 * sr), n // 4)
        if fade > 0:
            env[:fade] *= np.linspace(0, 1, fade)
            env[-fade:] *= np.linspace(1, 0, fade)
        signal = (signal * env * 0.35).astype(np.float32)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        write_wav_pcm16(out_path, signal, sr)
        return n / sr


class TtsRouter:
    def __init__(self, threads: int = 2, acceleration: str = "cpu",
                 hardware=None, log=None, vulkan_adapter: int = 0):
        self.sherpa = SherpaPiperTts(threads=threads)
        self.piper_cli = PiperCliTts()
        self.kokoro = KokoroTts(
            acceleration=acceleration, hardware=hardware, log=log,
            vulkan_adapter=vulkan_adapter,
        )
        self.chatterbox = ChatterboxTts()
        self.fake = FakeTts()

    def synth(self, text: str, voice_id: str, speed: float, out_path: str,
              pitch_hz: float = 0.0, emotion_label: str = "neutral", demo: bool = False,
              reference_wav: str | None = None) -> float:
        if demo or voice_id in ("demo-female", "demo-male", ""):
            return self.fake.synth(text, voice_id, speed, out_path,
                                   pitch_hz=pitch_hz, emotion_label=emotion_label)
        if voice_id.startswith("clone:"):
            return self.chatterbox.synth(
                text, reference_wav, speed, out_path, emotion_label=emotion_label,
            )
        voice = _VOICE_BY_ID.get(voice_id)
        if voice is not None and voice.engine == "kokoro":
            if not self.kokoro.available():
                raise RuntimeError(
                    "Kokoro voices need the Kokoro pack — download it in the "
                    "Models tab, or pick a Piper voice for this speaker."
                )
            return self.kokoro.synth(text, voice_id, speed, out_path)
        if self.sherpa.available(voice_id):
            return self.sherpa.synth(text, voice_id, speed, out_path)
        if self.piper_cli.available(voice_id):
            return self.piper_cli.synth(text, voice_id, speed, out_path)
        raise RuntimeError(
            f"Voice '{voice_id}' is not downloaded yet. Open the Models tab "
            "and download it (takes ~10 seconds), then render again."
        )

    def clear_caches(self) -> None:
        self.sherpa.clear_cache()
        self.kokoro.clear_cache()


def make_tts_router(threads: int = 2, acceleration: str = "cpu",
                    hardware=None, log=None, vulkan_adapter: int = 0) -> TtsRouter:
    return TtsRouter(
        threads=threads, acceleration=acceleration, hardware=hardware,
        log=log, vulkan_adapter=vulkan_adapter,
    )


# --------------------------------------------------------------------------
# Demucs (optional "keep music" pack)
# --------------------------------------------------------------------------

def _write_wav_stereo(path: str, ch_first: np.ndarray, sample_rate: int) -> None:
    arr = np.asarray(ch_first, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr])
    interleaved = np.clip(arr.T.reshape(-1), -1.0, 1.0)
    pcm = (interleaved * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(int(arr.shape[0]))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


class DemucsSeparator:
    """HTDemucs separation through the optional ``demucs-onnx`` runtime.

    demucs-onnx owns the model download and cache layout.  The catalog
    installer seeds ``components/demucs`` with ``prewarm("htdemucs")``;
    a flat ``components/demucs/htdemucs.onnx`` file is deliberately not
    treated as installed because the library will not discover that file.
    Returned stems are ``(channels, samples)`` float32 arrays at the
    input WAV's native sample rate.
    """

    _REPO_CACHE = "models--StemSplitio--htdemucs-onnx"

    def _cache_dir(self) -> Path:
        return config.components_dir() / "demucs"

    def _model_file(self) -> Path | None:
        base = self._cache_dir()
        if not base.exists():
            return None
        # hf_hub_download(cache_dir=base) stores models directly below
        # <cache_dir>/models--..., not below a second hub/ directory.
        candidates = list(base.glob(f"{self._REPO_CACHE}/snapshots/*/htdemucs.onnx"))
        return sorted(candidates)[0] if candidates else None

    def available(self) -> bool:
        return self._model_file() is not None

    def separate_to_music(self, wav_path: str, out_wav: str,
                          cancel: threading.Event | None = None) -> str:
        try:
            import demucs_onnx
        except Exception as exc:
            raise RuntimeError(
                "Studio music separation needs the demucs-onnx runtime, which "
                "is not part of this build (source installs: pip install "
                "demucs-onnx; Python 3.11+). Falling back to lightweight "
                "background ducking."
            ) from exc
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cancelled")
        if not self.available():
            raise RuntimeError(
                "Demucs model pack is not downloaded. Install it first with: "
                "avsync --install-component demucs-pack"
            )

        # demucs_onnx.resamples for inference and returns at the input's
        # native rate.  The pipeline extracts original_48k.wav, so using a
        # hard-coded 44100 Hz here would make the background 8.8% too fast.
        with wave.open(str(wav_path), "rb") as wf:
            input_sr = int(wf.getframerate())
        cache_dir = self._cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            stems = demucs_onnx.separate(
                wav_path,
                model="htdemucs",
                stems=["drums", "bass", "other"],
                cache_dir=cache_dir,
                # demucs-onnx documents DirectML as unsafe for this graph
                # (very high VRAM and incorrect stems).  Never inherit a
                # globally installed GPU provider here.
                providers="cpu",
            )
        except TypeError as exc:
            raise RuntimeError(
                "The installed demucs-onnx version has an incompatible "
                "separate() API; install demucs-onnx>=0.3.5 (Python 3.11+)."
            ) from exc
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cancelled")
        if not isinstance(stems, dict) or not stems:
            raise RuntimeError("demucs-onnx returned no stems (API mismatch).")

        def _arr(key: str) -> np.ndarray | None:
            value = stems.get(key)
            return np.asarray(value, dtype=np.float32) if value is not None else None

        # Keep the instrumental (everything except vocals).  Requesting
        # these three stems also avoids materialising the vocal stem for
        # specialist models; the single-file htdemucs model still computes
        # all stems internally, as expected.
        parts = [_arr(name) for name in ("drums", "bass", "other")]
        if any(part is None for part in parts):
            raise RuntimeError("Demucs returned no music stems (drums/bass/other).")
        music = parts[0].copy()  # type: ignore[union-attr]
        for part in parts[1:]:
            assert part is not None
            n = min(music.shape[-1], part.shape[-1])
            music = music[..., :n] + part[..., :n]
        _write_wav_stereo(out_wav, music, input_sr)
        return out_wav


# --------------------------------------------------------------------------
# Studio voice cloning (optional pack, GPU) — Chatterbox
# --------------------------------------------------------------------------

class ChatterboxTts:
    """Zero-shot cloning of the original speaker (Chatterbox, MIT weights).

    Two execution modes:
    * In-process, when `chatterbox-tts` is installed next to AVSync itself
      (source/dev installs via the Models tab pip installer).
    * Sidecar venv (packaged app): set AVSYNC_CHATTERBOX_PYTHON to a venv
      python that has chatterbox-tts; synthesis runs through
      `chatterbox_sidecar.py` (stdlib-only launcher).

    Needs a CUDA GPU (8 GB VRAM minimum, 16 GB RAM recommended). On CPU with
    no CUDA it refuses with a plain explanation.
    """

    _EXAGGERATION = {
        "angry": 1.35, "happy": 1.25, "surprised": 1.20, "fearful": 1.15,
        "sad": 0.70, "calm": 0.85, "neutral": 1.0,
    }

    def __init__(self):
        self._model = None

    @staticmethod
    def _guidance() -> str:
        return (
            "Install the Studio clone pack in the Models tab (needs an NVIDIA "
            "GPU with at least 8 GB VRAM and a 16 GB RAM machine), or point "
            "AVSYNC_CHATTERBOX_PYTHON at a venv python with "
            "`pip install chatterbox-tts`."
        )

    def available(self) -> bool:
        if os.environ.get("AVSYNC_CHATTERBOX_PYTHON"):
            return Path(os.environ["AVSYNC_CHATTERBOX_PYTHON"]).exists()
        try:
            import importlib.util

            return importlib.util.find_spec("chatterbox") is not None
        except Exception:
            return False

    def synth(self, text: str, reference_wav: str | None, speed: float, out_path: str,
              emotion_label: str = "neutral") -> float:
        from . import media

        if not reference_wav or not Path(reference_wav).exists():
            raise RuntimeError(
                "Voice cloning needs a reference clip of the original speaker "
                "(seconds of clean speech from their longest line). " + self._guidance()
            )
        exaggeration = self._EXAGGERATION.get(emotion_label, 1.0)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)

        sidecar = os.environ.get("AVSYNC_CHATTERBOX_PYTHON")
        if sidecar and Path(sidecar).exists():
            script = Path(__file__).parent / "chatterbox_sidecar.py"
            raw = str(out_path) + ".raw.wav"
            proc = subprocess.run(
                [sidecar, str(script), "--reference", str(reference_wav),
                 "--output", raw, "--exaggeration", str(exaggeration)],
                input=text.encode("utf-8"), capture_output=True, timeout=1800,
            )
            if proc.returncode != 0:
                tail = (proc.stderr or b"").decode("utf-8", "replace")[-800:]
                raise RuntimeError(f"Chatterbox sidecar failed: {tail}\n" + self._guidance())
            Path(raw).replace(out_path)
        else:
            samples, sr = self._synth_direct(text, reference_wav, exaggeration)
            write_wav_pcm16(out_path, samples, sr)

        duration = media.wav_duration(out_path)
        if abs(float(speed) - 1.0) > 0.03:
            tmp = str(out_path) + ".spd.wav"
            media.apply_audio_filter(out_path, tmp, media.atempo_chain(float(speed)))
            Path(tmp).replace(out_path)
            duration = media.wav_duration(out_path) or duration
        return duration

    def _synth_direct(self, text: str, reference_wav: str, exaggeration: float):
        try:
            from chatterbox.tts import ChatterboxTTS
        except Exception as exc:
            raise RuntimeError(
                "The chatterbox-tts package is not available in this Python. " + self._guidance()
            ) from exc
        if self._model is None:
            device = "cpu"
            try:
                import torch

                if torch.cuda.is_available():
                    device = "cuda"
                else:
                    raise RuntimeError(
                        "Chatterbox cloning needs a CUDA GPU — no CUDA device "
                        "was found. Use a Piper voice instead, or render on a "
                        "GPU machine. " + self._guidance()
                    )
            except RuntimeError:
                raise
            except Exception:
                pass
            self._model = ChatterboxTTS.from_pretrained(device=device)
        wav = self._model.generate(
            text, audio_prompt_path=str(reference_wav), exaggeration=float(exaggeration),
        )
        if hasattr(wav, "squeeze"):
            samples = wav.squeeze(0).detach().cpu().numpy().astype(np.float32)
        else:
            samples = np.asarray(wav, dtype=np.float32).reshape(-1)
        return samples.reshape(-1), int(getattr(self._model, "sr", 24000))

