"""Emotion analysis — the mandatory core stage of the pipeline.

Every segment gets an emotion result. Two layers feed it:

1. **Prosody engine (always on, no model download, works for every
   language).** From the segment audio we measure loudness/energy, speaking
   rate, median pitch and pitch variation, brightness (spectral centroid),
   tremor (frame-energy instability), plus text cues (``? ! …`` emphasis).
   Features are normalised *per speaker* (z-scores against that speaker's own
   median), because "loud for this person" matters, not absolute loudness.
   A transparent rule-based classifier maps the normalised features to one of
   neutral/happy/angry/sad/fearful/surprised/calm plus arousal/valence.

2. **SenseVoice HD pack (optional download, same ONNX runtime as
   diarization).** When installed, segments are also passed to
   SenseVoice-Small int8 which returns a neural emotion tag; the tag is
   fused with the prosody result (`merge_hd_emotion`). Best coverage for
   zh/en/ja/ko source audio; the prosody engine alone covers everything else.

The emotion result then drives delivery: `delivery_for` converts a label +
intensity into a TTS speed factor, gain and pitch shift that the time-fit
stage applies (see timefit.py / pipeline.py). Users can override the emotion
per segment in the review screen (`source='user'`).
"""

from __future__ import annotations

import re
import wave
from dataclasses import dataclass

import numpy as np

from .segments import EmotionResult

EMOTION_LABELS = ["neutral", "happy", "angry", "sad", "fearful", "surprised", "calm"]

# Delivery presets: how we *perform* the line with a plain TTS voice.
# speed multiplies speaking rate, gain_db shifts loudness, pitch_st shifts pitch.
DELIVERY = {
    "neutral":   {"speed": 1.00, "gain_db": 0.0,  "pitch_st": 0.0},
    "happy":     {"speed": 1.07, "gain_db": 1.5,  "pitch_st": 1.0},
    "angry":     {"speed": 1.08, "gain_db": 2.0,  "pitch_st": 0.5},
    "surprised": {"speed": 1.05, "gain_db": 1.0,  "pitch_st": 2.0},
    "fearful":   {"speed": 1.10, "gain_db": 0.0,  "pitch_st": 1.5},
    "sad":       {"speed": 0.93, "gain_db": -1.5, "pitch_st": -1.0},
    "calm":      {"speed": 0.97, "gain_db": -0.5, "pitch_st": 0.0},
}

# Arousal/valence priors used when fusing an HD (SenseVoice) label.
_HD_PRIORS = {
    "happy": (0.80, 0.60),
    "angry": (0.85, -0.55),
    "sad": (0.25, -0.60),
    "neutral": (0.50, 0.0),
    "surprised": (0.75, 0.20),
    "fearful": (0.70, -0.50),
    "calm": (0.30, 0.25),
}

_LABEL_VALENCE = {
    "happy": 0.60, "angry": -0.55, "sad": -0.60, "fearful": -0.50,
    "surprised": 0.20, "calm": 0.25, "neutral": 0.0,
}


def delivery_for(label: str, intensity: float = 1.0) -> dict:
    """Scale a delivery preset by emotion intensity (0.35..1.0 effect)."""
    base = DELIVERY.get(label, DELIVERY["neutral"])
    k = min(1.0, max(0.35, float(intensity)))
    return {
        "speed": 1.0 + (base["speed"] - 1.0) * k,
        "gain_db": base["gain_db"] * k,
        "pitch_st": base["pitch_st"] * k,
    }


# --------------------------------------------------------------------------
# WAV I/O (stdlib only — our pipeline always produces PCM16 WAV via FFmpeg)
# --------------------------------------------------------------------------

def read_wav_pcm16(path: str) -> tuple[np.ndarray, int]:
    """Read a PCM16 WAV file -> (int16 mono samples, sample_rate)."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        ch = wf.getnchannels()
        raw = wf.readframes(n)
    samples = np.frombuffer(raw, dtype=np.int16).copy()
    if ch > 1:
        samples = samples.reshape(-1, ch)[:, 0].copy()
    return samples, sr


def write_wav_pcm16(path: str, samples_f32: np.ndarray, sample_rate: int) -> None:
    clipped = np.clip(samples_f32, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def to_float(samples) -> np.ndarray:
    arr = np.asarray(samples)
    if arr.dtype == np.int16:
        return arr.astype(np.float32) / 32768.0
    if arr.dtype == np.int32:
        return arr.astype(np.float32) / 2147483648.0
    return arr.astype(np.float32)


# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------

@dataclass
class AudioFeatures:
    duration: float = 0.0
    rms_db: float = -60.0
    energy_p90_db: float = -60.0
    energy_iqr_db: float = 0.0
    zcr: float = 0.0
    centroid_hz: float = 0.0
    f0_median_hz: float = 0.0
    f0_iqr_st: float = 0.0
    f0_final_rise_st: float = 0.0
    tremor: float = 0.0
    speech_rate_cps: float = 0.0
    char_count: int = 0
    word_count: int = 0
    is_question: bool = False
    is_exclamation: bool = False
    has_ellipsis: bool = False
    caps_ratio: float = 0.0
    pause_before: float = 0.0
    pause_after: float = 0.0

    def to_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def _evenly_sampled_indices(n: int, max_count: int) -> np.ndarray:
    if n <= max_count:
        return np.arange(n)
    idx = np.linspace(0, n - 1, max_count).astype(int)
    return np.unique(idx)


def _f0_track(samples: np.ndarray, sr: int) -> np.ndarray:
    """Autocorrelation F0 per 50 ms frame (10 ms hop), voiced frames only.

    Returns F0 values in chronological order. Capped frame count keeps this
    cheap on an 8 GB laptop even for long segments.
    """
    frame_len = max(256, int(sr * 0.05))
    hop = max(128, int(sr * 0.02))
    if len(samples) < frame_len:
        samples = np.pad(samples, (0, frame_len - len(samples)))
    starts = np.arange(0, len(samples) - frame_len + 1, hop)
    starts = starts[_evenly_sampled_indices(len(starts), 80)]
    min_lag = max(2, int(sr / 400))
    max_lag = min(frame_len - 1, int(sr / 60))
    f0s: list[float] = []
    for s in starts:
        frame = samples[s:s + frame_len].astype(np.float64)
        frame -= frame.mean()
        if np.max(np.abs(frame)) < 1e-4:
            continue
        corr = np.correlate(frame, frame, mode="full")[frame_len - 1:]
        if corr[0] <= 0:
            continue
        corr = corr / corr[0]
        seg = corr[min_lag:max_lag + 1]
        if len(seg) == 0:
            continue
        lag = int(np.argmax(seg)) + min_lag
        if corr[lag] < 0.35:
            continue  # unvoiced / noisy frame
        f0s.append(sr / lag)
    return np.array(f0s, dtype=float)


def extract_features(
    samples,
    sample_rate: int,
    text: str = "",
    pause_before: float = 0.0,
    pause_after: float = 0.0,
) -> AudioFeatures:
    x = to_float(samples)
    sr = sample_rate
    duration = len(x) / sr if sr else 0.0
    feat = AudioFeatures(duration=duration, pause_before=pause_before, pause_after=pause_after)

    text_clean = (text or "").strip()
    feat.char_count = len(text_clean)
    feat.word_count = len(text_clean.split()) if text_clean else 0
    feat.speech_rate_cps = feat.char_count / duration if duration > 0.05 else 0.0
    feat.is_question = "?" in text_clean or "？" in text_clean
    feat.is_exclamation = "!" in text_clean or "！" in text_clean
    feat.has_ellipsis = "..." in text_clean or "…" in text_clean
    letters = [c for c in text_clean if c.isalpha()]
    feat.caps_ratio = (
        sum(1 for c in letters if c.isupper()) / len(letters) if letters else 0.0
    )

    if len(x) == 0:
        return feat

    rms = float(np.sqrt(np.mean(x ** 2) + 1e-12))
    feat.rms_db = 20.0 * np.log10(rms + 1e-9)

    # Frame energies (25 ms window, 10 ms hop) — vectorised.
    frame_len = max(64, int(sr * 0.025))
    hop = max(32, int(sr * 0.01))
    if len(x) >= frame_len:
        windows = np.lib.stride_tricks.sliding_window_view(x, frame_len)[::hop]
        frame_rms = np.sqrt(np.mean(windows.astype(np.float64) ** 2, axis=1) + 1e-12)
        frame_db = 20.0 * np.log10(frame_rms + 1e-9)
        feat.energy_p90_db = float(np.percentile(frame_db, 90))
        feat.energy_iqr_db = float(np.percentile(frame_db, 75) - np.percentile(frame_db, 25))
        mean_rms = float(frame_rms.mean()) if len(frame_rms) else 0.0
        feat.tremor = float(np.std(frame_rms) / mean_rms) if mean_rms > 1e-6 else 0.0
        feat.tremor = min(feat.tremor, 2.0)

        # Zero-crossing rate + spectral centroid on an evenly sampled subset.
        sub = [_evenly_sampled_indices(len(windows), 120)]
        sel = windows[sub[0]].astype(np.float64)
        signs = np.signbit(sel)
        feat.zcr = float(np.mean(np.abs(np.diff(signs.astype(np.int8), axis=1)))) / 2.0
        mags = np.abs(np.fft.rfft(sel * np.hanning(frame_len), axis=1))
        freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
        denom = mags.sum(axis=1) + 1e-12
        centroids = (mags * freqs).sum(axis=1) / denom
        feat.centroid_hz = float(np.median(centroids)) if len(centroids) else 0.0

    f0s = _f0_track(x, sr)
    if len(f0s) >= 3:
        med = float(np.median(f0s))
        feat.f0_median_hz = med
        if med > 0:
            st = 12.0 * np.log2(f0s / med)
            feat.f0_iqr_st = float(np.percentile(st, 75) - np.percentile(st, 25))
            q = max(1, len(st) // 4)
            final_med = float(np.median(st[-q:]))
            mid_med = float(np.median(st[len(st) // 3: 2 * len(st) // 3])) if len(st) >= 3 else 0.0
            feat.f0_final_rise_st = final_med - mid_med

    return feat


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _median(values, default: float) -> float:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return float(np.median(vals)) if vals else default


def classify_one(f: AudioFeatures, ref: dict) -> EmotionResult:
    """Classify one segment against its speaker's reference medians."""
    ref_rms = ref.get("rms_db", f.rms_db)
    ref_rate = ref.get("speech_rate_cps", f.speech_rate_cps) or 1.0
    ref_f0 = ref.get("f0_median_hz", f.f0_median_hz)
    ref_cent = ref.get("centroid_hz", f.centroid_hz) or 1.0

    e = _clamp((f.rms_db - ref_rms) / 7.0, -1.5, 1.5)                       # energy z
    rr = _clamp(((f.speech_rate_cps - ref_rate) / ref_rate) / 0.45, -1.5, 1.5)  # rate z
    if f.f0_median_hz > 0 and ref_f0 > 0:
        pitch_rel_st = 12.0 * np.log2(f.f0_median_hz / ref_f0)
    else:
        pitch_rel_st = 0.0
    pp = _clamp(pitch_rel_st / 6.0, -1.0, 1.0)
    pvar = _clamp(f.f0_iqr_st / 5.0, 0.0, 1.5)
    bright = _clamp((f.centroid_hz - ref_cent) / max(ref_cent * 0.6, 1.0), -1.0, 1.5)
    tremor_n = _clamp(f.tremor / 1.2, 0.0, 1.0)
    rise = _clamp(f.f0_final_rise_st / 4.0, 0.0, 1.0)

    e_pos, e_neg = max(e, 0.0), max(-e, 0.0)
    r_pos, r_neg = max(rr, 0.0), max(-rr, 0.0)
    p_pos = max(pp, 0.0)

    scores = {
        "angry": 1.10 * e_pos + 0.55 * r_pos + 0.45 * max(bright, 0.0)
                 - 0.35 * pvar + 0.35 * f.is_exclamation + 0.25 * p_pos
                 + 0.30 * max(f.caps_ratio - 0.5, 0.0),
        "happy": 0.85 * e_pos + 0.65 * r_pos + 0.75 * pvar + 0.30 * p_pos
                 + 0.30 * f.is_exclamation + 0.15 * f.is_question,
        # Surprise = unusually high pitch for this speaker + rising ending
        # + question, usually in a short burst.
        "surprised": 1.25 * p_pos + 0.90 * rise + 0.50 * f.is_question
                     + (0.40 if (f.duration < 1.2 and f.is_question) else 0.0),
        "fearful": 0.70 * r_pos + 0.60 * p_pos + 0.80 * tremor_n
                   - 0.30 * e_pos + 0.20 * f.has_ellipsis,
        "sad": 1.15 * e_neg + 0.85 * r_neg + 0.45 * (1.0 - min(pvar, 1.0))
               + 0.35 * f.has_ellipsis + (0.20 if f.duration > 2.5 else 0.0),
        "calm": 0.55 * r_neg + 0.40 * (1.0 - min(pvar, 1.0)) + 0.30 * e_neg
                + (0.20 if f.pause_after > 0.4 else 0.0) - 0.35 * f.has_ellipsis,
        "neutral": 0.55,
    }

    label, top = max(scores.items(), key=lambda kv: kv[1])
    if top < 0.62:
        label = "neutral"
        top = max(top, 0.55)

    intensity = 1.0 / (1.0 + np.exp(-(top - 0.55) * 2.2))
    intensity = float(_clamp(intensity, 0.15, 0.95))
    if label == "neutral":
        intensity = float(_clamp(1.0 - intensity, 0.35, 0.8))

    arousal = 0.5 + 0.32 * e + 0.22 * rr + 0.12 * pp + 0.10 * pvar + (0.06 if f.is_exclamation else 0.0)
    arousal = float(_clamp(arousal, 0.02, 0.98))
    valence = float(_clamp(_LABEL_VALENCE.get(label, 0.0) * intensity, -1.0, 1.0))

    return EmotionResult(label=label, intensity=intensity, arousal=arousal,
                         valence=valence, source="prosody")


def analyze_emotions(items: list[dict], hd_labels: list[str | None] | None = None) -> list[EmotionResult]:
    """Batch emotion analysis (the mandatory pipeline stage).

    items: [{"samples": np array, "sample_rate": int, "text": str,
             "speaker_id": str, "pause_before": float, "pause_after": float}]
    hd_labels: optional per-segment SenseVoice tags (or None entries).
    Returns one EmotionResult per item, in order. Also attaches the raw
    features to each result via item["features"] for persistence/debug.
    """
    feats: list[AudioFeatures] = []
    for it in items:
        f = extract_features(
            it["samples"], int(it.get("sample_rate", 16000)), it.get("text", ""),
            pause_before=float(it.get("pause_before", 0.0)),
            pause_after=float(it.get("pause_after", 0.0)),
        )
        feats.append(f)
        it["features"] = f

    # Per-speaker reference medians.
    by_speaker: dict[str, list[AudioFeatures]] = {}
    for it, f in zip(items, feats, strict=True):
        by_speaker.setdefault(str(it.get("speaker_id", "SPEAKER_00")), []).append(f)

    refs: dict[str, dict] = {}
    for spk, group in by_speaker.items():
        refs[spk] = {
            "rms_db": _median([g.rms_db for g in group], group[0].rms_db),
            "speech_rate_cps": _median([g.speech_rate_cps for g in group], group[0].speech_rate_cps or 1.0),
            "f0_median_hz": _median([g.f0_median_hz for g in group if g.f0_median_hz > 0], group[0].f0_median_hz),
            "centroid_hz": _median([g.centroid_hz for g in group], group[0].centroid_hz or 1.0),
        }

    results: list[EmotionResult] = []
    for i, (it, f) in enumerate(zip(items, feats, strict=True)):
        ref = refs.get(str(it.get("speaker_id", "SPEAKER_00")), {})
        result = classify_one(f, ref)
        if hd_labels and i < len(hd_labels) and hd_labels[i]:
            result = merge_hd_emotion(result, hd_labels[i])
        results.append(result)
    return results


# --------------------------------------------------------------------------
# SenseVoice HD fusion
# --------------------------------------------------------------------------

_SENSEVOICE_MAP = {
    "HAPPY": "happy", "SAD": "sad", "ANGRY": "angry", "NEUTRAL": "neutral",
    "SURPRISED": "surprised", "FEARFUL": "fearful", "SCARED": "fearful",
    "DISGUSTED": "angry", "CONTEMPT": "angry", "CALM": "calm",
}


def parse_sensevoice_tags(text: str) -> str | None:
    """Extract an emotion label from SenseVoice rich-transcription text,
    e.g. '<|en|><|HAPPY|><|Speech|>Hello' -> 'happy'."""
    if not text:
        return None
    for m in re.finditer(r"<\|([A-Za-z]+)\|>", text):
        mapped = _SENSEVOICE_MAP.get(m.group(1).upper())
        if mapped:
            return mapped
    return None


def merge_hd_emotion(base: EmotionResult, hd_label: str | None) -> EmotionResult:
    """Fuse a neural HD label with the prosody result."""
    if not hd_label:
        return base
    label = _SENSEVOICE_MAP.get(str(hd_label).strip().upper(), str(hd_label).strip().lower())
    if label not in _HD_PRIORS:
        return base
    hd_arousal, hd_valence = _HD_PRIORS[label]
    return EmotionResult(
        label=label,
        intensity=float(_clamp(max(base.intensity, 0.65), 0.0, 0.95)),
        arousal=float(_clamp(0.5 * base.arousal + 0.5 * hd_arousal, 0.02, 0.98)),
        valence=float(_clamp(0.5 * base.valence + 0.5 * hd_valence, -1.0, 1.0)),
        source="sensevoice+prosody",
    )
