"""Emotion engine tests — synthetic prosody signals, no models needed."""

import numpy as np

from avsync.emotion import (
    analyze_emotions,
    classify_one,
    delivery_for,
    extract_features,
    merge_hd_emotion,
    parse_sensevoice_tags,
)

SR = 16000
REF = {"rms_db": -20.0, "speech_rate_cps": 12.0, "f0_median_hz": 165.0, "centroid_hz": 1800.0}


def make_signal(dur=2.0, amp=0.5, f0_start=180.0, f0_end=180.0, am_rate=0.0, am_depth=0.0):
    n = int(SR * dur)
    t = np.arange(n) / SR
    freq = np.linspace(f0_start, f0_end, n)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    sig = np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)
    if am_rate > 0 and am_depth > 0:
        sig *= 1.0 - am_depth / 2 + am_depth / 2 * np.sin(2 * np.pi * am_rate * t)
    return (sig * amp).astype(np.float32)


def test_loud_fast_varied_pitches_is_high_arousal():
    x = make_signal(dur=2.2, amp=0.65, f0_start=170, f0_end=280, am_rate=5, am_depth=0.4)
    f = extract_features(x, SR, "This is absolutely amazing news!!! Really!!!")
    r = classify_one(f, REF)
    assert r.label in ("happy", "angry")
    assert r.arousal > 0.72
    assert r.source == "prosody"
    assert f.f0_median_hz > 150
    assert f.is_exclamation


def test_quiet_slow_monotone_is_sad_and_low_arousal():
    x = make_signal(dur=3.5, amp=0.035, f0_start=150, f0_end=150)
    f = extract_features(x, SR, "I don't know anymore...")
    r = classify_one(f, REF)
    assert r.label == "sad"
    assert r.arousal < 0.35
    assert r.valence < -0.2
    assert f.has_ellipsis


def test_average_line_at_speaker_reference_is_neutral():
    x = make_signal(dur=2.0, amp=0.18, f0_start=170, f0_end=170)
    f = extract_features(x, SR, "And then we went to the shop.")
    ref = {
        "rms_db": f.rms_db,
        "speech_rate_cps": f.speech_rate_cps,
        "f0_median_hz": f.f0_median_hz,
        "centroid_hz": f.centroid_hz,
    }
    r = classify_one(f, ref)
    assert r.label == "neutral"


def test_short_high_question_is_surprised():
    # High pitch for this speaker with a rising ending — classic surprise.
    x = make_signal(dur=0.9, amp=0.30, f0_start=260, f0_end=340)
    f = extract_features(x, SR, "What?! Really?")
    r = classify_one(f, REF)
    assert r.label == "surprised"
    assert f.is_question
    assert f.f0_final_rise_st > 0


def test_batch_analysis_varies_by_segment():
    items = [
        {"samples": make_signal(2.2, 0.65, 170, 280, am_rate=5, am_depth=0.4), "sample_rate": SR,
         "text": "This is absolutely amazing news!!! Really!!!", "speaker_id": "SPEAKER_00"},
        {"samples": make_signal(3.5, 0.035, 150, 150), "sample_rate": SR,
         "text": "I don't know anymore...", "speaker_id": "SPEAKER_00", "pause_after": 0.8},
        {"samples": make_signal(2.0, 0.20, 165, 170), "sample_rate": SR,
         "text": "So we drove home and made dinner.", "speaker_id": "SPEAKER_00"},
    ]
    results = analyze_emotions(items)
    assert len(results) == 3
    arousals = [r.arousal for r in results]
    assert max(arousals) - min(arousals) > 0.3
    assert results[0].label in ("happy", "angry")
    assert results[1].label == "sad"
    # features were attached for persistence
    assert items[0]["features"].speech_rate_cps > 0
    assert items[0]["features"].f0_median_hz > 0


def test_hd_label_fusion_and_parsing():
    assert parse_sensevoice_tags("<|en|><|HAPPY|><|Speech|>Hello there") == "happy"
    assert parse_sensevoice_tags("<|zh|><|SAD|><|Speech|>你好") == "sad"
    assert parse_sensevoice_tags("plain text") is None

    from avsync.segments import EmotionResult

    base = EmotionResult(label="neutral", intensity=0.4, arousal=0.5, valence=0.0, source="prosody")
    fused = merge_hd_emotion(base, "HAPPY")
    assert fused.label == "happy"
    assert fused.source == "sensevoice+prosody"
    assert fused.intensity >= 0.65
    assert fused.arousal > base.arousal
    # unknown HD label leaves base untouched
    assert merge_hd_emotion(base, "BREATH").label == "neutral"


def test_delivery_presets_scale_with_intensity():
    strong = delivery_for("angry", 1.0)
    weak = delivery_for("angry", 0.35)
    assert strong["speed"] > 1.0 and strong["gain_db"] > 0
    assert weak["speed"] < strong["speed"]
    sad = delivery_for("sad", 1.0)
    assert sad["speed"] < 1.0 and sad["pitch_st"] < 0
    assert delivery_for("neutral", 1.0) == {"speed": 1.0, "gain_db": 0.0, "pitch_st": 0.0}
