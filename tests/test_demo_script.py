"""Regression tests for the real-speech demo generator."""

import numpy as np
import pytest

from avsync import engines
from avsync.emotion import read_wav_pcm16, write_wav_pcm16
from scripts import make_demo_video as demo


class _FakePiper:
    def __init__(self, threads=2):
        self.threads = threads

    def available(self, voice_id):
        return voice_id == "en_US-ljspeech-medium"

    def synth(self, text, voice_id, speed, out_path):
        sample_rate = 16000
        samples = np.full(sample_rate // 10, 0.2, dtype=np.float32)
        write_wav_pcm16(out_path, samples, sample_rate)
        return 0.1


def test_spoken_track_joins_sentences_with_gaps(tmp_path, monkeypatch):
    monkeypatch.setattr(engines, "SherpaPiperTts", _FakePiper)
    wav = tmp_path / "spoken.wav"

    duration = demo._spoken_track(wav)

    # 4 x 0.1 s speech + 0.6 s lead + 3 x 0.8 s gaps + 0.7 s tail.
    assert duration == pytest.approx(4.1, abs=0.02)
    assert wav.exists()
    samples, sample_rate = read_wav_pcm16(str(wav))
    assert sample_rate == 16000
    assert len(samples) == int(4.1 * sample_rate)
    assert np.max(np.abs(samples)) > 0
