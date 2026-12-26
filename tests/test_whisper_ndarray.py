"""FasterWhisperAsr must hand faster-whisper a float32 ndarray for 16 kHz
PCM WAVs instead of a file path.

Why: with a path, faster-whisper decodes via PyAV
(av.open(..., metadata_errors="ignore")); the PyAV wheel that resolves on
Windows rejects that kwarg (TypeError in CI build 52012235779). Passing an
array skips PyAV entirely. Non-16kHz inputs keep the path fallback.
"""

import sys
import types
import wave

import numpy as np
import pytest

from avsync.engines import FasterWhisperAsr


class _FakeWhisperModel:
    captured = {}

    def __init__(self, *args, **kwargs):
        pass

    def transcribe(self, audio, **kwargs):
        type(self).captured["audio"] = audio
        type(self).captured["kwargs"] = kwargs

        class _Info:
            language = "en"

        return iter([]), _Info()


@pytest.fixture()
def fake_whisper(monkeypatch):
    mod = types.ModuleType("faster_whisper")
    mod.WhisperModel = _FakeWhisperModel
    parent = types.ModuleType("faster_whisper_pkg")
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    _FakeWhisperModel.captured = {}
    return _FakeWhisperModel


def _write_wav(path, sr):
    samples = (np.sin(np.arange(sr) * 0.01) * 10000).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return samples


def test_16khz_wav_passed_as_float32_array(fake_whisper, tmp_path):
    wav = tmp_path / "a.wav"
    _write_wav(wav, 16000)
    segs, lang = FasterWhisperAsr(model_size="tiny").transcribe(str(wav))
    audio = fake_whisper.captured["audio"]
    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32
    assert len(audio) == 16000
    assert np.max(np.abs(audio)) <= 1.0
    assert segs == [] and lang == "en"


def test_non_16khz_falls_back_to_path(fake_whisper, tmp_path):
    wav = tmp_path / "b.wav"
    _write_wav(wav, 44100)
    FasterWhisperAsr(model_size="tiny").transcribe(str(wav))
    assert fake_whisper.captured["audio"] == str(wav)
