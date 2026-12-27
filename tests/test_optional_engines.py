"""Graceful degradation of the optional engines (Kokoro, Demucs).

These packs are nice-to-have: when their pip packages or model files are
missing, the engines must fail with a clear, actionable message — never a
raw ImportError — and the pipeline falls back to Piper / ducking.
The tests simulate missing packages via sys.modules blockades so they pass
in every environment (with or without the packages installed).
"""

import sys

import pytest

from avsync import config
from avsync.engines import DemucsSeparator, KokoroTts, TtsRouter


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    return tmp_path


def _block(monkeypatch, name: str):
    monkeypatch.setitem(sys.modules, name, None)


def _fake_kokoro_files(home):
    d = config.components_dir() / "kokoro"
    d.mkdir(parents=True)
    (d / "kokoro-v1.0.int8.onnx").write_bytes(b"fake")
    (d / "voices-v1.0.bin").write_bytes(b"fake")
    return d


def test_kokoro_unavailable_without_files(home):
    assert KokoroTts().available() is False


def test_kokoro_missing_files_clear_error(home, tmp_path):
    with pytest.raises(RuntimeError, match="not downloaded"):
        KokoroTts().synth("hello", "af_heart", 1.0, str(tmp_path / "x.wav"))


def test_kokoro_missing_package_clear_error(home, tmp_path, monkeypatch):
    _fake_kokoro_files(home)
    _block(monkeypatch, "kokoro_onnx")
    with pytest.raises(RuntimeError, match="kokoro-onnx"):
        KokoroTts().synth("hello", "af_heart", 1.0, str(tmp_path / "x.wav"))


def test_router_kokoro_voice_clear_error_without_pack(home, tmp_path, monkeypatch):
    _fake_kokoro_files(home)
    _block(monkeypatch, "kokoro_onnx")
    router = TtsRouter()
    with pytest.raises(RuntimeError, match="kokoro-onnx"):
        router.synth("hello", "af_heart", 1.0, str(tmp_path / "x.wav"))


def test_demucs_unavailable_without_model(home):
    assert DemucsSeparator().available() is False


def test_demucs_missing_package_mentions_ducking_fallback(home, tmp_path, monkeypatch):
    _block(monkeypatch, "demucs_onnx")
    with pytest.raises(RuntimeError, match="ducking"):
        DemucsSeparator().separate_to_music(str(tmp_path / "in.wav"), str(tmp_path / "out.wav"))
