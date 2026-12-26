"""Headless CLI modes used by the Windows CI job (and power users).

--install-voice and --synth-check prove the real catalog download path and
real Piper synthesis inside the packaged exe. The synthesis engine is
faked here with a stub that writes a real WAV, so the verification logic
(duration + non-silent RMS) is exercised end to end without any models.
"""

import json

import numpy as np
import pytest

from avsync import __main__ as cli
from avsync.emotion import write_wav_pcm16


class _FakeSherpa:
    """Stands in for engines.SherpaPiperTts; writes a real WAV file."""

    audible = True

    def __init__(self, threads: int = 2):
        self.threads = threads

    def available(self, voice_id: str) -> bool:
        return voice_id == "fake-voice"

    def synth(self, text: str, voice_id: str, speed: float, out_path: str) -> float:
        sr = 22050
        t = np.arange(sr, dtype=np.float32) / sr
        wave = 0.4 * np.sin(2 * np.pi * 220.0 * t) if self.audible else np.zeros(sr, dtype=np.float32)
        write_wav_pcm16(out_path, wave, sr)
        return 1.0


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    return tmp_path


def test_synth_check_without_voice_fails_cleanly(home):
    code = cli.main(["--synth-check", "de_DE-thorsten-medium"])
    assert code == 1
    report = json.loads((home / "synth-check.json").read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert "No installed Piper voice" in report["error"]


def test_synth_check_audible_passes(home, monkeypatch):
    monkeypatch.setattr("avsync.engines.SherpaPiperTts", _FakeSherpa)
    code = cli.main(["--synth-check", "fake-voice"])
    assert code == 0
    report = json.loads((home / "synth-check.json").read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["voice_id"] == "fake-voice"
    assert report["duration_s"] >= 0.3
    assert report["rms"] > 0.01
    assert (home / "synth-check.wav").exists()


def test_synth_check_silent_fails(home, monkeypatch):
    _FakeSherpa.audible = False
    try:
        monkeypatch.setattr("avsync.engines.SherpaPiperTts", _FakeSherpa)
        code = cli.main(["--synth-check", "fake-voice"])
    finally:
        _FakeSherpa.audible = True
    assert code == 1
    report = json.loads((home / "synth-check.json").read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert report["rms"] == 0.0


def test_synth_check_auto_picks_installed_voice(home, monkeypatch):
    monkeypatch.setattr("avsync.engines.SherpaPiperTts", _FakeSherpa)
    # No voice id given: candidates are filtered by available() -> fake-voice
    # is not in the catalog, so this must fail cleanly (no crash).
    code = cli.main(["--synth-check"])
    assert code == 1
    report = json.loads((home / "synth-check.json").read_text(encoding="utf-8"))
    assert report["ok"] is False


def test_install_voice_unknown_id(home):
    code = cli.main(["--install-voice", "gibt-es-nicht"])
    assert code == 2


def test_install_voice_already_installed_short_circuits(home):
    voice_dir = home / "voices" / "de_DE-thorsten-medium"
    voice_dir.mkdir(parents=True)
    (voice_dir / "model.onnx").write_bytes(b"fake")
    code = cli.main(["--install-voice", "de_DE-thorsten-medium"])
    assert code == 0
    report = json.loads((home / "install-voice.json").read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["voice_id"] == "de_DE-thorsten-medium"
    assert "model.onnx" in report["files"]
