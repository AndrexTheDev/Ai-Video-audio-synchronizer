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


def test_cli_batch_missing_files_fails_per_item_and_reports(home):
    code = cli.main(["--demo", "--cli-videos", "nope-a.mp4", "nope-b.mp4"])
    assert code == 1
    report = json.loads((home / "batch-report.json").read_text(encoding="utf-8"))
    assert report["total"] == 2 and report["failed"] == 2 and report["done"] == 0
    assert report["ok"] is False
    assert [i["status"] for i in report["items"]] == ["failed", "failed"]
    assert all(i["error"] for i in report["items"])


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


def test_main_runs_as_toplevel_script_like_in_exe(home):
    """Regression guard: PyInstaller runs __main__.py without package
    context, where relative imports die ('attempted relative import
    with no known parent package'). Reproduce that execution mode:
    run the file directly as a script with src/ on PYTHONPATH."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo / "src")
    env["AVSYNC_HOME"] = str(home)
    proc = subprocess.run(
        [sys.executable, str(repo / "src" / "avsync" / "__main__.py"), "--check"],
        capture_output=True, text=True, timeout=60, env=env,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert "hardware" in report and "recommendation" in report
    assert "acceleration" in report


def test_install_component_unknown_id(home):
    code = cli.main(["--install-component", "gibt-es-nicht"])
    assert code == 2


def test_install_component_known_ids_include_core(home):
    # The dispatch must resolve real catalog components (ffmpeg used by CI);
    # an unknown id listing proves the known set without any downloads.
    from avsync import catalog

    ctx = catalog.DownloadContext(target_lang="de", profile="light")
    ids = {c.id for c in catalog.all_components(ctx)}
    assert {"ffmpeg", "asr-model", "voice-de_DE-thorsten-medium"} <= ids


def test_frozen_noconsole_streams_are_writable(monkeypatch):
    """tqdm/HF downloads must not crash when a GUI exe has no console."""
    import sys

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    cli._ensure_frozen_console_streams()
    assert sys.stdout is not None and sys.stderr is not None
    sys.stdout.write("null stdout")
    sys.stderr.write("null stderr")
    sys.stdout.flush()
    sys.stderr.flush()


def test_install_component_uses_profile_whisper_model(home, monkeypatch):
    """The headless installer and CLI dub must stage the same model."""
    import sys
    import types

    seen = []
    fake_utils = types.ModuleType("faster_whisper.utils")

    def download_model(model):
        seen.append(model)
        return str(home / "whisper-model")

    fake_utils.download_model = download_model
    fake_pkg = types.ModuleType("faster_whisper")
    fake_pkg.__path__ = []
    fake_pkg.utils = fake_utils
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_pkg)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", fake_utils)

    assert cli.main(["--install-component", "asr-model", "--profile", "light"]) == 0
    assert seen == ["base"]
