"""Headless CLI modes used by the Windows CI job (and power users).

--install-voice and --synth-check prove the real catalog download path and
real Piper synthesis inside the packaged exe. The synthesis engine is
faked here with a stub that writes a real WAV, so the verification logic
(duration + non-silent RMS) is exercised end to end without any models.
"""

import json
from types import SimpleNamespace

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


def test_headless_install_state_write_failure_reports_error(home, monkeypatch):
    from avsync import config

    config.save_state(config.FirstRunState(done=True))
    state_before = config.state_path().read_bytes()
    files_dir = home / "files"
    files_dir.mkdir()
    (files_dir / "model.onnx").write_bytes(b"fake")

    class FakeManager:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def install(self, comp, ctx):
            del comp, ctx
            return str(files_dir)

    def fail_mark(component_id, path=""):
        del component_id, path
        raise OSError("disk full")

    monkeypatch.setattr(
        "avsync.catalog.component_status", lambda comp, ctx: {"installed": False}
    )
    monkeypatch.setattr("avsync.catalog.DownloadManager", FakeManager)
    monkeypatch.setattr(config, "mark_component_installed", fail_mark)

    code = cli._install_component_headless(
        SimpleNamespace(id="fake-component"),
        SimpleNamespace(),
        "install-component.json",
        {"component_id": "fake-component"},
        files_dir,
    )

    assert code == 1
    report = json.loads((home / "install-component.json").read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert "disk full" in report["error"]
    assert config.state_path().read_bytes() == state_before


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


def _cli_args(**overrides):
    values = {
        "target": "de",
        "source": "auto",
        "out": "out.mp4",
        "profile": "balanced",
        "background": "voice_only",
        "acceleration": None,
        "vulkan_adapter": None,
        "cli_video": "input.mp4",
        "cli_videos": ["input.mp4"],
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _competing_settings_patch(current):
    # Simulate another process/API saving while the CLI render is in flight.
    current.target_lang = "fr"
    current.profile = "quality"
    return current


def test_cli_single_calibration_merges_competing_settings(home, monkeypatch):
    from avsync import config

    config.save_settings(config.Settings(
        target_lang="en",
        profile="balanced",
        calibrated_cps={"old|en": 8.0},
    ))

    class FakeApi:
        def __init__(self, demo_mode=False):
            del demo_mode
            self.settings = config.load_settings()

    class FakePipeline:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.calibrations = {"new|de": 12.5}

        def transcribe_phase(self, cfg):
            del cfg
            return SimpleNamespace(segments=[])

        def render_phase(self, job):
            del job
            config.update_settings(_competing_settings_patch)
            return "out.mp4"

    monkeypatch.setattr("avsync.api.Api", FakeApi)
    monkeypatch.setattr("avsync.pipeline.Pipeline", FakePipeline)

    assert cli._run_cli(_cli_args(), demo=False) == 0
    saved = config.load_settings()
    assert (saved.target_lang, saved.profile) == ("fr", "quality")
    assert saved.calibrated_cps == {"old|en": 8.0, "new|de": 12.5}


def test_cli_batch_calibration_merges_competing_settings(home, monkeypatch):
    from avsync import config

    config.save_settings(config.Settings(
        target_lang="en",
        profile="balanced",
        calibrated_cps={"old|en": 8.0},
    ))

    class FakeApi:
        def __init__(self, demo_mode=False):
            del demo_mode
            self.settings = config.load_settings()

    class FakeBatchRunner:
        def __init__(self, items, *args, **kwargs):
            del args, kwargs
            self.items = items
            self.calibrations = {"batch|de": 14.0}
            self.ok = True

        def run(self):
            config.update_settings(_competing_settings_patch)

        def count(self, status):
            return len(self.items) if status == "done" else 0

    monkeypatch.setattr("avsync.api.Api", FakeApi)
    monkeypatch.setattr("avsync.batch.BatchRunner", FakeBatchRunner)

    args = _cli_args(out="", cli_videos=["a.mp4", "b.mp4"])
    assert cli._run_cli_batch(args, demo=False) == 0
    saved = config.load_settings()
    assert (saved.target_lang, saved.profile) == ("fr", "quality")
    assert saved.calibrated_cps == {"old|en": 8.0, "batch|de": 14.0}


def test_cli_batch_calibration_write_failure_returns_error_report(
    home, monkeypatch
):
    from avsync import config

    config.save_settings(config.Settings(target_lang="en"))

    class FakeApi:
        def __init__(self, demo_mode=False):
            del demo_mode
            self.settings = config.load_settings()

    class FakeBatchRunner:
        def __init__(self, items, *args, **kwargs):
            del args, kwargs
            self.items = items
            self.calibrations = {"batch|de": 14.0}
            self.ok = True

        def run(self):
            return None

        def count(self, status):
            return len(self.items) if status == "done" else 0

    def fail_update(mutator):
        del mutator
        raise OSError("disk full")

    monkeypatch.setattr("avsync.api.Api", FakeApi)
    monkeypatch.setattr("avsync.batch.BatchRunner", FakeBatchRunner)
    monkeypatch.setattr(config, "update_settings", fail_update)

    args = _cli_args(out="", cli_videos=["a.mp4", "b.mp4"])
    assert cli._run_cli_batch(args, demo=False) == 1
    report = json.loads((home / "batch-report.json").read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert "disk full" in report["error"]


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
