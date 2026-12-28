"""--kokoro-check headless proof + KokoroTts lang routing.

A fake kokoro_onnx module returns a real sine WAV at 24 kHz, so the
report logic (duration + RMS verification, lang selection, missing-pack
error) is exercised end to end without the 140 MB model download.
"""

import json
import sys
import types

import numpy as np
import pytest

from avsync import __main__ as cli
from avsync.engines import _kokoro_lang


class _FakeKokoro:
    calls = []

    def __init__(self, model_path, voices_path):
        type(self).calls.append(("init", model_path, voices_path))

    def create(self, text, voice=None, speed=1.0, lang="en-us", **kwargs):
        type(self).calls.append(("create", voice, speed, lang))
        sr = 24000
        t = np.arange(sr, dtype=np.float32) / sr
        samples = (0.4 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
        return samples, sr


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    _FakeKokoro.calls = []
    fake = types.ModuleType("kokoro_onnx")
    fake.Kokoro = _FakeKokoro
    monkeypatch.setitem(sys.modules, "kokoro_onnx", fake)
    return tmp_path


def _install_fake_pack(home):
    d = home / "components" / "kokoro"
    d.mkdir(parents=True)
    (d / "kokoro-v1.0.int8.onnx").write_bytes(b"fake-model")
    (d / "voices-v1.0.bin").write_bytes(b"fake-voices")


def test_kokoro_lang_mapping():
    assert _kokoro_lang("af_heart") == "en-us"
    assert _kokoro_lang("am_adam") == "en-us"
    assert _kokoro_lang("bf_emma") == "en-gb"
    assert _kokoro_lang("bm_george") == "en-gb"
    assert _kokoro_lang("ef_dora") == "es-es"
    assert _kokoro_lang("ff_siwis") == "fr-fr"
    assert _kokoro_lang("if_sara") == "it-it"
    assert _kokoro_lang("pf_dora") == "pt-br"
    assert _kokoro_lang("unknown") == "en"


def test_kokoro_check_passes_with_pack(home):
    _install_fake_pack(home)
    code = cli.main(["--kokoro-check", "af_heart"])
    assert code == 0
    report = json.loads((home / "kokoro-check.json").read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["voice_id"] == "af_heart"
    assert report["sample_rate"] == 24000
    assert report["duration_s"] >= 0.3 and report["rms"] > 0.01
    assert report["vulkan_session_used"] is False
    assert report["cpu_fallback_used"] is False
    assert report["validation"] == "not_applicable"
    assert (home / "kokoro-check.wav").exists()
    create_calls = [c for c in _FakeKokoro.calls if c[0] == "create"]
    assert create_calls and create_calls[0][3] == "en-us"  # lang kwarg


def test_kokoro_check_gb_voice_uses_en_gb(home):
    _install_fake_pack(home)
    assert cli.main(["--kokoro-check", "bf_emma"]) == 0
    create_calls = [c for c in _FakeKokoro.calls if c[0] == "create"]
    assert create_calls[0][3] == "en-gb"


def test_kokoro_check_honours_saved_acceleration(home, monkeypatch):
    from avsync import acceleration as accel
    from avsync import config
    from avsync.hardware import HardwareInfo

    # Make the unsupported-host fallback deterministic on Windows CI too.
    monkeypatch.setattr(accel.sys, "platform", "linux")
    monkeypatch.setattr(
        "avsync.hardware.detect_hardware",
        lambda: HardwareInfo(ram_total_mb=8192, gpu_is_integrated=False),
    )
    _install_fake_pack(home)
    config.save_settings(config.Settings(acceleration="directml"))
    assert cli.main(["--kokoro-check", "af_heart"]) == 0
    report = json.loads((home / "kokoro-check.json").read_text(encoding="utf-8"))
    assert report["acceleration"]["requested"] == "directml"
    # This Linux test host cannot use DirectML; the check must still succeed
    # through the automatic CPU fallback.
    assert report["acceleration"]["active"] is False
    assert report["acceleration"]["providers"] == ["CPUExecutionProvider"]


def test_kokoro_check_vulkan_falls_back_to_cpu_on_unsupported_host(home, monkeypatch):
    from avsync import acceleration as accel
    from avsync import config

    monkeypatch.setattr(accel.sys, "platform", "linux")
    _install_fake_pack(home)
    config.save_settings(config.Settings(acceleration="vulkan"))
    assert cli.main(["--kokoro-check", "af_heart"]) == 0
    report = json.loads((home / "kokoro-check.json").read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["acceleration"]["requested"] == "vulkan"
    assert report["acceleration"]["active"] is False
    assert report["acceleration"]["providers"] == ["CPUExecutionProvider"]
    assert report["vulkan_session_used"] is False
    assert report["cpu_fallback_used"] is True
    assert report["validation"] == "hardware_required"


def test_kokoro_decision_fields_distinguish_session_and_fallback():
    from types import SimpleNamespace

    tts = SimpleNamespace(last_decision={
        "requested": "vulkan", "active": True,
        "actual_providers": ["WebGpuExecutionProvider", "CPUExecutionProvider"],
    })
    decision, used, fallback = cli._kokoro_decision_fields(tts, "vulkan")
    assert decision["requested"] == "vulkan"
    assert used is True
    assert fallback is False

    tts.last_decision = {
        "requested": "vulkan", "active": False, "fallback_from": "vulkan",
        "actual_providers": ["CPUExecutionProvider"],
    }
    _, used, fallback = cli._kokoro_decision_fields(tts, "vulkan")
    assert used is False
    assert fallback is True

    # An unavailable policy is not proof that a CPU retry ran.  The engine
    # records fallback_from only after the CPU model has been created.
    tts.last_decision = {
        "requested": "vulkan", "active": False,
        "providers": ["CPUExecutionProvider"],
        "actual_providers": ["CPUExecutionProvider"],
    }
    _, used, fallback = cli._kokoro_decision_fields(tts, "vulkan")
    assert used is False
    assert fallback is False

    tts.last_decision = {
        "requested": "directml", "active": False,
        "fallback_from": "directml",
        "actual_providers": ["CPUExecutionProvider"],
    }
    _, used, fallback = cli._kokoro_decision_fields(tts, "directml")
    assert used is False
    assert fallback is True

    tts.last_decision = {
        "requested": "directml", "active": False,
        "actual_providers": ["CPUExecutionProvider"],
    }
    _, used, fallback = cli._kokoro_decision_fields(tts, "directml")
    assert used is False
    assert fallback is False


def test_kokoro_check_without_pack_fails_cleanly(home):
    code = cli.main(["--kokoro-check", "af_heart"])
    assert code == 1
    report = json.loads((home / "kokoro-check.json").read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert "Kokoro pack is not downloaded" in report["error"]
