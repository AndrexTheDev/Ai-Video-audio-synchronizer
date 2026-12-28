"""DirectML policy and Kokoro fallback tests (no GPU or model downloads)."""

import sys
import types

import numpy as np

from avsync import acceleration as accel
from avsync import config
from avsync import hardware as hardware_module
from avsync.hardware import HardwareInfo, is_integrated_gpu_name
from avsync.segments import JobConfig, JobData


def _windows(monkeypatch):
    monkeypatch.setattr(accel.sys, "platform", "win32")


def _pack(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    directory = config.components_dir() / "kokoro"
    directory.mkdir(parents=True)
    (directory / "kokoro-v1.0.int8.onnx").write_bytes(b"fake-model")
    (directory / "voices-v1.0.bin").write_bytes(b"fake-voices")
    return directory


def test_acceleration_is_opt_in_and_job_roundtrip(tmp_path):
    assert config.Settings().acceleration == "cpu"
    assert config.Settings.from_dict({"acceleration": "gpu"}).acceleration == "cpu"
    assert config.Settings.from_dict({"acceleration": "directml"}).acceleration == "directml"

    job = JobData(config=JobConfig(video_path="x.mp4", acceleration="directml"))
    job.save(tmp_path)
    loaded = JobData.load(tmp_path)
    assert loaded.config.acceleration == "directml"
    assert JobConfig.from_dict({"video_path": "x", "acceleration": "unknown"}).acceleration == "cpu"


def test_integrated_gpu_detection_is_conservative():
    assert is_integrated_gpu_name("Intel(R) UHD Graphics 770")
    assert is_integrated_gpu_name("Intel(R) Iris(R) Xe Graphics")
    assert is_integrated_gpu_name("AMD Radeon(TM) Graphics")
    assert is_integrated_gpu_name("AMD Radeon(TM) 780M Graphics")
    assert is_integrated_gpu_name("AMD Radeon 780M")
    assert not is_integrated_gpu_name("Intel(R) Arc(A) 770M")
    assert not is_integrated_gpu_name("NVIDIA GeForce RTX 4060")
    assert not is_integrated_gpu_name("AMD Radeon(TM) RX 7600 Graphics")
    assert not is_integrated_gpu_name("AMD Radeon(TM) 7600 Graphics")
    assert not is_integrated_gpu_name("Unknown")


def test_windows_gpu_info_checks_all_adapters(monkeypatch):
    monkeypatch.setattr(
        hardware_module, "_with_timeout",
        lambda _fn, _seconds, _fallback: [
            "NVIDIA GeForce RTX 4060", "Intel(R) UHD Graphics 770",
        ],
    )
    name, integrated = hardware_module._gpu_windows_info()
    assert name == "Intel(R) UHD Graphics 770"
    assert integrated is True


def test_directml_requires_windows_16gb_and_detected_igpu(monkeypatch):
    _windows(monkeypatch)
    hardware = HardwareInfo(ram_total_mb=16384, gpu_is_integrated=True)
    status = accel.directml_status(
        hardware, "directml", available_providers=[accel.DIRECTML_PROVIDER],
    )
    assert status["active"] is True
    assert status["providers"] == [accel.DIRECTML_PROVIDER, accel.CPU_PROVIDER]

    low_ram = HardwareInfo(ram_total_mb=8192, gpu_is_integrated=True)
    assert accel.directml_status(
        low_ram, "directml", available_providers=[accel.DIRECTML_PROVIDER],
    )["active"] is False
    discrete = HardwareInfo(ram_total_mb=16384, gpu_is_integrated=False)
    assert accel.directml_status(
        discrete, "directml", available_providers=[accel.DIRECTML_PROVIDER],
    )["active"] is False

    monkeypatch.setattr(accel.sys, "platform", "linux")
    assert accel.directml_status(
        hardware, "directml", available_providers=[accel.DIRECTML_PROVIDER],
    )["active"] is False


def test_missing_directml_provider_uses_cpu(monkeypatch):
    _windows(monkeypatch)
    monkeypatch.setattr(accel, "_runtime_installed", lambda _providers=None: True)
    hardware = HardwareInfo(ram_total_mb=16384, gpu_is_integrated=True)
    status = accel.directml_status(
        hardware, "directml", available_providers=[accel.CPU_PROVIDER],
    )
    assert status["active"] is False
    assert status["providers"] == [accel.CPU_PROVIDER]
    assert "CPU" in status["message"]


def test_directml_python_310_uses_cpu(monkeypatch):
    _windows(monkeypatch)
    monkeypatch.setattr(accel.sys, "version_info", (3, 10))
    hardware = HardwareInfo(ram_total_mb=16384, gpu_is_integrated=True)
    status = accel.directml_status(
        hardware, "directml", available_providers=[accel.DIRECTML_PROVIDER],
    )
    assert status["active"] is False
    assert status["eligible"] is False
    assert status["providers"] == [accel.CPU_PROVIDER]
    assert "Python 3.11" in status["message"]


def test_cpu_decision_does_not_probe_hardware(monkeypatch):
    def fail_if_called():
        raise AssertionError("CPU mode must not detect a GPU")

    monkeypatch.setattr("avsync.hardware.detect_hardware", fail_if_called)
    decision = accel.provider_decision("cpu")
    assert decision["providers"] == [accel.CPU_PROVIDER]


class _FakeSession:
    def __init__(self, model_path, providers):
        self.model_path = model_path
        self.providers = list(providers)

    def get_providers(self):
        return list(self.providers)


class _FakeKokoroModel:
    def __init__(self, session):
        self.session = session

    def create(self, text, voice=None, speed=1.0, lang=None, **kwargs):
        if accel.DIRECTML_PROVIDER in self.session.providers:
            raise RuntimeError("fake DirectML inference failure")
        sr = 24000
        t = np.arange(sr, dtype=np.float32) / sr
        return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr


def _install_fake_kokoro(monkeypatch, sessions):
    class FakeKokoro:
        @classmethod
        def from_session(cls, session, voices_path):
            return _FakeKokoroModel(session)

    kokoro_module = types.ModuleType("kokoro_onnx")
    kokoro_module.Kokoro = FakeKokoro
    ort_module = types.ModuleType("onnxruntime")

    def inference_session(model_path, providers):
        session = _FakeSession(model_path, providers)
        sessions.append(session)
        return session

    ort_module.InferenceSession = inference_session
    monkeypatch.setitem(sys.modules, "kokoro_onnx", kokoro_module)
    monkeypatch.setitem(sys.modules, "onnxruntime", ort_module)


def test_kokoro_cpu_session_is_forced_even_with_directml_installed(tmp_path, monkeypatch):
    _pack(tmp_path, monkeypatch)
    sessions = []
    _install_fake_kokoro(monkeypatch, sessions)
    monkeypatch.setattr(
        accel, "provider_decision",
        lambda requested, hardware=None: {
            "active": False, "providers": [accel.CPU_PROVIDER],
        },
    )
    from avsync.engines import KokoroTts

    engine = KokoroTts(acceleration="cpu")
    engine._load_model(engine._files())
    assert sessions[0].providers == [accel.CPU_PROVIDER]
    assert engine._using_directml is False


def _fake_directml_decision(requested, hardware=None):
    if requested == "directml":
        return {
            "active": True,
            "providers": [accel.DIRECTML_PROVIDER, accel.CPU_PROVIDER],
        }
    return {"active": False, "providers": [accel.CPU_PROVIDER]}


def test_kokoro_directml_inference_falls_back_to_cpu(tmp_path, monkeypatch):
    _pack(tmp_path, monkeypatch)
    sessions = []
    _install_fake_kokoro(monkeypatch, sessions)
    monkeypatch.setattr(accel, "provider_decision", _fake_directml_decision)
    messages = []
    from avsync.engines import KokoroTts

    engine = KokoroTts(acceleration="directml", log=messages.append)
    output = tmp_path / "fallback.wav"
    duration = engine.synth("hello", "af_heart", 1.0, str(output))
    assert duration > 0
    assert output.exists()
    assert [s.providers for s in sessions] == [
        [accel.DIRECTML_PROVIDER, accel.CPU_PROVIDER],
        [accel.CPU_PROVIDER],
    ]
    assert any("retrying once on CPU" in message for message in messages)
    assert engine._using_directml is False


def test_kokoro_directml_metadata_failure_falls_back_to_cpu(tmp_path, monkeypatch):
    _pack(tmp_path, monkeypatch)
    sessions = []
    _install_fake_kokoro(monkeypatch, sessions)

    class BrokenSession:
        def __init__(self, providers):
            self.providers = list(providers)

        def get_providers(self):
            raise ValueError("provider metadata unavailable")

    def inference_session(model_path, providers):
        if accel.DIRECTML_PROVIDER in providers:
            session = BrokenSession(providers)
        else:
            session = _FakeSession(model_path, providers)
        sessions.append(session)
        return session

    monkeypatch.setattr(sys.modules["onnxruntime"], "InferenceSession", inference_session)
    monkeypatch.setattr(accel, "provider_decision", _fake_directml_decision)
    messages = []
    from avsync.engines import KokoroTts

    engine = KokoroTts(acceleration="directml", log=messages.append)
    engine._load_model(engine._files())

    assert [session.providers for session in sessions] == [
        [accel.DIRECTML_PROVIDER, accel.CPU_PROVIDER],
        [accel.CPU_PROVIDER],
    ]
    assert engine._using_directml is False
    assert engine.last_decision["fallback_from"] == "directml"
    assert engine.last_decision["actual_providers"] == [accel.CPU_PROVIDER]
    assert any("retrying once on CPU" in message for message in messages)


def test_kokoro_cpu_metadata_failure_does_not_invent_actual_providers(tmp_path, monkeypatch):
    _pack(tmp_path, monkeypatch)
    _install_fake_kokoro(monkeypatch, [])

    class BrokenSession:
        def get_providers(self):
            raise ValueError("provider metadata unavailable")

    monkeypatch.setattr(
        sys.modules["onnxruntime"], "InferenceSession",
        lambda _model_path, providers: BrokenSession(),
    )
    monkeypatch.setattr(accel, "provider_decision", lambda requested, hardware=None: {
        "requested": "cpu", "active": False, "providers": [accel.CPU_PROVIDER],
    })
    from avsync.engines import KokoroTts

    engine = KokoroTts(acceleration="cpu")
    engine._create_model(engine._files(), engine._decision())

    assert engine.last_decision["actual_providers"] == []
    assert engine._using_directml is False


def test_kokoro_directml_session_failure_falls_back_to_cpu(tmp_path, monkeypatch):
    _pack(tmp_path, monkeypatch)
    sessions = []
    attempts = []
    _install_fake_kokoro(monkeypatch, sessions)

    def inference_session(model_path, providers):
        attempts.append(list(providers))
        if accel.DIRECTML_PROVIDER in providers:
            raise RuntimeError("fake DirectML session failure")
        session = _FakeSession(model_path, providers)
        sessions.append(session)
        return session

    monkeypatch.setattr(sys.modules["onnxruntime"], "InferenceSession", inference_session)
    monkeypatch.setattr(accel, "provider_decision", _fake_directml_decision)
    messages = []
    from avsync.engines import KokoroTts

    engine = KokoroTts(acceleration="directml", log=messages.append)
    output = tmp_path / "session-fallback.wav"
    assert engine.synth("hello", "af_heart", 1.0, str(output)) > 0
    assert output.exists()
    assert attempts == [
        [accel.DIRECTML_PROVIDER, accel.CPU_PROVIDER],
        [accel.CPU_PROVIDER],
    ]
    assert [s.providers for s in sessions] == [[accel.CPU_PROVIDER]]
    assert any("retrying once on CPU" in message for message in messages)
    assert engine._using_directml is False
