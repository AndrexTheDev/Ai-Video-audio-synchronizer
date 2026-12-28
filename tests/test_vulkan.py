"""Model-free tests for the experimental Vulkan/WebGPU Kokoro prototype.

These tests use fake ONNX Runtime/plugin objects.  They prove policy and
fallback behavior only; they do not claim Vulkan adapter or inference support.
"""

import json
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from avsync import __main__ as cli
from avsync import acceleration as accel
from avsync import config
from avsync.hardware import HardwareInfo
from avsync.segments import JobConfig, JobData


def _windows(monkeypatch):
    monkeypatch.setattr(accel.sys, "platform", "win32")
    monkeypatch.setattr(accel.sys, "version_info", (3, 12))


def _pack(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    directory = config.components_dir() / "kokoro"
    directory.mkdir(parents=True)
    (directory / "kokoro-v1.0.int8.onnx").write_bytes(b"fake-model")
    (directory / "voices-v1.0.bin").write_bytes(b"fake-voices")
    return directory


def _hardware(ram=16384, integrated=True):
    return HardwareInfo(ram_total_mb=ram, gpu_is_integrated=integrated)


def _vulkan_decision(requested, hardware=None):
    if requested == "vulkan":
        return {
            "requested": "vulkan",
            "active": True,
            "providers": [accel.VULKAN_PROVIDER, accel.CPU_PROVIDER],
        }
    return {
        "requested": requested,
        "active": False,
        "providers": [accel.CPU_PROVIDER],
    }


def test_vulkan_is_opt_in_and_roundtrips_through_jobs(tmp_path):
    assert config.Settings().acceleration == "cpu"
    assert config.Settings.from_dict({"acceleration": "vulkan"}).acceleration == "vulkan"
    assert config.Settings.from_dict({"acceleration": "unknown"}).acceleration == "cpu"
    assert config.Settings.from_dict({"vulkan_adapter": "2"}).vulkan_adapter == 2
    assert config.Settings.from_dict({"vulkan_adapter": -1}).vulkan_adapter == 0
    assert config.Settings.from_dict({"vulkan_adapter": "bad"}).vulkan_adapter == 0

    job = JobData(config=JobConfig(video_path="x.mp4", acceleration="vulkan", vulkan_adapter=2))
    job.save(tmp_path)
    loaded = JobData.load(tmp_path)
    assert loaded.config.acceleration == "vulkan"
    assert loaded.config.vulkan_adapter == 2
    assert JobConfig.from_dict({"video_path": "x", "acceleration": "bad"}).acceleration == "cpu"


def test_vulkan_status_requires_conservative_hardware_and_runtime(monkeypatch):
    _windows(monkeypatch)
    monkeypatch.setattr(accel, "_onnxruntime_version", lambda: "1.24.4")
    monkeypatch.setattr(accel, "_vulkan_runtime_installed", lambda: True)
    monkeypatch.setattr(accel, "_runtime_installed", lambda providers=None: False)
    device = SimpleNamespace(
        ep_name=accel.VULKAN_PROVIDER, ep_vendor="Microsoft",
        ep_metadata={"source": "fake"}, ep_options={},
        device=SimpleNamespace(
            type="GPU", vendor="Intel", vendor_id=32902, device_id=123,
            metadata={"DxgiAdapterNumber": "1"},
        ),
    )
    monkeypatch.setattr(accel, "_webgpu_device_probe", lambda: [device])

    status = accel.vulkan_status(_hardware(), "vulkan", runtime_version="1.24.4")
    assert status["active"] is True
    assert status["providers"] == [accel.VULKAN_PROVIDER, accel.CPU_PROVIDER]
    assert status["backend_requested"] == "Vulkan"
    assert status["validation"] == "hardware_required"
    assert status["device_count"] == 1
    assert status["adapter_mapping"] == "unverified"
    assert status["ep_devices"][0]["hardware"]["metadata"]["DxgiAdapterNumber"] == "1"
    json.dumps(status)  # native EP objects must never leak into API responses

    virtual = SimpleNamespace(device=SimpleNamespace(metadata={"is_virtual": "1"}))
    monkeypatch.setattr(accel, "_webgpu_device_probe", lambda: [virtual, device])
    filtered = accel.vulkan_status(_hardware(), "vulkan", runtime_version="1.24.4")
    assert filtered["device_count"] == 1
    assert filtered["ep_devices"][0]["index"] == 0

    # Ineligible hosts must not initialize a native plugin just to report CPU.
    def fail_probe():
        raise AssertionError("device probe must not run for an ineligible host")

    monkeypatch.setattr(accel, "_webgpu_device_probe", fail_probe)
    assert accel.vulkan_status(_hardware(ram=8192), "vulkan")["active"] is False
    assert accel.vulkan_status(_hardware(integrated=False), "vulkan")["active"] is False
    monkeypatch.setattr(accel.sys, "platform", "linux")
    assert accel.vulkan_status(_hardware(), "vulkan")["active"] is False


def test_vulkan_status_handles_missing_runtime_conflict_and_old_ort(monkeypatch):
    _windows(monkeypatch)
    monkeypatch.setattr(accel, "_runtime_installed", lambda providers=None: False)
    monkeypatch.setattr(accel, "_webgpu_device_probe", lambda: [object()])

    monkeypatch.setattr(accel, "_vulkan_runtime_installed", lambda: False)
    missing = accel.vulkan_status(_hardware(), "vulkan", runtime_version="1.24.4")
    assert missing["active"] is False
    assert "not installed" in missing["message"]

    monkeypatch.setattr(accel, "_vulkan_runtime_installed", lambda: True)
    monkeypatch.setattr(accel, "_runtime_installed", lambda providers=None: True)
    conflict = accel.vulkan_status(_hardware(), "vulkan", runtime_version="1.24.4")
    assert conflict["active"] is False
    assert conflict["runtime_conflict"] is True

    monkeypatch.setattr(accel, "_runtime_installed", lambda providers=None: False)
    old = accel.vulkan_status(_hardware(), "vulkan", runtime_version="1.24.3")
    assert old["active"] is False
    assert "1.24.4" in old["message"]


def test_cpu_decision_does_not_probe_vulkan(monkeypatch):
    def fail_probe():
        raise AssertionError("CPU mode must not initialize WebGPU")

    monkeypatch.setattr(accel, "_webgpu_device_probe", fail_probe)
    decision = accel.provider_decision("cpu")
    assert decision["providers"] == [accel.CPU_PROVIDER]


class _FakeSession:
    def __init__(self, providers):
        self.providers = list(providers)

    def get_providers(self):
        return list(self.providers)


class _FakeKokoroModel:
    def __init__(self, session):
        self.session = session

    def create(self, text, voice=None, speed=1.0, lang=None, **kwargs):
        if accel.VULKAN_PROVIDER in self.session.providers:
            raise RuntimeError("fake Vulkan inference failure")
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
        session = _FakeSession(providers)
        sessions.append(session)
        return session

    ort_module.InferenceSession = inference_session
    monkeypatch.setitem(sys.modules, "kokoro_onnx", kokoro_module)
    monkeypatch.setitem(sys.modules, "onnxruntime", ort_module)


def test_vulkan_inference_failure_retries_once_on_cpu(tmp_path, monkeypatch):
    _pack(tmp_path, monkeypatch)
    sessions = []
    _install_fake_kokoro(monkeypatch, sessions)
    monkeypatch.setattr(accel, "provider_decision", _vulkan_decision)

    def vulkan_session(model_path, adapter_index=0):
        assert adapter_index == 2
        session = _FakeSession([accel.VULKAN_PROVIDER, accel.CPU_PROVIDER])
        sessions.append(session)
        return session

    monkeypatch.setattr(accel, "create_vulkan_session", vulkan_session)
    messages = []
    from avsync.engines import KokoroTts

    engine = KokoroTts(acceleration="vulkan", vulkan_adapter=2, log=messages.append)
    output = tmp_path / "vulkan-fallback.wav"
    assert engine.synth("hello", "af_heart", 1.0, str(output)) > 0
    assert output.exists()
    assert [session.providers for session in sessions] == [
        [accel.VULKAN_PROVIDER, accel.CPU_PROVIDER],
        [accel.CPU_PROVIDER],
    ]
    assert any("Vulkan/WebGPU inference failed" in message for message in messages)
    assert engine._using_vulkan is False
    assert engine.last_decision["requested"] == "vulkan"
    assert engine.last_decision["fallback_from"] == "vulkan"
    assert engine.last_decision["vulkan_adapter"] == 2


def test_vulkan_session_failure_retries_once_on_cpu(tmp_path, monkeypatch):
    _pack(tmp_path, monkeypatch)
    sessions = []
    _install_fake_kokoro(monkeypatch, sessions)
    monkeypatch.setattr(accel, "provider_decision", _vulkan_decision)

    def fail_vulkan_session(model_path, adapter_index=0):
        raise RuntimeError("fake Vulkan session failure")

    monkeypatch.setattr(accel, "create_vulkan_session", fail_vulkan_session)
    messages = []
    from avsync.engines import KokoroTts

    engine = KokoroTts(acceleration="vulkan", log=messages.append)
    assert engine.synth("hello", "af_heart", 1.0, str(tmp_path / "out.wav")) > 0
    assert [session.providers for session in sessions] == [[accel.CPU_PROVIDER]]
    assert any("Vulkan/WebGPU could not load Kokoro" in message for message in messages)
    assert engine._using_vulkan is False


def test_vulkan_unavailable_uses_explicit_recorded_cpu_fallback(tmp_path, monkeypatch):
    _pack(tmp_path, monkeypatch)
    sessions = []
    _install_fake_kokoro(monkeypatch, sessions)
    monkeypatch.setattr(accel, "provider_decision", lambda requested, hardware=None: {
        "requested": "vulkan", "active": False, "providers": [accel.CPU_PROVIDER],
        "message": "fake unavailable runtime",
    })
    messages = []
    from avsync.engines import KokoroTts

    engine = KokoroTts(acceleration="vulkan", log=messages.append)
    assert engine.synth("hello", "af_heart", 1.0, str(tmp_path / "out.wav")) > 0
    assert [session.providers for session in sessions] == [[accel.CPU_PROVIDER]]
    assert any("explicit CPU fallback" in message for message in messages)
    assert engine.last_decision["requested"] == "vulkan"
    assert engine.last_decision["fallback_from"] == "vulkan"
    assert engine.last_decision["active"] is False


def test_vulkan_session_without_webgpu_is_not_accepted(tmp_path, monkeypatch):
    _pack(tmp_path, monkeypatch)
    sessions = []
    _install_fake_kokoro(monkeypatch, sessions)
    monkeypatch.setattr(accel, "provider_decision", _vulkan_decision)

    def wrong_provider(model_path, adapter_index=0):
        session = _FakeSession([accel.CPU_PROVIDER])
        sessions.append(session)
        return session

    monkeypatch.setattr(accel, "create_vulkan_session", wrong_provider)
    from avsync.engines import KokoroTts

    engine = KokoroTts(acceleration="vulkan")
    assert engine.synth("hello", "af_heart", 1.0, str(tmp_path / "out.wav")) > 0
    assert [session.providers for session in sessions] == [
        [accel.CPU_PROVIDER], [accel.CPU_PROVIDER],
    ]
    assert engine._using_vulkan is False


def test_vulkan_provider_verification_preserves_cause(tmp_path, monkeypatch):
    _pack(tmp_path, monkeypatch)
    _install_fake_kokoro(monkeypatch, [])

    class BrokenSession:
        def get_providers(self):
            raise ValueError("provider metadata unavailable")

    monkeypatch.setattr(
        accel, "create_vulkan_session",
        lambda *args, **kwargs: BrokenSession(),
    )
    monkeypatch.setattr(accel, "provider_decision", _vulkan_decision)
    from avsync.engines import KokoroTts

    engine = KokoroTts(acceleration="vulkan")
    with pytest.raises(RuntimeError, match="Could not verify") as exc_info:
        engine._create_model(engine._files(), engine._decision())

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert str(exc_info.value.__cause__) == "provider metadata unavailable"


def test_create_vulkan_session_requests_vulkan_and_one_physical_adapter(monkeypatch):
    events = {}
    device = SimpleNamespace(ep_name=accel.VULKAN_PROVIDER)
    other = SimpleNamespace(ep_name="OtherExecutionProvider")

    class Options:
        def add_provider_for_devices(self, devices, options):
            events["devices"] = devices
            events["options"] = options

        def add_session_config_entry(self, key, value):
            events["config"] = (key, value)

    class Session:
        def get_providers(self):
            return [accel.VULKAN_PROVIDER, accel.CPU_PROVIDER]

        def get_provider_options(self):
            return {accel.VULKAN_PROVIDER: {
                "dawnBackendType": "Vulkan", "adapterIndex": "2",
            }}

    ort = types.ModuleType("onnxruntime")
    ort.register_execution_provider_library = lambda name, path: events.update(registration=(name, path))
    ort.get_ep_devices = lambda: [other, device]
    ort.SessionOptions = Options

    def inference_session(model_path, sess_options, enable_fallback=True):
        events["session"] = (model_path, sess_options, enable_fallback)
        return Session()

    ort.InferenceSession = inference_session
    webgpu = types.ModuleType("onnxruntime_ep_webgpu")
    webgpu.get_library_path = lambda: "plugin.dll"
    webgpu.get_ep_name = lambda: accel.VULKAN_PROVIDER
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", webgpu)
    monkeypatch.setattr(accel, "_WEBGPU_REGISTERED", False)

    accel.create_vulkan_session("model.onnx", adapter_index=2)
    assert events["registration"] == ("avsync_webgpu", "plugin.dll")
    assert events["devices"] == [device]
    assert events["options"] == {
        "dawnBackendType": "Vulkan",
        "adapterIndex": "2",
    }
    assert events["config"] == ("session.disable_cpu_ep_fallback", "1")
    assert events["session"][2] is False


@pytest.mark.parametrize("backend", ["D3D12", None])
def test_create_vulkan_session_rejects_unverified_backend(monkeypatch, backend):
    device = SimpleNamespace(
        ep_name=accel.VULKAN_PROVIDER,
        device=SimpleNamespace(metadata={}),
    )
    monkeypatch.setattr(accel, "_webgpu_device_probe", lambda: [device])

    class Options:
        def add_session_config_entry(self, key, value):
            pass

        def add_provider_for_devices(self, devices, options):
            pass

    class Session:
        def get_providers(self):
            return [accel.VULKAN_PROVIDER]

        def get_provider_options(self):
            options = {"adapterIndex": "0"}
            if backend is not None:
                options["dawnBackendType"] = backend
            return {accel.VULKAN_PROVIDER: options}

    ort = types.ModuleType("onnxruntime")
    ort.SessionOptions = Options
    ort.InferenceSession = lambda *args, **kwargs: Session()
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)

    with pytest.raises(RuntimeError, match="Vulkan|backend"):
        accel.create_vulkan_session("model.onnx")


def test_create_vulkan_session_skips_virtual_devices(monkeypatch):
    virtual = SimpleNamespace(
        ep_name=accel.VULKAN_PROVIDER,
        device=SimpleNamespace(metadata={"is_virtual": "1"}),
    )
    physical = SimpleNamespace(
        ep_name=accel.VULKAN_PROVIDER,
        device=SimpleNamespace(metadata={}),
    )
    monkeypatch.setattr(accel, "_webgpu_device_probe", lambda: [virtual, physical])
    assert accel._physical_vulkan_devices([virtual, physical]) == [physical]


@pytest.mark.parametrize("value", [-1, 1.5, True, "bad"])
def test_invalid_adapter_indices_are_rejected(value):
    with pytest.raises(ValueError, match="non-negative integer"):
        accel.validate_vulkan_adapter(value)
    with pytest.raises(ValueError, match="non-negative integer"):
        accel.create_vulkan_session("model.onnx", adapter_index=value)


def test_cli_rejects_negative_vulkan_adapter(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--vulkan-adapter", "-1"])
    assert exc.value.code == 2
    assert "non-negative" in capsys.readouterr().err


def test_api_rejects_invalid_adapter_without_saving(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    from avsync.api import Api

    api = Api(demo_mode=True)
    result = api.save_settings({"vulkan_adapter": -1})
    assert result["ok"] is False
    assert api.settings.vulkan_adapter == 0

    # A valid field earlier in the patch must not leak into the live settings
    # when a later field fails validation.
    result = api.save_settings({"acceleration": "vulkan", "vulkan_adapter": -1})
    assert result["ok"] is False
    assert api.settings.acceleration == "cpu"
    assert api.settings.vulkan_adapter == 0
    assert config.load_settings().acceleration == "cpu"


def test_cli_config_propagates_vulkan_adapter():
    args = SimpleNamespace(
        target="de", source="auto", profile="balanced", background="voice_only",
        acceleration="vulkan", vulkan_adapter=3,
    )
    cfg = cli._cli_cfg(args, False, config.Settings(), "x.mp4")
    assert cfg.acceleration == "vulkan"
    assert cfg.vulkan_adapter == 3


def test_cli_check_accepts_vulkan(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    monkeypatch.setattr(
        accel, "acceleration_status",
        lambda hardware, requested: {"requested": requested, "providers": ["CPUExecutionProvider"]},
    )
    assert cli.main(["--check", "--acceleration", "vulkan"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["acceleration"]["requested"] == "vulkan"
