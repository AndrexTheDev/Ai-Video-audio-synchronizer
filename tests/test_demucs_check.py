"""Demucs engine hardening and the --demucs-check headless proof.

The fake demucs_onnx module mirrors the real 0.3.x API: separate() returns
(channel-first) float32 stems at the input's native rate, and prewarm()
seeds huggingface_hub's cache layout.  The tests use real WAV files but do
not download the ~320 MB model.
"""

import json
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from avsync import __main__ as cli
from avsync.emotion import read_wav_pcm16
from avsync.engines import DemucsSeparator, _write_wav_stereo


class _FakeDemucsOnnx(types.ModuleType):
    def __init__(self):
        super().__init__("demucs_onnx")
        self.calls = []

    def separate(self, input_path, model="htdemucs_ft", stems=None,
                 cache_dir=None, progress=True, **kwargs):
        self.calls.append({
            "kind": "separate", "model": model, "stems": stems,
            "cache_dir": str(cache_dir), "progress": progress,
            "providers": kwargs.get("providers"),
        })
        samples, sample_rate = read_wav_pcm16(str(input_path))
        mono = samples.astype(np.float32) / 32768.0
        stereo = np.stack([mono, mono])
        # A deterministic music stem: drums + bass + other = 0.8 * input.
        return {
            "drums": 0.1 * stereo,
            "bass": 0.5 * stereo,
            "other": 0.2 * stereo,
            "vocals": 0.5 * stereo,
        }

    def prewarm(self, models, cache_dir=None, **kwargs):
        self.calls.append({
            "kind": "prewarm", "models": list(models),
            "cache_dir": str(cache_dir),
            "providers": kwargs.get("providers"),
        })
        snapshot = (Path(cache_dir) / "models--StemSplitio--htdemucs-onnx"
                    / "snapshots" / "abc123")
        snapshot.mkdir(parents=True, exist_ok=True)
        model = snapshot / "htdemucs.onnx"
        model.write_bytes(b"fake-model")
        return {"htdemucs": model}


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    fake = _FakeDemucsOnnx()
    monkeypatch.setitem(sys.modules, "demucs_onnx", fake)
    return tmp_path, fake


def _seed_model(home_dir: Path):
    snapshot = (home_dir / "components" / "demucs"
                / "models--StemSplitio--htdemucs-onnx" / "snapshots" / "abc123")
    snapshot.mkdir(parents=True)
    (snapshot / "htdemucs.onnx").write_bytes(b"fake-model")


def _write_mix(path: Path, sample_rate=48000, seconds=1.0):
    t = np.arange(int(sample_rate * seconds), dtype=np.float32) / sample_rate
    mono = (0.25 * np.sin(2 * np.pi * 110 * t)).astype(np.float32)
    _write_wav_stereo(str(path), np.stack([mono, mono]), sample_rate)
    return mono


def test_separator_uses_real_api_and_preserves_native_rate(home, tmp_path):
    home_dir, fake = home
    _seed_model(home_dir)
    source = tmp_path / "input-48k.wav"
    original = _write_mix(source)
    output = tmp_path / "music.wav"

    assert DemucsSeparator().separate_to_music(str(source), str(output)) == str(output)
    call = fake.calls[0]
    assert call["kind"] == "separate"
    assert call["model"] == "htdemucs"
    assert call["stems"] == ["drums", "bass", "other"]
    assert Path(call["cache_dir"]) == home_dir / "components" / "demucs"
    assert call["providers"] == "cpu"

    with wave.open(str(output), "rb") as wf:
        assert wf.getframerate() == 48000
        assert wf.getnchannels() == 2
        assert wf.getnframes() == len(original)
    samples, _ = read_wav_pcm16(str(output))
    actual = samples.astype(np.float32) / 32768.0
    assert np.allclose(actual[:1000], 0.8 * original[:1000], atol=0.02)


def test_flat_legacy_model_is_not_mistaken_for_hf_cache(home, tmp_path):
    home_dir, _fake = home
    flat = home_dir / "components" / "demucs" / "htdemucs.onnx"
    flat.parent.mkdir(parents=True)
    flat.write_bytes(b"old-flat-model")
    separator = DemucsSeparator()
    assert not separator.available()
    source = tmp_path / "input.wav"
    _write_mix(source)
    with pytest.raises(RuntimeError, match="not downloaded"):
        separator.separate_to_music(str(source), str(tmp_path / "out.wav"))


def test_demucs_check_cli_passes_at_48khz(home):
    home_dir, fake = home
    _seed_model(home_dir)
    assert cli.main(["--demucs-check"]) == 0
    report = json.loads((home_dir / "demucs-check.json").read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["input_sample_rate"] == 48000
    assert report["sample_rate"] == 48000
    assert report["channels"] == 2
    assert abs(report["duration_out_s"] - 2.0) <= 0.25
    assert report["rms"] > 0.0001
    assert (home_dir / "demucs-check-out.wav").exists()
    assert fake.calls[0]["model"] == "htdemucs"


def test_demucs_check_without_model_fails_cleanly(home):
    home_dir, _fake = home
    assert cli.main(["--demucs-check"]) == 1
    report = json.loads((home_dir / "demucs-check.json").read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert "not downloaded" in report["error"]


def test_catalog_install_status_and_delete_use_hf_cache(home):
    from avsync.catalog import (
        DownloadContext,
        DownloadManager,
        component_by_id,
        component_status,
    )

    home_dir, fake = home
    ctx = DownloadContext(target_lang="de", profile="balanced", whisper_model="small")
    component = component_by_id("demucs-pack", ctx)
    assert component is not None and component.spec_kind == "demucs"
    assert component_status(component, ctx)["installed"] is False

    manager = DownloadManager()
    installed_path = manager.install(component, ctx)
    assert Path(installed_path) == home_dir / "components" / "demucs"
    assert fake.calls == [{
        "kind": "prewarm", "models": ["htdemucs"],
        "cache_dir": str(home_dir / "components" / "demucs"),
        "providers": "cpu",
    }]
    assert component_status(component, ctx)["installed"] is True

    manager.delete(component)
    assert not (home_dir / "components" / "demucs").exists()
    assert component_status(component, ctx)["installed"] is False


def test_missing_runtime_has_actionable_error(home, tmp_path, monkeypatch):
    home_dir, _fake = home
    _seed_model(home_dir)
    monkeypatch.setitem(sys.modules, "demucs_onnx", None)
    source = tmp_path / "input.wav"
    _write_mix(source)
    with pytest.raises(RuntimeError, match="demucs-onnx"):
        DemucsSeparator().separate_to_music(str(source), str(tmp_path / "out.wav"))
