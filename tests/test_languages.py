"""Offline language normalization and auto-detection tests."""

from types import SimpleNamespace

import numpy as np
import pytest

from avsync import pipeline as pipeline_module
from avsync.emotion import write_wav_pcm16
from avsync.engines import AsrSegment, FakeTranslator, normalize_lang
from avsync.pipeline import Pipeline
from avsync.segments import JobConfig


@pytest.mark.parametrize("value", ["cn", "CN", "cn-CN", "chi"])
def test_chinese_aliases_normalize_to_zh(value):
    assert normalize_lang(value) == "zh"


@pytest.mark.parametrize("source_lang", [None, ""])
def test_empty_source_language_uses_asr_detection(
    tmp_path, monkeypatch, source_lang
):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path / "appdata"))
    video = tmp_path / "input.mp4"
    video.write_bytes(b"")

    def fake_extract_audio(_video, out_wav, sample_rate, _channels, cancel=None):
        del cancel
        write_wav_pcm16(out_wav, np.zeros(sample_rate, dtype=np.float32), sample_rate)
        return out_wav

    class FakeAsr:
        def transcribe(self, _wav_path, cancel=None):
            del cancel
            return [AsrSegment(start=0.0, end=1.0, text="Hallo")], "de"

    monkeypatch.setattr(pipeline_module.media, "extract_audio", fake_extract_audio)
    monkeypatch.setattr(pipeline_module, "FakeAsr", FakeAsr)
    monkeypatch.setattr(
        Pipeline,
        "_make_translator",
        lambda self, cfg, detected: (FakeTranslator(), "fake translator", None),
    )
    pipeline = Pipeline(
        hardware=SimpleNamespace(ram_total_mb=8192, cpu_cores_logical=4)
    )

    job = pipeline.transcribe_phase(JobConfig(
        video_path=str(video),
        source_lang=source_lang,
        target_lang="de",
        demo_mode=True,
        diarization=False,
        emotion_hd=False,
    ))

    assert job.detected_lang == "de"
    assert [segment.source_lang for segment in job.segments] == ["de"]
