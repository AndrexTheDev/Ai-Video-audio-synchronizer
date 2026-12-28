"""Offline fallback checks for optional pipeline stages."""

from types import SimpleNamespace

import numpy as np

from avsync import pipeline as pipeline_module
from avsync.emotion import write_wav_pcm16
from avsync.engines import AsrSegment, FakeTranslator
from avsync.pipeline import Pipeline
from avsync.segments import JobConfig


def test_diarizer_constructor_failure_keeps_single_speaker_fallback(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path / "appdata"))
    video = tmp_path / "input.mp4"
    video.write_bytes(b"")

    def fake_extract_audio(_video, out_wav, sample_rate, _channels, cancel=None):
        del cancel
        write_wav_pcm16(out_wav, np.zeros(2 * sample_rate, dtype=np.float32), sample_rate)
        return out_wav

    class FakeAsr:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, _wav_path, language=None, cancel=None):
            del language, cancel
            return [
                AsrSegment(start=0.0, end=1.0, text="Hello"),
                AsrSegment(start=1.0, end=2.0, text="Goodbye"),
            ], "en"

    class FailingDiarizer:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("diarizer initialization failed")

    monkeypatch.setattr(pipeline_module.media, "extract_audio", fake_extract_audio)
    monkeypatch.setattr(pipeline_module, "FasterWhisperAsr", FakeAsr)
    monkeypatch.setattr(pipeline_module, "SherpaDiarizer", FailingDiarizer)
    monkeypatch.setattr(
        Pipeline,
        "_make_translator",
        lambda self, cfg, detected: (FakeTranslator(), "fake translator", None),
    )

    logs = []
    pipeline = Pipeline(
        log=logs.append,
        hardware=SimpleNamespace(ram_total_mb=8192, cpu_cores_logical=4),
    )
    job = pipeline.transcribe_phase(JobConfig(
        video_path=str(video),
        target_lang="de",
        diarization=True,
        emotion_hd=False,
    ))

    assert len(job.segments) == 2
    assert [segment.speaker_id for segment in job.segments] == [
        "SPEAKER_00", "SPEAKER_00",
    ]
    assert any(
        "diarizer initialization failed" in message
        and "continuing with one speaker" in message
        for message in logs
    )
