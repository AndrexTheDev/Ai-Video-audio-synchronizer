"""End-to-end pipeline test with fake engines (no AI model downloads).

Uses real FFmpeg (system or imageio-ffmpeg in dev/CI) to build a tiny
synthetic video, then runs transcribe -> emotion -> translate -> render.
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("AVSYNC_ALLOW_IMAGEIO_FFMPEG", "1")

from avsync import media  # noqa: E402
from avsync.emotion import EMOTION_LABELS, write_wav_pcm16  # noqa: E402
from avsync.engines import FakeAsr  # noqa: E402
from avsync.segments import JobConfig, JobData, Segment, SpeakerInfo  # noqa: E402

SR = 44100
BURSTS = [  # (start, dur, f0, amp, sweep)
    (0.7, 3.0, 190, 0.55, 120),
    (4.6, 3.4, 150, 0.38, 30),
    (8.8, 2.6, 260, 0.60, 240),
]


def _bursts_wav(path: Path) -> None:
    total = 13.0
    audio = np.zeros(int(total * SR), dtype=np.float32)
    for start, dur, f0, amp, sweep in BURSTS:
        n = int(dur * SR)
        t = np.arange(n) / SR
        freq = f0 + sweep * np.sin(2 * np.pi * 0.6 * t)
        phase = 2 * np.pi * np.cumsum(freq) / SR
        sig = np.sin(phase) + 0.4 * np.sin(2 * phase)
        env = np.clip(0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t), 0.08, 1.0)
        a = int(start * SR)
        audio[a:a + n] += (sig * env * amp * 0.35).astype(np.float32)
    write_wav_pcm16(str(path), audio, SR)


def test_fake_asr_energy_segmentation(tmp_path):
    wav = tmp_path / "bursts.wav"
    _bursts_wav(wav)
    ffmpeg = media.find_ffmpeg()
    if ffmpeg:
        wav16 = tmp_path / "bursts16.wav"
        media.extract_audio(str(wav), str(wav16), 16000, 1)
        wav = wav16
    segments, lang = FakeAsr().transcribe(str(wav))
    assert lang == "en"
    assert len(segments) >= 2
    assert all(s.text for s in segments)
    assert all(s.end > s.start for s in segments)


def test_job_json_roundtrip(tmp_path):
    job = JobData(
        config=JobConfig(video_path="x.mp4", target_lang="de"),
        segments=[Segment(id=1, start=0.5, end=2.5, source_text="Hello", target_text="Hallo")],
        speakers=[SpeakerInfo(id="SPEAKER_00", voice_id="demo-male")],
        workdir=str(tmp_path),
    )
    job.save(tmp_path)
    loaded = JobData.load(tmp_path)
    assert loaded.segments[0].target_text == "Hallo"
    assert loaded.speakers[0].voice_id == "demo-male"
    assert loaded.config.target_lang == "de"


def test_job_load_uses_actual_project_folder(tmp_path):
    job_dir = tmp_path / "jobs" / "moved-project"
    job_dir.mkdir(parents=True)
    (job_dir / "job.json").write_text(json.dumps({
        "config": {"video_path": "x.mp4"},
        "workdir": "/old/location",
    }), encoding="utf-8")

    loaded = JobData.load(job_dir)

    assert loaded.workdir == str(job_dir)


def test_pipeline_voice_marking_failure_is_not_silently_ignored(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    from avsync import catalog, config
    from avsync.pipeline import Pipeline

    voice_id = "de_DE-thorsten-medium"
    ctx = catalog.DownloadContext(target_lang="de", profile="balanced")
    comp = catalog.component_by_id(f"voice-{voice_id}", ctx)
    assert comp is not None
    job = JobData(
        config=JobConfig(video_path="input.mp4", target_lang="de"),
        speakers=[SpeakerInfo(id="SPEAKER_00", voice_id=voice_id)],
        workdir=str(tmp_path),
    )
    monkeypatch.setattr(
        catalog, "component_status", lambda component, context: {"installed": False}
    )

    class FakeManager:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def install(self, component, context):
            del component, context
            return "installed-path"

    monkeypatch.setattr(catalog, "DownloadManager", FakeManager)

    def fail_mark(component_id, path=""):
        del component_id, path
        raise OSError("disk full")

    monkeypatch.setattr(config, "mark_component_installed", fail_mark)

    with pytest.raises(OSError, match="disk full"):
        Pipeline()._ensure_voices(job)


@pytest.mark.skipif(media.find_ffmpeg() is None, reason="ffmpeg not available")
def test_pipeline_end_to_end_demo(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path / "appdata"))
    monkeypatch.setenv("AVSYNC_ALLOW_IMAGEIO_FFMPEG", "1")
    ffmpeg = media.find_ffmpeg()
    monkeypatch.setenv("AVSYNC_FFMPEG", str(ffmpeg))

    wav = tmp_path / "bursts.wav"
    _bursts_wav(wav)
    video = tmp_path / "sample.mp4"
    subprocess.run([
        str(ffmpeg), "-y",
        "-f", "lavfi", "-i", "testsrc=duration=13:size=320x180:rate=12",
        "-i", str(wav), "-shortest", "-c:v", "mpeg4", "-c:a", "aac", str(video),
    ], check=True, capture_output=True)

    from avsync.pipeline import Pipeline

    events: list[tuple[str, float, str]] = []
    pipeline = Pipeline(
        progress=lambda s, f, m: events.append((s, f, m)),
        log=lambda m: None,
    )
    cfg = JobConfig(
        video_path=str(video), target_lang="de", profile="balanced",
        background_mode="voice_only", embed_subtitles=True,
        translator="argos", emotion_hd=False, diarization=True,
        demo_mode=True,
    )
    job = pipeline.transcribe_phase(cfg)
    assert len(job.segments) >= 2
    assert all(s.emotion.label in EMOTION_LABELS for s in job.segments)
    assert all(s.target_text.strip() for s in job.segments)
    arousals = [s.emotion.arousal for s in job.segments]
    labels = {s.emotion.label for s in job.segments}
    assert len(labels) >= 2 or (max(arousals) - min(arousals)) > 0.18
    assert any(stage == "emotion" for stage, _, _ in events)

    out = pipeline.render_phase(job)
    assert Path(out).exists() and Path(out).stat().st_size > 10_000
    assert media.probe_duration(out) > 5.0
    assert Path(str(Path(out).with_suffix(".srt"))).exists()


def test_api_demo_project(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path / "appdata"))
    monkeypatch.setenv("AVSYNC_ALLOW_IMAGEIO_FFMPEG", "1")
    ffmpeg = media.find_ffmpeg()
    if ffmpeg:
        monkeypatch.setenv("AVSYNC_FFMPEG", str(ffmpeg))

    from avsync.api import Api

    api = Api(demo_mode=True)
    boot = api.get_bootstrap()
    assert boot["ok"] and boot["demo_mode"]
    assert boot["hardware"]["cpu_cores_logical"] >= 1

    res = api.load_demo_project()
    assert res["ok"] and res["job"] is not None
    assert len(res["job"]["segments"]) == 8
    assert len(res["job"]["speakers"]) == 2

    seg_id = res["job"]["segments"][0]["id"]
    upd = api.update_segment(seg_id, {"target_text": "Geändert!"})
    assert upd["ok"] and upd["segment"]["target_text"] == "Geändert!"
    assert upd["segment"]["dirty"] is True

    voices = api.set_speaker_voice("SPEAKER_00", "demo-female")
    assert voices["ok"]
