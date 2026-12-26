"""v0.2 tests: presets, learned speaking rates, studio clone pack glue."""

from pathlib import Path

import pytest

from avsync import catalog
from avsync.config import Settings
from avsync.engines import TtsRouter, char_budget
from avsync.pipeline import aggregate_calibration, pick_reference_segment
from avsync.presets import apply_preset, get_preset, preset_list
from avsync.segments import Segment
from avsync.timefit import TimeFitter


def test_preset_list_and_shapes():
    ids = [p["id"] for p in preset_list()]
    assert ids == ["standard", "youtube", "lecture", "film", "podcast"]
    film = get_preset("film")
    assert film["values"]["background_mode"] == "music"
    assert film["values"]["loudness_lufs"] == -23.0
    assert get_preset("does-not-exist") is None


def test_apply_preset_sets_settings_fields():
    s = Settings()
    apply_preset(s, "youtube")
    assert s.preset == "youtube"
    assert s.loudness_lufs == -14.0
    assert s.background_mode == "voice_only"
    s2 = apply_preset(Settings(), "podcast")
    assert s2.embed_subtitles is False
    with pytest.raises(ValueError):
        apply_preset(Settings(), "nope")


def test_settings_calibration_roundtrip():
    s = Settings(calibrated_cps={"de_DE-thorsten-medium|de": 12.8})
    restored = Settings.from_dict(s.to_dict())
    assert restored.calibrated_cps == {"de_DE-thorsten-medium|de": 12.8}
    assert restored.preset == "standard"


def test_aggregate_calibration_math():
    rows = [
        ("voiceA|de", 100, 5.0, 1.25),   # adjusted secs = 6.25 -> 16 cps
        ("voiceA|de", 50, 2.5, 1.25),    # adjusted secs = 3.125 -> cumulative 150/9.375 = 16
        ("voiceB|de", 10, 1.0, 1.0),     # <20 chars -> ignored
    ]
    out = aggregate_calibration(rows)
    assert out == {"voiceA|de": 16.0}


def test_aggregate_calibration_clamps():
    out = aggregate_calibration([("v|en", 1000, 1.0, 1.0)])
    assert out["v|en"] == 30.0  # clamped to sane maximum
    out2 = aggregate_calibration([("v|en", 100, 100.0, 1.0)])
    assert out2["v|en"] == 4.0  # clamped to sane minimum


def test_char_budget_uses_calibrated_rate():
    default = char_budget(4.0, "de", 1.0)
    learned_fast = char_budget(4.0, "de", 1.0, base_cps=20.0)
    learned_slow = char_budget(4.0, "de", 1.0, base_cps=8.0)
    assert learned_fast > default > learned_slow


def test_pick_reference_segment_longest():
    segs = [
        Segment(id=1, start=0, end=2, speaker_id="SPEAKER_00"),
        Segment(id=2, start=3, end=9, speaker_id="SPEAKER_00"),
        Segment(id=3, start=10, end=20, speaker_id="SPEAKER_01"),
    ]
    ref = pick_reference_segment(segs, "SPEAKER_00")
    assert ref.id == 2
    assert pick_reference_segment(segs, "SPEAKER_99") is None


def test_chatterbox_pack_catalog_entry():
    ctx = catalog.DownloadContext(target_lang="de")
    comp = catalog.component_by_id("chatterbox-pack", ctx)
    assert comp is not None
    assert comp.spec_kind == "pip_install"
    assert comp.pip_package == "chatterbox-tts"
    assert not comp.default_selected and not comp.locked
    assert "GPU" in comp.hint
    assert comp.size_mb >= 4000  # honest about PyTorch + weights


def test_router_clone_requires_reference_and_pack(tmp_path):
    router = TtsRouter()
    with pytest.raises(RuntimeError) as exc:
        router.synth("Hello world", "clone:SPEAKER_00", 1.0, str(tmp_path / "x.wav"),
                     reference_wav=None)
    msg = str(exc.value).lower()
    assert "reference" in msg or "clone" in msg or "chatterbox" in msg


class _FakeSynth:
    def __init__(self, base):
        self.base = base
        self.last = 0.0

    def __call__(self, text, speed, out):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(b"x")
        self.last = self.base / speed
        return self.last

    def stretch(self, src, factor, out):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(b"y")
        return self.last / factor


def test_timefit_reports_synthesized_duration(tmp_path):
    synth = _FakeSynth(6.0)
    result = TimeFitter().fit(
        slot_duration=4.0, pause_after=0.2, text="x" * 40, emotion_speed=1.0,
        synth=synth, stretch=synth.stretch, prefix=str(tmp_path / "s"),
    )
    # Last synth ran at 1.30x -> synthesized 6/1.3s, then stretched shorter.
    assert result.speed_used == 1.30
    assert result.synthesized_duration == pytest.approx(6.0 / 1.3, rel=1e-6)
    assert result.duration < result.synthesized_duration
    assert result.overflow_s < 0.05
