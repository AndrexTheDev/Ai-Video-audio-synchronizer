"""Time-fit logic tests with fake synthesizers (no audio/models needed)."""

from pathlib import Path

from avsync.timefit import TimeFitter


class FakeSynth:
    def __init__(self, base_duration: float):
        self.base = base_duration
        self.calls: list[tuple[float, float]] = []
        self.last_dur = 0.0

    def __call__(self, text, speed, out_path):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(b"x" * 16)
        self.last_dur = self.base / max(speed, 0.1)
        self.calls.append((speed, self.last_dur))
        return self.last_dur

    def stretch(self, src, factor, out_path):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(b"y" * 16)
        return self.last_dur / factor


def fit(tmp_path, base, slot, pause, emotion_speed=1.0):
    synth = FakeSynth(base)
    fitter = TimeFitter()
    return fitter.fit(
        slot_duration=slot, pause_after=pause, text="x" * 40,
        emotion_speed=emotion_speed, synth=synth, stretch=synth.stretch,
        prefix=str(tmp_path / "seg"),
    ), synth


def test_fits_immediately(tmp_path):
    result, synth = fit(tmp_path, base=4.0, slot=4.0, pause=0.5)
    assert result.overflow_s == 0.0
    assert result.attempts == 1
    assert Path(result.path).exists()


def test_speeds_up_then_stretches_to_fit(tmp_path):
    result, synth = fit(tmp_path, base=6.0, slot=4.0, pause=0.2)
    assert result.speed_used == 1.30
    assert result.stretch_factor > 1.0
    assert result.overflow_s < 0.05
    assert len(synth.calls) >= 3


def test_unfittable_line_reports_overflow(tmp_path):
    result, _ = fit(tmp_path, base=20.0, slot=2.0, pause=0.0)
    assert result.overflow_s > 5.0
    assert any("longer than its slot" in n for n in result.notes)


def test_slows_down_to_fill_room(tmp_path):
    result, synth = fit(tmp_path, base=3.0, slot=4.5, pause=0.3, emotion_speed=0.95)
    assert result.attempts == 2
    assert result.speed_used < 0.95
    assert result.duration > 3.0 / 0.95  # slower => longer audio filled the pause


def test_emotion_speed_is_starting_point(tmp_path):
    result, synth = fit(tmp_path, base=3.6, slot=3.6, pause=0.1, emotion_speed=1.08)
    assert synth.calls[0][0] == 1.08
    assert result.overflow_s == 0.0
