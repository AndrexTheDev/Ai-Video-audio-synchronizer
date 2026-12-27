"""Time-fitting: make every synthesized line fit its original time slot.

Strategy per segment (slot = [start, end] of the original speech):

1. Synthesize at the emotion-driven speed (see emotion.delivery_for).
2. If it fits (slot + slight borrow from the following pause), accept —
   optionally re-synthesize a touch slower if there's lots of empty room
   and the emotion is not a fast one (fills pauses naturally).
3. If too long: raise TTS speed stepwise (max 1.30×) and re-synthesize.
4. Still too long: pitch-preserving stretch via FFmpeg `atempo` (max 1.20×).
5. Anything beyond that is reported as overflow so the review screen can
   warn *before* rendering; the audio is still placed (it borrows from the
   following silence or slightly overlaps, which the mix tolerates).

The synthesizer and stretcher are injected callables, so this logic is fully
unit-testable without any AI models or FFmpeg.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

SynthFn = Callable[[str, float, str], float]        # (text, speed, out_path) -> duration
StretchFn = Callable[[str, float, str], float]      # (src, factor, out_path) -> duration

MAX_TTS_SPEED = 1.30
MAX_STRETCH = 1.20
MAX_BORROW_S = 0.35


@dataclass
class FitResult:
    path: str
    duration: float
    speed_used: float
    # Duration of the chosen synthesis *before* any atempo stretch, at
    # `speed_used`. Used to learn each voice's natural chars/sec.
    synthesized_duration: float = 0.0
    stretch_factor: float = 1.0
    overflow_s: float = 0.0
    borrowed_s: float = 0.0
    attempts: int = 1
    notes: list = field(default_factory=list)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class TimeFitter:
    def fit(
        self,
        *,
        slot_duration: float,
        pause_after: float,
        text: str,
        emotion_speed: float,
        synth: SynthFn,
        stretch: StretchFn,
        prefix: str,
    ) -> FitResult:
        borrow = min(max(pause_after, 0.0), MAX_BORROW_S)
        available_end = slot_duration + borrow
        speed = _clamp(float(emotion_speed), 0.85, 1.15)
        notes: list[str] = []
        attempts = 0

        path = f"{prefix}_a{attempts}.wav"
        duration = synth(text, speed, path)
        attempts += 1

        if slot_duration > 0 and duration > available_end:
            # Too long — raise speed stepwise.
            while duration > available_end and attempts < 4 and speed < MAX_TTS_SPEED:
                speed = min(MAX_TTS_SPEED, speed * 1.08 + 0.02)
                path = f"{prefix}_a{attempts}.wav"
                duration = synth(text, speed, path)
                attempts += 1
                notes.append(f"sped up to {speed:.2f}× to fit the slot")
        elif slot_duration >= 1.2 and duration < slot_duration * 0.82 and speed <= 1.0:
            # Lots of room and a calm-ish delivery — try a touch slower so
            # the line doesn't leave an unnatural hole.
            slower = max(0.80, speed * 0.93)
            alt_path = f"{prefix}_a{attempts}.wav"
            alt_duration = synth(text, slower, alt_path)
            attempts += 1
            if alt_duration <= available_end:
                path, duration, speed = alt_path, alt_duration, slower
                notes.append("slowed slightly to fill the pause naturally")

        synthesized_duration = float(duration)
        stretch_factor = 1.0
        if slot_duration > 0 and duration > available_end and available_end > 0:
            stretch_factor = min(MAX_STRETCH, duration / available_end)
            if stretch_factor > 1.02:
                stretched = f"{prefix}_s.wav"
                duration = stretch(path, stretch_factor, stretched)
                path = stretched
                notes.append(f"stretched {stretch_factor:.2f}× (atempo) to fit the slot")

        overflow = max(0.0, duration - available_end) if slot_duration > 0 else 0.0
        borrowed = max(0.0, duration - slot_duration) if duration > slot_duration else 0.0
        if overflow > 0.05:
            notes.append(
                f"line is {overflow:.1f}s longer than its slot — "
                "consider shortening it in the review screen"
            )

        return FitResult(
            path=path,
            duration=float(duration),
            speed_used=float(speed),
            synthesized_duration=float(synthesized_duration),
            stretch_factor=float(stretch_factor),
            overflow_s=float(overflow),
            borrowed_s=float(borrowed),
            attempts=attempts,
            notes=notes,
        )
