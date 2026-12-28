"""Offline speaker-assignment tests (no diarization model required)."""

from avsync.engines import AsrSegment, assign_speakers_to_segments


def test_speaker_votes_use_word_overlap_and_reset_per_segment():
    diar = [(0.0, 1.0, 0), (1.0, 2.0, 1), (2.0, 3.0, 0)]
    segments = [
        AsrSegment(0.0, 1.0, "first", words=[{"start": 0.1, "end": 0.9}]),
        AsrSegment(1.0, 2.0, "second"),
        AsrSegment(2.0, 3.0, "third", words=[{"start": 2.1, "end": 2.9}]),
    ]

    assert assign_speakers_to_segments(diar, segments) == [
        "SPEAKER_00", "SPEAKER_01", "SPEAKER_00",
    ]

    # Segment-level votes use the full overlap and do not leak from prior items.
    assert assign_speakers_to_segments(
        [(0.0, 2.0, 0), (0.0, 1.0, 1)],
        [AsrSegment(0.0, 2.0, "whole segment")],
    ) == ["SPEAKER_00"]
