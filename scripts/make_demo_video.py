"""Generate demo/sample.mp4 (test pattern + speech).

If an English Piper voice is installed (app-data voices dir), real spoken
English sentences are synthesized as the audio track - that makes the file
a true end-to-end probe for CI (Whisper understands it). Otherwise it
falls back to speech-like tone bursts, which is enough for the UI demo.

Used by the demo project so the Review/Render flow can be tried without
any AI models. Requires an ffmpeg binary (system PATH, AVSYNC_FFMPEG, the
app-data component download, or the dev-only imageio-ffmpeg wheel).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avsync import media  # noqa: E402
from avsync.emotion import read_wav_pcm16, write_wav_pcm16  # noqa: E402

EN_SENTENCES = [
    "Hello. Welcome to this demonstration.",
    "Today we will show how automatic dubbing works.",
    "The original speaker is talking in English.",
    "Now the voice will be translated into German.",
]
# Use archives whose shipped MODEL_CARD says public domain + trained from
# scratch; the older Amy/Lessac defaults have restrictive training chains.
EN_VOICES = ["en_US-ljspeech-medium", "en_US-norman-medium"]


def _tone_burst_track(wav: Path) -> float:
    """Original fallback: speech-like tone bursts. Returns duration."""
    sr = 44100
    total = 34.0
    audio = np.zeros(int(total * sr), dtype=np.float32)
    bursts = [  # (start, dur, base_freq, amp, sweep)
        (1.0, 3.2, 190, 0.55, 130),
        (5.2, 3.8, 150, 0.40, 40),
        (10.0, 3.0, 210, 0.25, 10),
        (14.0, 2.2, 260, 0.60, 220),
        (17.0, 4.0, 140, 0.22, 5),
        (22.0, 2.6, 300, 0.65, 260),
        (25.5, 3.2, 165, 0.42, 60),
        (29.5, 2.8, 195, 0.50, 120),
    ]
    for start, dur, f0, amp, sweep in bursts:
        n = int(dur * sr)
        t = np.arange(n) / sr
        freq = f0 + sweep * np.sin(2 * np.pi * 0.6 * t)
        phase = 2 * np.pi * np.cumsum(freq) / sr
        sig = np.sin(phase) + 0.4 * np.sin(2 * phase)
        env = np.clip(0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t), 0.08, 1.0)
        a = int(start * sr)
        audio[a:a + n] += (sig * env * amp * 0.3).astype(np.float32)
    write_wav_pcm16(str(wav), audio, sr)
    return total


def _spoken_track(wav: Path) -> float | None:
    """Real English speech via an installed Piper voice, or None.

    Returns the track duration in seconds. Any failure (no voice, no
    sherpa-onnx, mixed sample rates) returns None -> tone-burst fallback.
    """
    try:
        from avsync.engines import SherpaPiperTts

        tts = SherpaPiperTts(threads=2)
        voice = next((v for v in EN_VOICES if tts.available(v)), None)
        if voice is None:
            return None
        parts: list[np.ndarray] = []
        sr: int | None = None
        for i, sentence in enumerate(EN_SENTENCES):
            seg = wav.with_name(f"_seg{i}.wav")
            tts.synth(sentence, voice, 1.0, str(seg))
            samples, seg_sr = read_wav_pcm16(str(seg))
            seg.unlink(missing_ok=True)
            if sr is None:
                sr = seg_sr
            elif seg_sr != sr:
                return None  # mixed rates: keep it simple, use fallback
            parts.append(np.asarray(samples, dtype=np.float32).reshape(-1) / 32768.0)
        gap = np.zeros(int(0.8 * sr), dtype=np.float32)
        lead = np.zeros(int(0.6 * sr), dtype=np.float32)
        # Join the sentence arrays with silent gaps.  ``gap.join(parts)``
        # is invalid here: gap is an ndarray, not a string/list joiner.
        pieces = [lead]
        for index, part in enumerate(parts):
            if index:
                pieces.append(gap)
            pieces.append(part)
        pieces.append(np.zeros(int(0.7 * sr), dtype=np.float32))
        track = np.concatenate(pieces)
        write_wav_pcm16(str(wav), track, sr)
        return len(track) / sr
    except Exception as exc:  # never let demo generation fail on the extra path
        print(f"Spoken track unavailable ({exc}); using tone bursts.", file=sys.stderr)
        return None


def main() -> int:
    ffmpeg = media.find_ffmpeg()
    if not ffmpeg:
        print("No ffmpeg found (install ffmpeg or pip install imageio-ffmpeg).", file=sys.stderr)
        return 1
    out = Path(__file__).resolve().parents[1] / "demo" / "sample.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    wav = out.with_suffix(".wav")

    duration = _spoken_track(wav)
    if duration is None:
        duration = _tone_burst_track(wav)
    else:
        print(f"Spoken demo track ({duration:.1f}s) written.")

    cmd = [
        str(ffmpeg), "-y",
        "-f", "lavfi", "-i", f"testsrc=duration={duration:.2f}:size=640x360:rate=24",
        "-i", str(wav),
        "-shortest", "-c:v", "mpeg4", "-c:a", "aac", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    wav.unlink(missing_ok=True)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
