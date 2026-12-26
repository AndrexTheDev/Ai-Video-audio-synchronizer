"""Generate demo/sample.mp4 (test pattern + speech-like tone bursts).

Used by the demo project so the Review/Render flow can be tried without any
AI models. Requires an ffmpeg binary (system PATH, AVSYNC_FFMPEG, or the
dev-only imageio-ffmpeg wheel). The app also generates this file on demand.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avsync import media  # noqa: E402
from avsync.emotion import write_wav_pcm16  # noqa: E402


def main() -> int:
    ffmpeg = media.find_ffmpeg()
    if not ffmpeg:
        print("No ffmpeg found (install ffmpeg or pip install imageio-ffmpeg).", file=sys.stderr)
        return 1
    out = Path(__file__).resolve().parents[1] / "demo" / "sample.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    wav = out.with_suffix(".wav")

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

    cmd = [
        str(ffmpeg), "-y",
        "-f", "lavfi", "-i", "testsrc=duration=34:size=640x360:rate=24",
        "-i", str(wav),
        "-shortest", "-c:v", "mpeg4", "-c:a", "aac", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    wav.unlink(missing_ok=True)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
