#!/usr/bin/env python3
"""Chatterbox cloning sidecar.

Runs inside the user's sidecar venv (the one with `pip install chatterbox-tts`
and torch+CUDA). AVSync (engines.ChatterboxTts) launches it as:

    <sidecar-python> chatterbox_sidecar.py --reference ref.wav \
        --output out.wav --exaggeration 1.2   < text on stdin

Self-contained on purpose: stdlib + torch + chatterbox only, no avsync imports,
so it works in a venv where AVSync itself is not installed.
"""

from __future__ import annotations

import argparse
import sys
import wave


def _write_wav_pcm16(path: str, samples, sample_rate: int) -> None:
    import numpy as np

    pcm = (np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description="Chatterbox voice-cloning sidecar")
    parser.add_argument("--reference", required=True, help="reference speaker wav")
    parser.add_argument("--output", required=True, help="output wav path")
    parser.add_argument("--exaggeration", type=float, default=1.0)
    args = parser.parse_args()

    text = sys.stdin.read().strip()
    if not text:
        print("No text on stdin.", file=sys.stderr)
        return 2

    try:
        import torch
        from chatterbox.tts import ChatterboxTTS
    except Exception as exc:
        print(f"chatterbox/torch import failed: {exc}", file=sys.stderr)
        print("Install with: pip install chatterbox-tts  (in this venv)", file=sys.stderr)
        return 3

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no CUDA GPU found — cloning on CPU will be extremely slow.", file=sys.stderr)
    model = ChatterboxTTS.from_pretrained(device=device)
    wav = model.generate(text, audio_prompt_path=args.reference, exaggeration=args.exaggeration)
    samples = wav.squeeze(0).detach().cpu().numpy()
    _write_wav_pcm16(args.output, samples, int(getattr(model, "sr", 24000)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
