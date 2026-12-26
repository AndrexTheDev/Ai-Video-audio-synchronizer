"""FFmpeg/FFprobe wrapper.

All media work goes through FFmpeg: audio extraction, per-clip gain/pitch,
timeline assembly with sample-accurate delays, background ducking via
sidechain compression, two-pass loudness normalisation, and final muxing
with the video stream copied losslessly (`-c:v copy`).

Binary lookup order: AVSYNC_FFMPEG env override -> downloaded portable build
in the app-data bin dir -> system PATH -> (dev/test only, when
AVSYNC_ALLOW_IMAGEIO_FFMPEG=1) imageio-ffmpeg wheel. The shipped Windows app
never bundles imageio-ffmpeg (its binary is a GPL build); users get an LGPL
FFmpeg build via the first-run wizard instead.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import wave
from pathlib import Path

from . import config


class MediaError(RuntimeError):
    pass


class MediaCancelled(RuntimeError):
    pass


def _check(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise MediaCancelled("Operation cancelled by user.")


def _exe_candidates(kind: str) -> list[Path]:
    env_name = "AVSYNC_FFMPEG" if kind == "ffmpeg" else "AVSYNC_FFPROBE"
    out: list[Path] = []
    env_val = os.environ.get(env_name)
    if env_val:
        out.append(Path(env_val))
    suffix = ".exe" if os.name == "nt" else ""
    out.append(config.bin_dir() / f"{kind}{suffix}")
    # component downloads under components/ffmpeg*/...
    comp_root = config.components_dir() / "ffmpeg"
    if comp_root.exists():
        for p in sorted(comp_root.rglob(f"{kind}{suffix}")):
            out.append(p)
    which = shutil.which(kind)
    if which:
        out.append(Path(which))
    return out


def find_ffmpeg() -> Path | None:
    for p in _exe_candidates("ffmpeg"):
        if p.exists():
            return p
    if os.environ.get("AVSYNC_ALLOW_IMAGEIO_FFMPEG") == "1":
        try:
            import imageio_ffmpeg  # dev/test only, see module docstring

            return Path(imageio_ffmpeg.get_ffmpeg_exe())
        except Exception:
            pass
    return None


def find_ffprobe() -> Path | None:
    for p in _exe_candidates("ffprobe"):
        if p.exists():
            return p
    return None


def require_ffmpeg() -> str:
    exe = find_ffmpeg()
    if exe is None:
        raise MediaError(
            "FFmpeg was not found. Run the first-start wizard (Models tab) to "
            "download the portable build, or install FFmpeg and add it to PATH."
        )
    return str(exe)


def _run(argv: list[str], cancel: threading.Event | None = None, timeout: float | None = None) -> subprocess.CompletedProcess:
    _check(cancel)
    proc = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=timeout)
    _check(cancel)
    if proc.returncode != 0:
        tail = (proc.stderr or "")[-2000:]
        raise MediaError(f"Command failed ({' '.join(argv[:3])}...):\n{tail}")
    return proc


# --------------------------------------------------------------------------
# Probing
# --------------------------------------------------------------------------

def probe_info(path: str) -> dict:
    """Return {duration, has_video, has_audio, width, height}."""
    ffprobe = find_ffprobe()
    if ffprobe:
        try:
            proc = _run([
                str(ffprobe), "-v", "quiet", "-print_format", "json",
                "-show_format", "-show_streams", str(path),
            ])
            data = json.loads(proc.stdout)
            duration = float((data.get("format") or {}).get("duration") or 0.0)
            streams = data.get("streams") or []
            video = next((s for s in streams if s.get("codec_type") == "video"), {})
            return {
                "duration": duration,
                "has_video": bool(video),
                "has_audio": any(s.get("codec_type") == "audio" for s in streams),
                "width": int(video.get("width") or 0),
                "height": int(video.get("height") or 0),
            }
        except Exception:
            pass  # fall through to ffmpeg -i parsing

    ffmpeg = require_ffmpeg()
    proc = subprocess.run([ffmpeg, "-i", str(path)], capture_output=True, text=True, errors="replace")
    err = proc.stderr or ""
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", err)
    duration = 0.0
    if m:
        duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    return {
        "duration": duration,
        "has_video": "Video:" in err,
        "has_audio": "Audio:" in err,
        "width": 0,
        "height": 0,
    }


def probe_duration(path: str) -> float:
    return float(probe_info(path).get("duration") or 0.0)


# --------------------------------------------------------------------------
# WAV helpers
# --------------------------------------------------------------------------

def wav_duration(path: str) -> float:
    try:
        with wave.open(str(path), "rb") as wf:
            frames, sr, ch = wf.getnframes(), wf.getframerate(), wf.getnchannels()
            return frames / float(sr * max(1, ch)) * ch if sr else 0.0
    except Exception:
        return 0.0


def wav_sample_rate(path: str) -> int:
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getframerate()
    except Exception:
        return 0


# --------------------------------------------------------------------------
# Extraction / slicing / single filters
# --------------------------------------------------------------------------

def extract_audio(video: str, out_wav: str, sample_rate: int, channels: int,
                  cancel: threading.Event | None = None) -> str:
    ffmpeg = require_ffmpeg()
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    _run([
        ffmpeg, "-y", "-i", str(video), "-vn",
        "-ac", str(channels), "-ar", str(sample_rate),
        "-c:a", "pcm_s16le", str(out_wav),
    ], cancel=cancel)
    return out_wav


def slice_wav(src: str, start: float, end: float, out_wav: str,
              cancel: threading.Event | None = None) -> str:
    ffmpeg = require_ffmpeg()
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    _run([
        ffmpeg, "-y", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(src),
        "-c:a", "pcm_s16le", str(out_wav),
    ], cancel=cancel)
    return out_wav


def atempo_chain(factor: float) -> str:
    """Build an `atempo` filter chain for any positive factor (each step
    within the widely-supported 0.5..2.0 range)."""
    if factor <= 0:
        factor = 1.0
    parts: list[str] = []
    f = float(factor)
    while f > 2.0:
        parts.append("atempo=2.0")
        f /= 2.0
    while f < 0.5:
        parts.append("atempo=0.5")
        f /= 0.5
    parts.append(f"atempo={f:.5f}")
    return ",".join(parts)


def pitch_shift_filter(semitones: float, sample_rate: int) -> str:
    """Pitch-shift by `semitones` while preserving duration (asetrate+atempo)."""
    if abs(semitones) < 0.05:
        return ""
    f = 2.0 ** (semitones / 12.0)
    new_rate = int(round(sample_rate * f))
    return f"asetrate={new_rate},aresample={sample_rate},{atempo_chain(1.0 / f)}"


def apply_audio_filter(src: str, out_wav: str, filter_str: str,
                       cancel: threading.Event | None = None) -> str:
    if not filter_str:
        shutil.copyfile(src, out_wav)
        return out_wav
    ffmpeg = require_ffmpeg()
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    _run([
        ffmpeg, "-y", "-i", str(src), "-af", filter_str,
        "-c:a", "pcm_s16le", str(out_wav),
    ], cancel=cancel)
    return out_wav


# --------------------------------------------------------------------------
# Timeline assembly & mixing
# --------------------------------------------------------------------------

def build_voice_timeline(
    clips: list[dict],
    total_duration: float,
    out_wav: str,
    cancel: threading.Event | None = None,
) -> str:
    """Place fitted clips on a silent stereo timeline.

    clips: [{"path": wav, "start": sec, "gain_db": float, "pitch_st": float}]
    """
    ffmpeg = require_ffmpeg()
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    total_duration = max(0.1, total_duration)

    if not clips:
        _run([
            ffmpeg, "-y", "-f", "lavfi",
            "-i", f"anullsrc=channel_layout=stereo:sample_rate=48000",
            "-t", f"{total_duration:.3f}", "-c:a", "pcm_s16le", str(out_wav),
        ], cancel=cancel)
        return out_wav

    inputs: list[str] = []
    graph_parts: list[str] = []
    labels: list[str] = []
    for i, clip in enumerate(clips):
        inputs += ["-i", str(clip["path"])]
        chain = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
        pst = float(clip.get("pitch_st") or 0.0)
        if abs(pst) >= 0.05:
            chain += "," + pitch_shift_filter(pst, 48000)
        gain = float(clip.get("gain_db") or 0.0)
        if abs(gain) >= 0.05:
            chain += f",volume={gain:+.2f}dB"
        ms = int(round(float(clip.get("start") or 0.0) * 1000))
        chain += f",adelay={ms}|{ms}"
        graph_parts.append(f"[{i}:a]{chain}[a{i}]")
        labels.append(f"[a{i}]")

    graph_parts.append(
        "".join(labels) + f"amix=inputs={len(clips)}:normalize=0:duration=longest,"
        f"atrim=0:{total_duration:.3f},aresample=48000[out]"
    )
    _run([
        ffmpeg, "-y", *inputs,
        "-filter_complex", ";".join(graph_parts),
        "-map", "[out]", "-c:a", "pcm_s16le", str(out_wav),
    ], cancel=cancel)
    return out_wav


def mix_ducked_voice_background(
    voice_wav: str,
    background_wav: str,
    out_wav: str,
    total_duration: float,
    duck_strength: str = "threshold=0.02:ratio=12:attack=10:release=300:makeup=0",
    cancel: threading.Event | None = None,
) -> str:
    """Mix the new voice over the original/background audio with sidechain
    ducking (background dips automatically under speech)."""
    ffmpeg = require_ffmpeg()
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    total_duration = max(0.1, total_duration)
    graph = (
        "[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asplit=2[voice][key];"
        f"[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,apad,atrim=0:{total_duration:.3f}[bg];"
        f"[bg][key]sidechaincompress={duck_strength}[ducked];"
        f"[voice][ducked]amix=inputs=2:normalize=0:duration=first,atrim=0:{total_duration:.3f},aresample=48000[out]"
    )
    _run([
        ffmpeg, "-y", "-i", str(voice_wav), "-i", str(background_wav),
        "-filter_complex", graph, "-map", "[out]",
        "-c:a", "pcm_s16le", str(out_wav),
    ], cancel=cancel)
    return out_wav


# --------------------------------------------------------------------------
# Loudness
# --------------------------------------------------------------------------

def measure_loudnorm(wav: str, cancel: threading.Event | None = None) -> dict | None:
    ffmpeg = require_ffmpeg()
    _check(cancel)
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(wav),
         "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
         "-f", "null", "-"],
        capture_output=True, text=True, errors="replace",
    )
    _check(cancel)
    err = proc.stderr or ""
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", err, flags=re.DOTALL)
    if not matches:
        return None
    try:
        return json.loads(matches[-1])
    except Exception:
        return None


def apply_loudnorm(src: str, out_wav: str, target_lufs: float = -16.0,
                   cancel: threading.Event | None = None) -> str:
    ffmpeg = require_ffmpeg()
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    measured = measure_loudnorm(src, cancel=cancel)
    base = f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11"
    if measured and all(k in measured for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")):
        filt = (
            base
            + f":measured_I={measured['input_i']}:measured_TP={measured['input_tp']}"
            + f":measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}"
            + f":offset={measured['target_offset']}:linear=true"
        )
    else:
        filt = base
    _run([
        ffmpeg, "-y", "-i", str(src), "-af", f"{filt},aresample=48000",
        "-c:a", "pcm_s16le", str(out_wav),
    ], cancel=cancel)
    return out_wav


# --------------------------------------------------------------------------
# Muxing
# --------------------------------------------------------------------------

def mux(
    video: str,
    audio_wav: str,
    out_path: str,
    srt_path: str | None = None,
    embed_subtitles: bool = False,
    cancel: threading.Event | None = None,
) -> str:
    """Mux the (losslessly copied) video with the new audio track."""
    ffmpeg = require_ffmpeg()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration = probe_duration(video)

    suffix = out.suffix.lower()
    argv = [ffmpeg, "-y", "-i", str(video), "-i", str(audio_wav)]
    sub_index = None
    if embed_subtitles and srt_path and Path(srt_path).exists() and suffix in (".mp4", ".m4v", ".mov", ".mkv"):
        argv += ["-i", str(srt_path)]
        sub_index = 2

    argv += ["-map", "0:v:0", "-map", "1:a:0"]
    if sub_index is not None:
        argv += ["-map", f"{sub_index}:0"]
    argv += ["-c:v", "copy"]
    if suffix == ".webm":
        argv += ["-c:a", "libopus", "-b:a", "160k"]
    else:
        argv += ["-c:a", "aac", "-b:a", "192k"]
    if sub_index is not None:
        argv += ["-c:s", "mov_text" if suffix in (".mp4", ".m4v", ".mov") else "srt"]
    if suffix in (".mp4", ".m4v", ".mov"):
        argv += ["-movflags", "+faststart"]
    if duration > 0:
        argv += ["-t", f"{duration:.3f}"]
    argv += [str(out)]
    _run(argv, cancel=cancel)
    return str(out)
