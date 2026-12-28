"""Core data model: segments (one timed line of dialogue), speakers, jobs.

A *segment* is the unit the whole pipeline works on: it has a time slot in the
original video, the transcribed source text, the translated target text, a
speaker, an emotion result, and — after rendering — the fitted TTS audio.
The review screen edits segments; JSON persistence (job.json in the job
folder) makes projects resumable after closing the app.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .acceleration import normalize_acceleration, normalize_vulkan_adapter


@dataclass
class EmotionResult:
    """Emotion analysis output for one segment.

    label:    neutral | happy | angry | sad | fearful | surprised | calm
    intensity: 0..1 confidence/strength of the label
    arousal:   0..1 activation (calm/sad low, excited/angry high)
    valence:  -1..1 pleasantness (sad/angry negative, happy positive)
    source:    'prosody' (always-on core engine) | 'sensevoice+prosody' | 'user'
    """

    label: str = "neutral"
    intensity: float = 0.5
    arousal: float = 0.5
    valence: float = 0.0
    source: str = "prosody"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "EmotionResult":
        if not data:
            return cls()
        return cls(
            label=str(data.get("label", "neutral")),
            intensity=float(data.get("intensity", 0.5)),
            arousal=float(data.get("arousal", 0.5)),
            valence=float(data.get("valence", 0.0)),
            source=str(data.get("source", "prosody")),
        )


@dataclass
class Segment:
    id: int
    start: float                      # seconds in the original video
    end: float
    speaker_id: str = "SPEAKER_00"
    source_text: str = ""
    target_text: str = ""
    source_lang: str = ""
    emotion: EmotionResult = field(default_factory=EmotionResult)
    features: dict = field(default_factory=dict)   # raw prosody features (debug/UI)
    tts_path: str | None = None
    tts_duration: float | None = None
    fit_speed: float = 1.0
    warnings: list = field(default_factory=list)
    dirty: bool = True                # needs (re-)synthesis in render phase

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "Segment":
        seg = cls(
            id=int(data["id"]),
            start=float(data["start"]),
            end=float(data["end"]),
            speaker_id=str(data.get("speaker_id", "SPEAKER_00")),
            source_text=str(data.get("source_text", "")),
            target_text=str(data.get("target_text", "")),
            source_lang=str(data.get("source_lang", "")),
            emotion=EmotionResult.from_dict(data.get("emotion")),
            features=dict(data.get("features") or {}),
            tts_path=data.get("tts_path"),
            tts_duration=data.get("tts_duration"),
            fit_speed=float(data.get("fit_speed", 1.0)),
            warnings=list(data.get("warnings") or []),
            dirty=bool(data.get("dirty", True)),
        )
        return seg


@dataclass
class SpeakerInfo:
    id: str                           # SPEAKER_00 ...
    label: str = ""                   # user-friendly name, defaults to id
    voice_id: str = ""                # target-language voice (populated after analysis)
    gender_guess: str = "unknown"     # female | male | unknown (from median pitch)
    pitch_median_hz: float = 0.0

    def __post_init__(self):
        if not self.label:
            self.label = self.id

    @classmethod
    def from_dict(cls, data: dict) -> "SpeakerInfo":
        return cls(
            id=str(data["id"]),
            label=str(data.get("label") or data["id"]),
            voice_id=str(data.get("voice_id", "")),
            gender_guess=str(data.get("gender_guess", "unknown")),
            pitch_median_hz=float(data.get("pitch_median_hz", 0.0)),
        )


@dataclass
class JobConfig:
    video_path: str
    output_path: str = ""
    source_lang: str = "auto"
    target_lang: str = "de"
    profile: str = "balanced"
    background_mode: str = "voice_only"   # voice_only | duck | music
    embed_subtitles: bool = True
    translator: str = "argos"             # argos | llm
    emotion_hd: bool = True
    diarization: bool = True
    threads: int = 0
    loudness_lufs: float = -16.0
    whisper_model: str = ""
    acceleration: str = "cpu"             # cpu | directml | vulkan (Kokoro only)
    vulkan_adapter: int = 0               # Dawn physical adapter index (Kokoro/Vulkan only)
    demo_mode: bool = False
    # Snapshot of learned speaking rates (voice|lang -> chars/sec) used for
    # translation length budgets in this job. See config.Settings.
    calibrated_cps: dict = field(default_factory=dict)

    def __post_init__(self):
        self.acceleration = normalize_acceleration(self.acceleration)
        self.vulkan_adapter = normalize_vulkan_adapter(self.vulkan_adapter)

    @classmethod
    def from_dict(cls, data: dict) -> "JobConfig":
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        clean = {k: v for k, v in (data or {}).items() if k in allowed and k != "video_path"}
        return cls(video_path=str(data.get("video_path", "")), **clean)


@dataclass
class JobData:
    config: JobConfig
    segments: list = field(default_factory=list)
    speakers: list = field(default_factory=list)
    detected_lang: str = ""
    workdir: str = ""
    created_at: str = ""
    render_warnings: list = field(default_factory=list)

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "config": asdict(self.config),
            "segments": [s.to_dict() for s in self.segments],
            "speakers": [asdict(s) for s in self.speakers],
            "detected_lang": self.detected_lang,
            "workdir": self.workdir,
            "created_at": self.created_at,
            "render_warnings": list(self.render_warnings),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "JobData":
        return cls(
            config=JobConfig.from_dict(data.get("config") or {}),
            segments=[Segment.from_dict(s) for s in data.get("segments") or []],
            speakers=[SpeakerInfo.from_dict(s) for s in data.get("speakers") or []],
            detected_lang=str(data.get("detected_lang", "")),
            workdir=str(data.get("workdir", "")),
            created_at=str(data.get("created_at", "")),
            render_warnings=list(data.get("render_warnings") or []),
        )

    def save(self, job_dir: str | Path) -> Path:
        job_dir = Path(job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)
        self.workdir = str(job_dir)
        path = job_dir / "job.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, job_dir: str | Path) -> "JobData":
        job_dir = Path(job_dir)
        path = job_dir / "job.json"
        job = cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        # The folder being opened is authoritative. A saved absolute path can
        # be stale after moving a project or changing the app-data location.
        job.workdir = str(job_dir)
        return job

    def speaker_by_id(self, speaker_id: str) -> SpeakerInfo | None:
        for sp in self.speakers:
            if sp.id == speaker_id:
                return sp
        return None


# --------------------------------------------------------------------------
# Subtitles
# --------------------------------------------------------------------------

def format_srt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    ms_total = int(round(seconds * 1000))
    h, ms_total = divmod(ms_total, 3_600_000)
    m, ms_total = divmod(ms_total, 60_000)
    s, ms = divmod(ms_total, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt_text(segments: list[Segment], use_target: bool = True) -> str:
    lines: list[str] = []
    idx = 1
    for seg in segments:
        text = (seg.target_text if use_target else seg.source_text).strip()
        if not text:
            continue
        lines.append(str(idx))
        lines.append(f"{format_srt_time(seg.start)} --> {format_srt_time(seg.end)}")
        lines.append(text)
        lines.append("")
        idx += 1
    return "\n".join(lines)


def write_srt(segments: list[Segment], path: str | Path, use_target: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_srt_text(segments, use_target=use_target), encoding="utf-8")
    return path
