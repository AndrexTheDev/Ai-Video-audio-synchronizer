"""One-click presets for common dubbing scenarios.

A preset is a bundle of job defaults (loudness, background mode,
translator, subtitles, profile). Applying a preset in the UI writes these
values into Settings (see config.py) and updates the form; individual
controls can always be changed afterwards (that flips the preset label to
"custom" in the UI, purely as a visual hint).

The film preset selects the LLM translator and music-keeping background;
both degrade gracefully at render time if their optional packs aren't
installed (Argos fallback / ducking fallback with a clear log message).
"""

from __future__ import annotations


PRESETS: dict[str, dict] = {
    "standard": {
        "label": "Standard",
        "icon": "✨",
        "description": "Balanced defaults for everyday videos.",
        "values": {
            "loudness_lufs": -16.0,
            "background_mode": "voice_only",
            "embed_subtitles": True,
            "translator": "argos",
            "diarization": True,
            "emotion_hd": True,
            "profile": "balanced",
        },
    },
    "youtube": {
        "label": "YouTube",
        "icon": "📺",
        "description": "Loudness −14 LUFS, voice only, subtitles on. Upload-ready.",
        "values": {
            "loudness_lufs": -14.0,
            "background_mode": "voice_only",
            "embed_subtitles": True,
            "translator": "argos",
            "diarization": True,
            "emotion_hd": True,
            "profile": "balanced",
        },
    },
    "lecture": {
        "label": "Lecture / Course",
        "icon": "🎓",
        "description": "Keeps room tone ducked under the voice, subtitles on for studying.",
        "values": {
            "loudness_lufs": -16.0,
            "background_mode": "duck",
            "embed_subtitles": True,
            "translator": "argos",
            "diarization": True,
            "emotion_hd": True,
            "profile": "balanced",
        },
    },
    "film": {
        "label": "Film & Series",
        "icon": "🎞️",
        "description": "Broadcast loudness, keeps music & effects, context LLM translation when installed.",
        "values": {
            "loudness_lufs": -23.0,
            "background_mode": "music",
            "embed_subtitles": True,
            "translator": "llm",
            "diarization": True,
            "emotion_hd": True,
            "profile": "quality",
        },
    },
    "podcast": {
        "label": "Podcast / Interview",
        "icon": "🎙️",
        "description": "Two speakers, clean voice-only mix, no burned-in subtitle clutter.",
        "values": {
            "loudness_lufs": -16.0,
            "background_mode": "voice_only",
            "embed_subtitles": False,
            "translator": "argos",
            "diarization": True,
            "emotion_hd": True,
            "profile": "balanced",
        },
    },
}


def preset_list() -> list[dict]:
    return [
        {"id": pid, "label": p["label"], "icon": p["icon"],
         "description": p["description"], "values": dict(p["values"])}
        for pid, p in PRESETS.items()
    ]


def get_preset(name: str | None) -> dict | None:
    if not name:
        return None
    return PRESETS.get(name)


def apply_preset(settings, name: str):
    """Apply preset `name` onto a Settings object (mutates and returns it)."""
    preset = PRESETS.get(name)
    if preset is None:
        raise ValueError(f"Unknown preset: {name!r}. Available: {', '.join(PRESETS)}")
    for key, value in preset["values"].items():
        setattr(settings, key, value)
    settings.preset = name
    return settings
