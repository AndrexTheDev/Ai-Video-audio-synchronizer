"""App data locations, persistent settings and first-run state.

Everything user-specific (downloaded models, voices, jobs, settings) lives in
one app-data directory:

* Windows:  %LOCALAPPDATA%\\AVSync
* Linux:    $XDG_DATA_HOME/avsync  (default ~/.local/share/avsync)
* macOS:    ~/Library/Application Support/AVSync

Override with the AVSYNC_HOME environment variable (used by tests/dev).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .acceleration import normalize_acceleration, normalize_vulkan_adapter

APP_NAME = "AVSync"


def app_data_dir() -> Path:
    override = os.environ.get("AVSYNC_HOME")
    if override:
        return Path(override)
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / "avsync"


_LOCKS_GUARD = threading.Lock()
_PERSISTENCE_LOCKS = {}


def persistence_lock():
    """Return the reentrant lock shared by one app-data directory in this process.

    This coordinates threads and Api instances in one process.  It does not
    coordinate separate operating-system processes; that requires an OS file
    lock around the same read-modify-write transaction.
    """
    key = str(app_data_dir().resolve())
    with _LOCKS_GUARD:
        lock = _PERSISTENCE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PERSISTENCE_LOCKS[key] = lock
        return lock


def components_dir() -> Path:
    return app_data_dir() / "components"


def voices_dir() -> Path:
    return app_data_dir() / "voices"


def bin_dir() -> Path:
    """Portable binaries downloaded by the wizard (ffmpeg etc.)."""
    return app_data_dir() / "bin"


def jobs_dir() -> Path:
    return app_data_dir() / "jobs"


def hf_cache_dir() -> Path:
    """Hugging Face cache inside the app-data dir (keeps %USERPROFILE% clean
    and lets the Models tab show the true disk usage)."""
    return app_data_dir() / "hf-cache"


def ensure_dirs() -> None:
    for d in (app_data_dir(), components_dir(), voices_dir(), bin_dir(), jobs_dir(), hf_cache_dir()):
        d.mkdir(parents=True, exist_ok=True)


def apply_env_defaults() -> None:
    """Point HF/faster-whisper downloads at our app-data cache. Must run
    before faster-whisper / huggingface_hub are imported."""
    ensure_dirs()
    os.environ.setdefault("HF_HOME", str(hf_cache_dir()))
    # Keep tokenizer parallelism from spawning surprise thread pools on
    # small laptops.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "")  # engines set threads explicitly


@dataclass
class Settings:
    target_lang: str = "de"
    source_lang: str = "auto"
    profile: str = "balanced"          # light | balanced | quality
    background_mode: str = "voice_only"  # voice_only | duck | music
    embed_subtitles: bool = True
    translator: str = "argos"          # argos | llm
    emotion_hd: bool = True            # SenseVoice HD labels (core prosody engine always runs)
    diarization: bool = True
    threads: int = 0                   # 0 = auto from hardware detection
    loudness_lufs: float = -16.0
    whisper_model: str = ""            # explicit override, "" = by profile
    acceleration: str = "cpu"          # cpu | directml | vulkan (Kokoro only, opt-in)
    vulkan_adapter: int = 0            # Dawn physical adapter index (Kokoro/Vulkan only)
    demo_mode: bool = False            # fake engines, for preview/testing
    preset: str = "standard"           # last applied preset (ui hint only)
    # Learned speaking rates from finished renders:
    # {"voice-id|lang": chars_per_second_at_1.0x} — improves translation budgets.
    calibrated_cps: dict = field(default_factory=dict)

    def __post_init__(self):
        self.acceleration = normalize_acceleration(self.acceleration)
        self.vulkan_adapter = normalize_vulkan_adapter(self.vulkan_adapter)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        clean = {k: v for k, v in (data or {}).items() if k in allowed}
        return cls(**clean)


def settings_path() -> Path:
    return app_data_dir() / "config.json"


def load_settings() -> Settings:
    ensure_dirs()
    p = settings_path()
    if p.exists():
        try:
            return Settings.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    return Settings()


def _write_text_atomic(path: Path, text: str) -> None:
    """Replace a text file without exposing a partially written new version.

    The temporary file must be in the destination directory so that the
    replacement stays on one filesystem.  A failed write or replace leaves the
    previous destination untouched and removes the temporary file when possible.
    This provides atomic visibility, not a read-modify-write transaction; callers
    still need to serialize updates that depend on the previous contents.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            # Preserve the original write/replace exception if cleanup fails.
            pass


def save_settings(settings: Settings) -> None:
    with persistence_lock():
        ensure_dirs()
        _write_text_atomic(
            settings_path(), json.dumps(settings.to_dict(), indent=2)
        )


def update_settings(mutator) -> Settings:
    """Load, modify and save settings as one process-local transaction."""
    with persistence_lock():
        current = load_settings()
        updated = mutator(current)
        if updated is None:
            updated = current
        save_settings(updated)
        return updated


@dataclass
class FirstRunState:
    done: bool = False
    installed: dict = field(default_factory=dict)  # component_id -> {"path":..., "at": iso}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FirstRunState":
        return cls(done=bool(data.get("done")), installed=dict(data.get("installed") or {}))


def state_path() -> Path:
    return app_data_dir() / "state.json"


def load_state() -> FirstRunState:
    ensure_dirs()
    p = state_path()
    if p.exists():
        try:
            return FirstRunState.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    return FirstRunState()


def save_state(state: FirstRunState) -> None:
    with persistence_lock():
        ensure_dirs()
        _write_text_atomic(state_path(), json.dumps(state.to_dict(), indent=2))


def update_state(mutator) -> FirstRunState:
    """Load, modify and save first-run state as one transaction."""
    with persistence_lock():
        current = load_state()
        updated = mutator(current)
        if updated is None:
            updated = current
        save_state(updated)
        return updated


def mark_component_installed(component_id: str, path: str = "") -> None:
    from datetime import datetime, timezone

    def mark(state: FirstRunState) -> FirstRunState:
        state.installed[component_id] = {
            "path": path,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        return state

    update_state(mark)
