"""App data locations, persistent settings and first-run state.

Everything user-specific (downloaded models, voices, jobs, settings) lives in
one app-data directory:

* Windows:  %LOCALAPPDATA%\\AVSync
* Linux:    $XDG_DATA_HOME/avsync  (default ~/.local/share/avsync)
* macOS:    ~/Library/Application Support/AVSync

Override with the AVSYNC_HOME environment variable (used by tests/dev).
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import sys
import tempfile
import threading
import time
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


class _OSFileLock:
    """Exclusive OS lock on a stable sidecar file."""

    def __init__(self, path: Path):
        self.path = path
        self._handle = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                # Windows locks a byte range, so ensure the sidecar has a byte.
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                # LK_LOCK gives up after about ten seconds.  Persistence
                # transactions should wait for a concurrent writer instead of
                # failing just because that writer is doing a slow disk flush.
                retryable = {
                    errno.EACCES,
                    errno.EAGAIN,
                    errno.EINTR,
                    getattr(errno, "EDEADLK", errno.EACCES),
                }
                while True:
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if exc.errno not in retryable:
                            raise
                        time.sleep(0.05)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except Exception:
            handle.close()
            raise
        self._handle = handle

    def release(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


class _PersistenceLock:
    """Reentrant thread lock combined with an OS file lock."""

    def __init__(self, path: Path):
        self._thread_lock = threading.RLock()
        self._file_lock = _OSFileLock(path)
        self._depth = 0

    def __enter__(self):
        self._thread_lock.acquire()
        try:
            if self._depth == 0:
                self._file_lock.acquire()
            self._depth += 1
        except Exception:
            if self._depth == 0:
                self._thread_lock.release()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self._depth -= 1
            if self._depth == 0:
                self._file_lock.release()
        except Exception:
            # Do not hide an exception from the protected operation.  Closing
            # the handle in _OSFileLock.release still releases the OS lock.
            if exc_type is None:
                raise
        finally:
            self._thread_lock.release()
        return False


_LOCKS_GUARD = threading.Lock()
_PERSISTENCE_LOCKS = {}


def persistence_lock():
    """Return a reentrant thread + OS lock for one app-data directory.

    The sidecar lock remains valid when config.json or state.json is replaced
    atomically, and coordinates both threads and separate OS processes.
    """
    directory = app_data_dir().resolve()
    # normcase prevents two differently-cased Windows paths from creating
    # independent in-process lock objects for the same sidecar file.
    key = os.path.normcase(str(directory))
    with _LOCKS_GUARD:
        lock = _PERSISTENCE_LOCKS.get(key)
        if lock is None:
            lock = _PersistenceLock(directory / ".persistence.lock")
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
    """Load settings, using defaults only when the file is absent.

    Read and parse errors must reach the caller: silently substituting a
    default object could make a later finish/reset overwrite known settings.
    """
    with persistence_lock():
        ensure_dirs()
        try:
            raw = settings_path().read_text(encoding="utf-8")
        except FileNotFoundError:
            return Settings()
        return Settings.from_dict(json.loads(raw))


def _fsync_file(path: Path) -> None:
    """Flush a file's contents and metadata to stable storage."""
    fd = os.open(path, os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_directory(path: Path) -> None:
    """Flush a directory entry after a POSIX rename.

    Windows uses ``MoveFileExW(MOVEFILE_WRITE_THROUGH)`` in ``_replace_file``
    instead of a directory handle, so there is no directory operation here.
    """
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _replace_file(source: Path, destination: Path) -> None:
    """Atomically replace a file, requesting durability on Windows."""
    if os.name != "nt":
        os.replace(source, destination)
        return

    # MOVEFILE_WRITE_THROUGH makes MoveFileExW return only after the move has
    # been flushed to disk.  It must be combined with REPLACE_EXISTING.  Keep
    # the temporary file on the same volume (the caller uses the same directory)
    # so this remains an atomic namespace operation rather than a copy.
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    move_file_ex = kernel32.MoveFileExW
    move_file_ex.argtypes = [
        wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
    ]
    move_file_ex.restype = wintypes.BOOL
    movefile_replace_existing = 0x00000001
    movefile_write_through = 0x00000008
    if not move_file_ex(
        str(source), str(destination),
        movefile_replace_existing | movefile_write_through,
    ):
        raise ctypes.WinError(ctypes.get_last_error())


def _restore_file(path: Path, previous: bytes | None) -> None:
    """Restore the visible previous bytes after a post-replace flush error."""
    if previous is None:
        path.unlink(missing_ok=True)
    else:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.rollback.", suffix=".tmp", dir=path.parent
        )
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            tmp.write_bytes(previous)
            try:
                _fsync_file(tmp)
            except Exception:
                # The original operation already reported a flush failure.
                # Restore the visible old bytes even if this best-effort flush
                # cannot complete; do not leave the new state in their place.
                pass
            _replace_file(tmp, path)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    try:
        _fsync_directory(path.parent)
    except Exception:
        # Do not mask the original error with a second directory-flush error.
        pass


def _backup_for_replace(path: Path) -> Path:
    """Keep the old inode available for a best-effort rollback.

    A hard link avoids copying large downloaded models.  Filesystems without
    hard-link support fall back to a same-directory copy.  The backup is
    flushed before the new file replaces the destination.
    """
    fd, backup_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".backup", dir=path.parent
    )
    os.close(fd)
    backup = Path(backup_name)
    try:
        backup.unlink()
        try:
            os.link(path, backup)
        except OSError:
            shutil.copy2(path, backup)
        _fsync_file(backup)
        return backup
    except Exception:
        try:
            backup.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _durable_replace_file(source: Path, destination: Path) -> None:
    """Flush a written file and atomically replace it with rollback support.

    The source must already be complete and in the destination directory.
    Before replacement, the source is flushed and an existing destination is
    preserved through a same-directory backup.  POSIX flushes the parent
    directory after replacement; Windows uses the write-through move in
    ``_replace_file``.  A post-replace directory-flush error attempts to
    restore the old destination (or remove a newly created one).

    This provides atomic visibility and best-effort failure handling, not a
    cross-process transaction or a guarantee against every power-loss case.
    Callers still need to serialize read-modify-write operations.
    """
    source = Path(source)
    destination = Path(destination)
    backup = None
    replaced = False
    rollback_failed = False
    try:
        _fsync_file(source)
        if destination.exists():
            backup = _backup_for_replace(destination)
        _replace_file(source, destination)
        replaced = True
        _fsync_directory(destination.parent)
    except Exception as write_error:
        if replaced:
            try:
                if backup is None:
                    destination.unlink(missing_ok=True)
                else:
                    _replace_file(backup, destination)
                try:
                    _fsync_directory(destination.parent)
                except Exception:
                    # Preserve the original flush error if rollback's flush
                    # also fails.  Visible rollback was still attempted.
                    pass
            except Exception as rollback_error:
                rollback_failed = True
                raise RuntimeError(
                    f"durable replace failed and rollback failed: {rollback_error}"
                ) from write_error
        raise
    finally:
        if backup is not None and not rollback_failed:
            try:
                backup.unlink(missing_ok=True)
            except OSError:
                # Cleanup must not hide the original operation result.
                pass


def _write_text_atomic(path: Path, text: str) -> None:
    """Write and durably replace a text file without partial visibility.

    The temporary file is in the destination directory, so replacement stays
    on one filesystem.  Its contents are flushed before replacement; POSIX
    then flushes the parent directory, while Windows uses a write-through
    move.  A write/flush/replace failure before replacement leaves the previous
    destination untouched and removes the temporary file when possible.  A
    post-replace flush failure triggers a best-effort rollback to the previous
    bytes; callers must hold the persistence lock for reader isolation.
    Atomic visibility, transaction serialization, and crash durability are
    separate properties; callers still need to serialize read-modify-write
    updates.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        previous = path.read_bytes()
    except FileNotFoundError:
        previous = None
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    tmp = Path(tmp_name)
    replaced = False
    try:
        tmp.write_text(text, encoding="utf-8")
        _fsync_file(tmp)
        _replace_file(tmp, path)
        replaced = True
        _fsync_directory(path.parent)
    except Exception as write_error:
        if replaced:
            try:
                _restore_file(path, previous)
            except Exception as rollback_error:
                raise RuntimeError(
                    f"atomic write failed and rollback failed: {rollback_error}"
                ) from write_error
        raise
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            # Preserve the original write/flush/replace exception if cleanup
            # fails.  Once replacement has happened, its error is not hidden.
            pass


def save_settings(settings: Settings) -> None:
    """Atomically replace settings; use update_settings for patch merges."""
    with persistence_lock():
        ensure_dirs()
        _write_text_atomic(
            settings_path(), json.dumps(settings.to_dict(), indent=2)
        )


def update_settings(mutator) -> Settings:
    """Load, modify and save settings as one thread/OS-process transaction."""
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
    """Load first-run state without hiding read or parse failures."""
    with persistence_lock():
        ensure_dirs()
        try:
            raw = state_path().read_text(encoding="utf-8")
        except FileNotFoundError:
            return FirstRunState()
        return FirstRunState.from_dict(json.loads(raw))


def save_state(state: FirstRunState) -> None:
    """Atomically replace state; use update_state for read-modify-write merges."""
    with persistence_lock():
        ensure_dirs()
        _write_text_atomic(state_path(), json.dumps(state.to_dict(), indent=2))


def update_state(mutator) -> FirstRunState:
    """Load, modify and save first-run state as one thread/OS-process transaction."""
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
