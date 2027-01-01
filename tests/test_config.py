"""Persistence failure-safety tests for settings and first-run state."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from avsync import config


def _fail_after_partial_write(monkeypatch, target_name):
    original_write_text = Path.write_text

    def fail_write(path, data, *args, **kwargs):
        if target_name in path.name:
            original_write_text(
                path, data[: max(1, len(data) // 2)], *args, **kwargs
            )
            raise OSError("disk full")
        return original_write_text(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_write)


def _subprocess_env(home: Path) -> dict:
    env = os.environ.copy()
    env["AVSYNC_HOME"] = str(home)
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return env


def test_failed_settings_write_preserves_previous_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    config.save_settings(config.Settings(target_lang="en"))
    path = config.settings_path()
    before = path.read_bytes()
    _fail_after_partial_write(monkeypatch, path.name)

    with pytest.raises(OSError, match="disk full"):
        config.save_settings(config.Settings(target_lang="de"))

    assert path.read_bytes() == before
    assert config.load_settings().target_lang == "en"
    assert not list(tmp_path.glob(f".{path.name}.*.tmp"))


def test_failed_state_write_preserves_previous_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    config.save_state(config.FirstRunState(done=True))
    path = config.state_path()
    before = path.read_bytes()
    _fail_after_partial_write(monkeypatch, path.name)

    with pytest.raises(OSError, match="disk full"):
        config.save_state(config.FirstRunState(done=False))

    assert path.read_bytes() == before
    assert config.load_state().done is True
    assert not list(tmp_path.glob(f".{path.name}.*.tmp"))


@pytest.mark.parametrize("loader_name,path_name", [
    ("load_settings", "config.json"),
    ("load_state", "state.json"),
])
def test_existing_corrupt_json_is_not_silently_replaced_by_defaults(
    tmp_path, monkeypatch, loader_name, path_name
):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    path = tmp_path / path_name
    path.write_text("{not valid json", encoding="utf-8")
    loader = getattr(config, loader_name)

    with pytest.raises(json.JSONDecodeError):
        loader()

    assert path.read_text(encoding="utf-8") == "{not valid json"


def test_atomic_write_orders_file_flush_replace_and_directory_flush(
    tmp_path, monkeypatch
):
    events = []
    real_replace = os.replace
    monkeypatch.setattr(
        config, "_fsync_file", lambda path: events.append("file"), raising=False
    )

    def replace(source, destination):
        events.append("replace")
        real_replace(source, destination)

    monkeypatch.setattr(config, "_replace_file", replace, raising=False)
    monkeypatch.setattr(
        config, "_fsync_directory", lambda path: events.append("directory"),
        raising=False,
    )
    target = tmp_path / "settings.json"

    config._write_text_atomic(target, "new")

    assert events == ["file", "replace", "directory"]
    assert target.read_text(encoding="utf-8") == "new"


def test_failed_temp_fsync_preserves_previous_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    config.save_settings(config.Settings(target_lang="en"))
    path = config.settings_path()
    before = path.read_bytes()

    def fail_fsync(fd):
        del fd
        raise OSError("fsync failed")

    monkeypatch.setattr(config.os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="fsync failed"):
        config.save_settings(config.Settings(target_lang="de"))

    assert path.read_bytes() == before
    assert config.load_settings().target_lang == "en"
    assert not list(tmp_path.glob(f".{path.name}.*.tmp"))


def test_persistence_lock_excludes_and_releases_across_processes(
    tmp_path, monkeypatch
):
    """The sidecar must be an OS lock, not just a process-local RLock.

    A non-blocking probe avoids a timing-based test: while the parent holds
    the lock, the child must fail to acquire it; after release it must succeed.
    On the old process-local-only implementation the first probe succeeds and
    this test fails immediately.
    """
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    sidecar = tmp_path / ".persistence.lock"
    probe_code = r"""
import os
import sys
from pathlib import Path

path = Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=True)
handle = open(path, "a+b")
if os.name == "nt":
    import msvcrt
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(b"\0")
        handle.flush()
    handle.seek(0)
    try:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print("blocked")
        raise SystemExit(0)
    print("acquired")
    raise SystemExit(1)
else:
    import fcntl
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("blocked")
        raise SystemExit(0)
    print("acquired")
    raise SystemExit(1)
"""

    def probe():
        return subprocess.run(
            [sys.executable, "-c", probe_code, str(sidecar)],
            env=_subprocess_env(tmp_path),
            capture_output=True,
            text=True,
            timeout=20,
        )

    with config.persistence_lock():
        locked = probe()
        assert locked.returncode == 0, locked.stdout + locked.stderr
        assert locked.stdout.strip() == "blocked"

    released = probe()
    assert released.returncode == 1, released.stdout + released.stderr
    assert released.stdout.strip() == "acquired"


def test_separate_process_api_merges_latest_settings(tmp_path, monkeypatch):
    """A stale Api in another OS process must patch the latest disk snapshot."""
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    config.save_settings(config.Settings(target_lang="en", profile="balanced"))
    ready = tmp_path / "worker-ready"
    go = tmp_path / "worker-go"
    result_path = tmp_path / "worker-result"
    worker_code = r"""
import sys
import time
from pathlib import Path
from avsync.api import Api

api = Api()
Path(sys.argv[1]).write_text("ready", encoding="utf-8")
deadline = time.monotonic() + 20
while not Path(sys.argv[2]).exists() and time.monotonic() < deadline:
    time.sleep(0.01)
if not Path(sys.argv[2]).exists():
    raise RuntimeError("worker was not released")
result = api.save_settings({"profile": "quality"})
if not result.get("ok"):
    raise RuntimeError(result)
Path(sys.argv[3]).write_text(str(result), encoding="utf-8")
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", worker_code, str(ready), str(go), str(result_path)],
        env=_subprocess_env(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 20
        while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists(), "separate worker did not become ready"

        from avsync.api import Api

        parent = Api()
        assert parent.save_settings({"target_lang": "de"})["ok"] is True
        go.write_text("go", encoding="utf-8")
        _, stderr = proc.communicate(timeout=20)
        assert proc.returncode == 0, stderr
        assert result_path.exists()

        saved = config.load_settings()
        assert (saved.target_lang, saved.profile) == ("de", "quality")
    finally:
        go.write_text("go", encoding="utf-8")
        if proc.poll() is None:
            try:
                proc.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
