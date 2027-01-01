"""Persistence failure-safety tests for settings and first-run state."""

from pathlib import Path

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
