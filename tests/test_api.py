"""Offline API configuration-patch tests."""

import threading

from avsync.api import Api


def test_job_config_honours_whisper_model_patch(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    api = Api(demo_mode=True)
    api.settings.whisper_model = "small"

    patched = api._build_config({
        "video_path": "x.mp4",
        "whisper_model": "tiny",
    })
    assert patched.whisper_model == "tiny"

    # An omitted or empty override retains the saved explicit model choice.
    assert api._build_config({"video_path": "x.mp4"}).whisper_model == "small"
    assert api._build_config({
        "video_path": "x.mp4", "whisper_model": "",
    }).whisper_model == "small"


def test_start_downloads_rejects_concurrent_run(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    started = threading.Event()
    second_started = threading.Event()
    release = threading.Event()
    managers = []

    class FakeManager:
        def __init__(self, progress=None, cancel=None):
            self.finished = threading.Event()
            managers.append(self)

        def run_plan(self, ctx, ids):
            del ctx
            started.set()
            if ids == ["second"]:
                second_started.set()
            try:
                if not release.wait(5):
                    raise RuntimeError("fake download was not released")
                return {component_id: {"ok": True} for component_id in ids}
            finally:
                self.finished.set()

    monkeypatch.setattr(api_mod.catalog, "DownloadManager", FakeManager)
    api = api_mod.Api(demo_mode=True)
    assert api.start_downloads(["first"])["ok"] is True
    first_thread = api._downloads["thread"]
    assert started.wait(2)

    try:
        second = api.start_downloads(["second"])
        if second.get("ok"):
            assert second_started.wait(2)
        assert second["ok"] is False
        assert "already" in second["error"].lower()
        assert len(managers) == 1
    finally:
        release.set()
        for manager in managers:
            assert manager.finished.wait(2)
        first_thread.join(2)

    assert api.get_download_status()["running"] is False


def test_cancel_downloads_is_independent_of_job_cancellation(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    manager_created = threading.Event()
    captured = {}

    class FakeManager:
        def __init__(self, progress=None, cancel=None):
            del progress
            captured["cancel"] = cancel
            manager_created.set()

        def run_plan(self, ctx, ids):
            del ctx, ids
            return {}

    monkeypatch.setattr(api_mod.catalog, "DownloadManager", FakeManager)
    api = api_mod.Api(demo_mode=True)
    assert api.start_downloads(["first"])["ok"] is True
    assert manager_created.wait(2)
    download_cancel = captured["cancel"]

    # Job starts replace the shared event used for pipeline cancellation.
    job_cancel = threading.Event()
    api._cancel = job_cancel
    api.cancel_downloads()

    assert download_cancel.is_set()
    assert not job_cancel.is_set()
    api._downloads["thread"].join(2)
