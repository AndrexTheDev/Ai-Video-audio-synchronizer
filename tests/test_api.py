"""Offline API configuration-patch tests."""

import threading

import pytest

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


def test_concurrent_settings_saves_do_not_lose_patches(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    api = api_mod.Api(demo_mode=True)
    start = threading.Barrier(3)
    profile_write_done = threading.Event()
    original_save = api_mod.config.save_settings

    def synchronized_save(settings):
        if threading.current_thread().name == "target":
            # Before locking, let the stale target write land last on disk.
            # After locking, this timeout only covers the serialized first writer.
            profile_write_done.wait(timeout=1)
        original_save(settings)
        if threading.current_thread().name == "profile":
            profile_write_done.set()

    monkeypatch.setattr(api_mod.config, "save_settings", synchronized_save)
    results = []

    def save(patch):
        start.wait(timeout=2)
        results.append(api.save_settings(patch))

    threads = [
        threading.Thread(target=save, args=({"target_lang": "de"},), name="target"),
        threading.Thread(target=save, args=({"profile": "quality"},), name="profile"),
    ]
    for thread in threads:
        thread.start()
    start.wait(timeout=2)
    for thread in threads:
        thread.join(3)
        assert not thread.is_alive()

    assert all(result["ok"] for result in results)
    live = api.settings.to_dict()
    disk = api_mod.config.load_settings().to_dict()
    for settings in (live, disk):
        assert settings["target_lang"] == "de"
        assert settings["profile"] == "quality"


def test_finish_first_run_does_not_mark_done_when_settings_save_fails(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    api = api_mod.Api(demo_mode=True)

    def fail_settings_save(settings):
        del settings
        raise OSError("disk full")

    monkeypatch.setattr(api_mod.config, "save_settings", fail_settings_save)
    result = api.finish_first_run()

    assert result["ok"] is False
    assert api_mod.config.load_state().done is False


def test_failed_reset_preserves_live_and_disk_first_run_state(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    api_mod.config.save_state(api_mod.config.FirstRunState(done=True))
    api = api_mod.Api(demo_mode=True)

    def fail_state_save(state):
        del state
        raise OSError("disk full")

    monkeypatch.setattr(api_mod.config, "save_state", fail_state_save)
    result = api.reset_first_run()

    assert result["ok"] is False
    assert api._state.done is True
    assert api_mod.config.load_state().done is True
    assert api.get_bootstrap()["first_run_done"] is True


def test_simultaneous_transcribe_starts_are_serialized(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    video = tmp_path / "input.mp4"
    video.write_bytes(b"")
    api = api_mod.Api(demo_mode=True)
    barrier = threading.Barrier(2)
    original_build = api._build_config

    def synchronized_build(patch):
        barrier.wait(timeout=2)
        return original_build(patch)

    monkeypatch.setattr(api, "_build_config", synchronized_build)
    release = threading.Event()
    started = threading.Event()
    pipelines = []

    class FakePipeline:
        def __init__(self, progress=None, log=None, cancel=None, hardware=None):
            del progress, log, cancel, hardware
            self.finished = threading.Event()
            pipelines.append(self)

        def transcribe_phase(self, cfg):
            del cfg
            started.set()
            try:
                if not release.wait(5):
                    raise RuntimeError("fake pipeline was not released")
                return object()
            finally:
                self.finished.set()

    monkeypatch.setattr(api_mod, "Pipeline", FakePipeline)
    results = []

    def start():
        results.append(api.start_transcribe({"video_path": str(video)}))

    threads = [threading.Thread(target=start) for _ in range(2)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(2)
            assert not thread.is_alive()
        assert started.wait(2)
        assert sorted(result["ok"] for result in results) == [False, True]
        assert len(pipelines) == 1
    finally:
        release.set()
        for pipeline in pipelines:
            assert pipeline.finished.wait(2)
        if api._thread is not None:
            api._thread.join(2)


@pytest.mark.parametrize("competitor", ["render", "batch"])
def test_transcribe_cannot_overwrite_competing_job_start(
    tmp_path, monkeypatch, competitor
):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    video = tmp_path / "input.mp4"
    video.write_bytes(b"")
    api = api_mod.Api(demo_mode=True)
    api.current_job = object()
    build_entered = threading.Event()
    release_build = threading.Event()
    other_started = threading.Event()
    release_other = threading.Event()
    original_build = api._build_config

    def blocked_build(patch):
        build_entered.set()
        if not release_build.wait(5):
            raise RuntimeError("test did not release configuration build")
        return original_build(patch)

    class FakePipeline:
        calibrations = {}

        def __init__(self, progress=None, log=None, cancel=None, hardware=None):
            del progress, log, cancel, hardware

        def transcribe_phase(self, cfg):
            del cfg
            return object()

        def render_phase(self, job):
            del job
            other_started.set()
            if not release_other.wait(5):
                raise RuntimeError("test did not release render")
            return "out.mp4"

    class FakeBatchRunner:
        calibrations = {}

        def __init__(self, *args, **kwargs):
            del args, kwargs

        def run(self):
            other_started.set()
            if not release_other.wait(5):
                raise RuntimeError("test did not release batch")
            return []

        def count(self, status):
            del status
            return 0

    monkeypatch.setattr(api, "_build_config", blocked_build)
    monkeypatch.setattr(api_mod, "Pipeline", FakePipeline)
    monkeypatch.setattr(api_mod, "BatchRunner", FakeBatchRunner)
    transcribe_results = []
    transcribe_thread = threading.Thread(
        target=lambda: transcribe_results.append(
            api.start_transcribe({"video_path": str(video)})
        )
    )
    other_thread = None
    transcribe_thread.start()
    try:
        assert build_entered.wait(2)
        if competitor == "render":
            other_result = api.render()
        else:
            other_result = api.start_batch(["/v/other.mp4"], {})
        assert other_result["ok"] is True
        assert other_started.wait(2)
        other_thread = api._thread
        release_build.set()
        transcribe_thread.join(2)
        assert not transcribe_thread.is_alive()
        assert transcribe_results[0]["ok"] is False
    finally:
        release_build.set()
        release_other.set()
        transcribe_thread.join(2)
        if other_thread is not None:
            other_thread.join(2)
