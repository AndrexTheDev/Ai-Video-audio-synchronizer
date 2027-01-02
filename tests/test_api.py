"""Offline API configuration-patch tests."""

from pathlib import Path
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


def test_download_context_refreshes_latest_disk_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    config = api_mod.config
    config.save_settings(config.Settings(
        target_lang="en", profile="balanced", whisper_model="small"
    ))
    api = api_mod.Api()
    other = api_mod.Api()
    assert other.save_settings({
        "target_lang": "fr", "profile": "quality", "whisper_model": "large"
    })["ok"] is True

    ctx = api._ctx({"whisper_model": ""})

    assert (ctx.target_lang, ctx.profile, ctx.whisper_model) == (
        "fr", "quality", "large"
    )


def test_download_settings_patch_failure_does_not_start_download(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    api = api_mod.Api(demo_mode=True)
    started = threading.Event()

    class FakeManager:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def run_plan(self, ctx, ids):
            del ctx, ids
            started.set()
            return {}

    def fail_settings_save(settings):
        del settings
        raise OSError("disk full")

    monkeypatch.setattr(api_mod.catalog, "DownloadManager", FakeManager)
    monkeypatch.setattr(api_mod.config, "save_settings", fail_settings_save)

    result = api.start_downloads(["component"], {"target_lang": "fr"})

    assert result["ok"] is False
    assert not started.is_set()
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


def test_settings_save_merges_latest_disk_across_api_instances(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    api_mod.config.save_settings(
        api_mod.config.Settings(target_lang="en", profile="balanced")
    )
    first = api_mod.Api()
    second = api_mod.Api()

    assert first.save_settings({"target_lang": "de"})["ok"] is True
    assert second.save_settings({"profile": "quality"})["ok"] is True

    disk = api_mod.config.load_settings()
    assert (disk.target_lang, disk.profile) == ("de", "quality")
    for api in (first, second):
        boot = api.get_bootstrap()
        assert boot["ok"] is True
        assert boot["settings"]["target_lang"] == "de"
        assert boot["settings"]["profile"] == "quality"


def test_api_calibration_merge_preserves_competing_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    api_mod.config.save_settings(api_mod.config.Settings(
        target_lang="en",
        profile="balanced",
        calibrated_cps={"old|en": 8.0},
    ))
    api = api_mod.Api()
    other = api_mod.Api()
    assert other.save_settings({"target_lang": "fr"})["ok"] is True

    api._save_calibrations({"new|de": 12.5})

    saved = api_mod.config.load_settings()
    assert saved.target_lang == "fr"
    assert saved.calibrated_cps == {"old|en": 8.0, "new|de": 12.5}


def test_component_install_does_not_lose_reset_state_update(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    api_mod.config.save_state(
        api_mod.config.FirstRunState(
            done=True, installed={"existing": {"path": "old"}}
        )
    )
    api = api_mod.Api()
    reset_entered = threading.Event()
    install_written = threading.Event()
    original_save = api_mod.config.save_state

    def synchronized_save(state):
        if threading.current_thread().name == "reset":
            reset_entered.set()
            # Before locking, let the installer write first. After locking, the
            # installer waits for reset and then merges into the reset state.
            install_written.wait(timeout=0.2)
        original_save(state)
        if threading.current_thread().name == "installer":
            install_written.set()

    monkeypatch.setattr(api_mod.config, "save_state", synchronized_save)
    results = []

    def reset():
        results.append(api.reset_first_run())

    reset_thread = threading.Thread(target=reset, name="reset")
    reset_thread.start()
    assert reset_entered.wait(2)
    install_thread = threading.Thread(
        target=lambda: api_mod.config.mark_component_installed(
            "new-component", "new"
        ),
        name="installer",
    )
    install_thread.start()
    reset_thread.join(3)
    install_thread.join(3)
    assert not reset_thread.is_alive()
    assert not install_thread.is_alive()
    assert results[0]["ok"] is True

    state = api_mod.config.load_state()
    assert state.done is False
    assert set(state.installed) == {"existing", "new-component"}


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
    assert api._state.done is False
    assert api_mod.config.load_state().done is False
    assert api.get_bootstrap()["first_run_done"] is False


def test_finish_state_write_failure_keeps_done_false_and_saved_settings(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    config = api_mod.config
    config.save_state(config.FirstRunState(done=False))
    api = api_mod.Api(demo_mode=True)
    api.settings.target_lang = "fr"

    def fail_state_save(state):
        del state
        raise OSError("disk full")

    monkeypatch.setattr(config, "save_state", fail_state_save)
    result = api.finish_first_run()

    assert result["ok"] is False
    assert api._state.done is False
    assert config.load_state().done is False
    assert config.load_settings().target_lang == "fr"
    assert api.get_bootstrap()["first_run_done"] is False


def test_finish_first_run_saves_direct_settings_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    api = api_mod.Api()
    other = api_mod.Api()
    api.settings.target_lang = "fr"
    assert other.save_settings({"profile": "quality"})["ok"] is True

    assert api.finish_first_run()["ok"] is True
    assert api.settings.target_lang == "fr"
    saved = api_mod.config.load_settings()
    assert (saved.target_lang, saved.profile) == ("fr", "quality")
    assert api_mod.config.load_state().done is True


def test_finish_read_failure_preserves_settings_and_does_not_mark_done(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    config = api_mod.config
    config.save_settings(config.Settings(target_lang="en", profile="quality"))
    config.save_state(config.FirstRunState(done=False))
    api = api_mod.Api(demo_mode=True)
    api.settings.target_lang = "fr"
    settings_before = config.settings_path().read_bytes()
    state_before = config.state_path().read_bytes()
    original_read_text = Path.read_text

    def fail_settings_read(path, *args, **kwargs):
        if path == config.settings_path():
            raise OSError("read failed")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_settings_read)
    result = api.finish_first_run()

    assert result["ok"] is False
    assert api.settings.target_lang == "fr"
    assert config.settings_path().read_bytes() == settings_before
    assert config.state_path().read_bytes() == state_before

    monkeypatch.setattr(Path, "read_text", original_read_text)
    assert api.get_bootstrap()["first_run_done"] is False


def test_reset_read_failure_preserves_live_disk_and_bootstrap_state(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    config = api_mod.config
    config.save_state(config.FirstRunState(
        done=True, installed={"existing": {"path": "old"}}
    ))
    api = api_mod.Api(demo_mode=True)
    state_before = config.state_path().read_bytes()
    original_read_text = Path.read_text

    def fail_state_read(path, *args, **kwargs):
        if path == config.state_path():
            raise OSError("read failed")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_state_read)
    result = api.reset_first_run()

    assert result["ok"] is False
    assert api._state.done is True
    assert config.state_path().read_bytes() == state_before

    monkeypatch.setattr(Path, "read_text", original_read_text)
    assert api.get_bootstrap()["first_run_done"] is True
    assert set(config.load_state().installed) == {"existing"}


def test_reset_directory_fsync_failure_rolls_back_state(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    config = api_mod.config
    config.save_state(config.FirstRunState(done=True))
    api = api_mod.Api(demo_mode=True)
    real_fsync_directory = config._fsync_directory
    failed = False

    def fail_directory_fsync_once(path):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("directory fsync failed")
        return real_fsync_directory(path)

    monkeypatch.setattr(config, "_fsync_directory", fail_directory_fsync_once)
    result = api.reset_first_run()

    assert result["ok"] is False
    assert failed is True
    assert api._state.done is True
    assert config.load_state().done is True
    assert api.get_bootstrap()["first_run_done"] is True


def test_finish_directory_fsync_failure_rolls_back_done_and_keeps_settings(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    config = api_mod.config
    config.save_settings(config.Settings(target_lang="en"))
    config.save_state(config.FirstRunState(done=False))
    api = api_mod.Api(demo_mode=True)
    api.settings.target_lang = "fr"
    real_fsync_directory = config._fsync_directory
    calls = 0

    def fail_state_fsync(path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("directory fsync failed")
        return real_fsync_directory(path)

    monkeypatch.setattr(config, "_fsync_directory", fail_state_fsync)
    result = api.finish_first_run()

    assert result["ok"] is False
    assert calls >= 2
    assert api._state.done is False
    assert config.load_state().done is False
    assert config.load_settings().target_lang == "fr"
    assert api.get_bootstrap()["first_run_done"] is False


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


def test_batch_calibration_save_failure_finishes_with_error(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    class FakeBatchRunner:
        calibrations = {"voice|de": 12.0}

        def __init__(self, *args, **kwargs):
            del args, kwargs

        def run(self):
            return None

        def count(self, status):
            return 1 if status == "done" else 0

    api = api_mod.Api(demo_mode=True)
    monkeypatch.setattr(api_mod, "BatchRunner", FakeBatchRunner)

    def fail_save(settings):
        del settings
        raise OSError("disk full")

    monkeypatch.setattr(api_mod.config, "save_settings", fail_save)
    assert api.start_batch(["input.mp4"])["ok"] is True
    api._thread.join(3)

    assert not api._thread.is_alive()
    batch = api.get_batch_status()
    assert batch["running"] is False
    status = api.get_status()["status"]
    assert status["stage"] == "error"
    assert "disk full" in status["error"]
    assert "disk full" in batch["error"]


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
