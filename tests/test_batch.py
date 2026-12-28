"""BatchRunner semantics: sequential order, continue-on-error, cancel,
PipelineCancelled handling, duplicate-output dedupe, calibration merge.
All offline with a fake pipeline keyed by video filename.
"""

import threading
from types import SimpleNamespace

import pytest

from avsync import batch as batch_module
from avsync.batch import BatchItem, BatchRunner
from avsync.pipeline import PipelineCancelled


class _FakePipeline:
    """behavior: video_path -> 'ok' | 'fail' (render) | 'cancel' (transcribe)"""

    def __init__(self, behavior):
        self.behavior = behavior
        self.calibrations = {}

    def transcribe_phase(self, cfg):
        if self.behavior.get(cfg.video_path) == "cancel":
            raise PipelineCancelled()
        return SimpleNamespace(cfg=cfg)

    def render_phase(self, job):
        if self.behavior.get(job.cfg.video_path) == "fail":
            raise RuntimeError("boom")
        stem = job.cfg.video_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        self.calibrations = {f"{stem}|de": 10.0}
        return job.cfg.output_path


def _runner(paths, behavior=None, cancel=None, on_update=None):
    made = {"pipelines": 0}

    def make_pipeline():
        made["pipelines"] += 1
        return _FakePipeline(behavior or {})

    def make_cfg(item):
        stem = item.video_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        return SimpleNamespace(
            video_path=item.video_path,
            output_path=f"/out/{stem}_de_dubbed.mp4",
        )

    items = [BatchItem(video_path=p) for p in paths]
    runner = BatchRunner(items, make_cfg, make_pipeline, cancel=cancel, on_update=on_update)
    return runner, items, made


def test_all_done_in_order_and_calibrations_merged():
    runner, items, made = _runner(["/v/a.mp4", "/v/b.mp4", "/v/c.mp4"])
    runner.run()
    assert [i.status for i in items] == ["done", "done", "done"]
    assert [i.output_path for i in items] == [
        "/out/a_de_dubbed.mp4", "/out/b_de_dubbed.mp4", "/out/c_de_dubbed.mp4",
    ]
    assert set(runner.calibrations) == {"a|de", "b|de", "c|de"}
    assert runner.ok and made["pipelines"] == 3


def test_continue_on_error():
    seen = []
    runner, items, _ = _runner(
        ["/v/a.mp4", "/v/bad.mp4", "/v/c.mp4"],
        behavior={"/v/bad.mp4": "fail"},
        on_update=lambda it: seen.append((it.name, it.status)),
    )
    runner.run()
    assert [i.status for i in items] == ["done", "failed", "done"]
    assert "boom" in items[1].error
    assert (("bad.mp4", "failed") in seen)
    assert not runner.ok


def test_cancel_event_between_items():
    cancel = threading.Event()

    def on_update(item):
        if item.status == "done":
            cancel.set()

    runner, items, made = _runner(
        ["/v/a.mp4", "/v/b.mp4", "/v/c.mp4"], cancel=cancel, on_update=on_update
    )
    runner.run()
    assert [i.status for i in items] == ["done", "cancelled", "cancelled"]
    assert made["pipelines"] == 1  # stopped after the first item


def test_pipeline_cancelled_marks_rest_cancelled():
    runner, items, made = _runner(
        ["/v/a.mp4", "/v/stop.mp4", "/v/c.mp4"],
        behavior={"/v/stop.mp4": "cancel"},
    )
    runner.run()
    assert [i.status for i in items] == ["done", "cancelled", "cancelled"]
    assert made["pipelines"] == 2


def test_duplicate_outputs_are_deduped():
    runner, items, _ = _runner(["/v/a.mp4", "/v/a.mp4"])
    runner.run()
    assert [i.status for i in items] == ["done", "done"]
    # Path() normalizes separators on Windows; compare posix-style.
    outs = [i.output_path.replace("\\", "/") for i in items]
    assert outs == ["/out/a_de_dubbed.mp4", "/out/a_de_dubbed_2.mp4"]


def test_duplicate_outputs_use_windows_path_normalization(monkeypatch):
    monkeypatch.setattr(
        batch_module,
        "os",
        SimpleNamespace(path=SimpleNamespace(normcase=lambda value: value.lower())),
        raising=False,
    )
    seen = set()

    first = BatchRunner._dedupe("/out/a.mp4", seen)
    second = BatchRunner._dedupe("/OUT/A.MP4", seen)

    assert first == "/out/a.mp4"
    assert second.replace("\\", "/") == "/OUT/A_2.MP4"


def test_empty_batch_is_noop():
    runner, items, made = _runner([])
    assert runner.run() == []
    assert runner.ok and made["pipelines"] == 0


def test_api_start_batch_runs_queue(monkeypatch, tmp_path):
    import time

    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    class _ApiFakePipeline(_FakePipeline):
        def __init__(self, progress=None, log=None, cancel=None, hardware=None):
            super().__init__({})

    monkeypatch.setattr(api_mod, "Pipeline", _ApiFakePipeline)
    api = api_mod.Api(demo_mode=True)

    assert api.start_batch([], {})["ok"] is False  # nothing selected

    r = api.start_batch(["/v/a.mp4", "/v/b.mp4"], {})
    assert r["ok"] is True and r["items"] == 2

    deadline = time.time() + 15
    st = {"running": True, "items": []}
    while time.time() < deadline:
        st = api.get_batch_status()
        if not st["running"] and st["items"]:
            break
        time.sleep(0.05)
    assert [i["status"] for i in st["items"]] == ["done", "done"]
    assert st["items"][0]["output_path"].endswith("_de_dubbed.mp4")


@pytest.mark.parametrize("acceleration", ["directml", "vulkan"])
def test_api_batch_propagates_acceleration(monkeypatch, tmp_path, acceleration):
    import time

    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    import avsync.api as api_mod

    seen = []

    class _ApiFakePipeline(_FakePipeline):
        def __init__(self, progress=None, log=None, cancel=None, hardware=None):
            super().__init__({})

        def transcribe_phase(self, cfg):
            seen.append((cfg.acceleration, cfg.vulkan_adapter))
            return super().transcribe_phase(cfg)

    monkeypatch.setattr(api_mod, "Pipeline", _ApiFakePipeline)
    api = api_mod.Api(demo_mode=True)
    assert api.start_batch(
        ["/v/a.mp4", "/v/b.mp4"],
        {"acceleration": acceleration, "vulkan_adapter": 2},
    )["ok"] is True

    deadline = time.time() + 15
    while time.time() < deadline:
        status = api.get_batch_status()
        if not status["running"] and status["items"]:
            break
        time.sleep(0.05)
    assert [item["status"] for item in status["items"]] == ["done", "done"]
    assert seen == [(acceleration, 2), (acceleration, 2)]
