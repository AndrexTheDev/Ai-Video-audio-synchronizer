"""Sequential batch dubbing: several videos, one queue, no review step.

Used by the `--cli-videos` headless mode and by the GUI's batch panel.
The single-video review flow (transcribe -> edit -> render) is untouched;
batch mode trades review for throughput: transcribe + render back to back.

Semantics:

* One fresh Pipeline per item (calibrations and cancel state are per-run).
* Continue-on-error: a failing video is marked ``failed`` and the queue
  moves on to the next item.
* Cancellation (threading.Event checked between items, or a
  PipelineCancelled raised inside a phase) marks the current and all
  remaining items ``cancelled`` and stops the batch.
* Duplicate output paths within one batch (same input listed twice) get
  ``_2``, ``_3`` ... suffixes so items never overwrite each other.
"""

from __future__ import annotations

import os
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path

from .pipeline import PipelineCancelled


@dataclass
class BatchItem:
    video_path: str
    output_path: str = ""
    status: str = "queued"  # queued | running | done | failed | cancelled
    error: str = ""
    detail: str = ""  # final output path once done

    @property
    def name(self) -> str:
        return Path(self.video_path).name

    def to_dict(self) -> dict:
        return {
            "video_path": self.video_path,
            "name": self.name,
            "output_path": self.output_path,
            "status": self.status,
            "error": self.error,
            "detail": self.detail,
        }


class BatchRunner:
    """Runs BatchItems sequentially through Pipeline transcribe+render."""

    def __init__(self, items, make_cfg, make_pipeline, cancel=None, on_update=None):
        """
        Args:
            items: iterable of BatchItem.
            make_cfg: callable(item) -> JobConfig (output_path may be preset).
            make_pipeline: callable() -> Pipeline-like object with
                transcribe_phase(cfg), render_phase(job) and .calibrations.
            cancel: threading.Event; setting it aborts the batch between
                items (pass the same event to the pipelines to abort the
                item currently running).
            on_update: callable(item) invoked on every status change.
        """
        self.items: list[BatchItem] = list(items)
        self.make_cfg = make_cfg
        self.make_pipeline = make_pipeline
        self.cancel = cancel if cancel is not None else threading.Event()
        self.on_update = on_update or (lambda item: None)
        self.calibrations: dict[str, float] = {}

    def _set(self, item: BatchItem, status: str, **kw) -> None:
        item.status = status
        for k, v in kw.items():
            setattr(item, k, v)
        self.on_update(item)

    def _cancel_rest(self, start: int) -> None:
        for item in self.items[start:]:
            if item.status in ("queued", "running"):
                self._set(item, "cancelled")

    @staticmethod
    def _dedupe(path: str, seen: set[str]) -> str:
        # On Windows, case and separator differences still identify the same
        # output file.  Keep the original path for the user, but compare a
        # normalized key so batch items cannot overwrite one another.
        key = os.path.normcase(path)
        if key not in seen:
            seen.add(key)
            return path
        p = Path(path)
        n = 2
        while True:
            cand = str(p.with_name(f"{p.stem}_{n}{p.suffix}"))
            cand_key = os.path.normcase(cand)
            if cand_key not in seen:
                seen.add(cand_key)
                return cand
            n += 1

    def run(self) -> list[BatchItem]:
        seen_outputs: set[str] = set()
        for idx, item in enumerate(self.items):
            if self.cancel.is_set():
                self._cancel_rest(idx)
                break
            self._set(item, "running")
            try:
                cfg = self.make_cfg(item)
                if cfg.output_path:
                    cfg.output_path = self._dedupe(cfg.output_path, seen_outputs)
                    item.output_path = cfg.output_path
                pipeline = self.make_pipeline()
                job = pipeline.transcribe_phase(cfg)
                out = pipeline.render_phase(job)
                if getattr(pipeline, "calibrations", None):
                    self.calibrations.update(pipeline.calibrations)
                self._set(item, "done", detail=out, output_path=out)
            except PipelineCancelled:
                self._set(item, "cancelled")
                self._cancel_rest(idx + 1)
                break
            except Exception as exc:
                traceback.print_exc()
                self._set(item, "failed", error=f"{type(exc).__name__}: {exc}")
                # continue with the next item
        return self.items

    # -- summary helpers ----------------------------------------------------
    def count(self, status: str) -> int:
        return sum(1 for it in self.items if it.status == status)

    @property
    def ok(self) -> bool:
        return all(it.status == "done" for it in self.items)
