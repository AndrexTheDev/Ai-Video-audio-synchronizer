"""Application API shared by the desktop GUI and the dev/browser server.

The same Api object is exposed to JavaScript via pywebview (`window.pywebview
.api`) on Windows and via HTTP POST JSON endpoints (`/api/<method>`) in dev
server mode. Every method returns a JSON-serializable dict and never raises
into the UI ({'ok': False, 'error': ...} on failure).
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import traceback
from pathlib import Path

from . import catalog, config, media, presets
from .acceleration import (
    acceleration_status, normalize_acceleration, validate_vulkan_adapter,
)
from .batch import BatchItem, BatchRunner
from .engines import DEMO_LINES_EN, DEMO_TRANSLATIONS
from .hardware import PROFILE_INFO, detect_hardware, recommend_for
from .pipeline import Pipeline, PipelineCancelled, default_output_path
from .segments import EmotionResult, JobConfig, JobData, Segment, SpeakerInfo


def _err(exc: Exception) -> dict:
    return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds or 0))
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class Api:
    def __init__(self, demo_mode: bool = False):
        config.apply_env_defaults()
        self._settings_lock = config.persistence_lock()
        with self._settings_lock:
            self.settings = config.load_settings()
            self._settings_base = self.settings.to_dict()
            self._state = config.load_state()
        self.demo_mode = bool(demo_mode or os.environ.get("AVSYNC_DEMO") == "1" or self.settings.demo_mode)
        if self.demo_mode:
            self.settings.demo_mode = True
        self._hardware = detect_hardware()
        self._recommendation = recommend_for(self._hardware.ram_total_mb, self._hardware.cpu_cores_logical)
        self._cancel = threading.Event()  # pipeline and batch cancellation
        self._download_cancel = threading.Event()
        self._job_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._status: dict = {
            "running": False, "stage": "idle", "progress": 0.0, "message": "",
            "log": [], "error": "", "phase": "", "output_path": "",
        }
        self._downloads: dict = {"running": False, "items": {}, "results": None}
        self._download_lock = threading.Lock()
        self._batch_items: list[dict] = []
        self._batch_running = False
        self.current_job: JobData | None = None
        self.window = None  # pywebview window, set by the GUI launcher

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _effective_threads(self) -> int:
        return int(self.settings.threads or self._recommendation.threads)

    def _local_settings_changes(self) -> dict:
        """Return fields changed locally since the last disk snapshot."""
        current = self.settings.to_dict()
        return {
            key: value
            for key, value in current.items()
            if key not in self._settings_base
            or value != self._settings_base[key]
        }

    @staticmethod
    def _apply_settings_changes(
        current: config.Settings, changes: dict
    ) -> config.Settings:
        updated = config.Settings.from_dict(current.to_dict())
        for key, value in changes.items():
            setattr(updated, key, value)
        return updated

    def _refresh_settings_from_disk(self) -> config.Settings:
        """Merge the latest disk state with this instance's unsaved changes."""
        persisted = config.load_settings()
        view = self._apply_settings_changes(
            persisted, self._local_settings_changes()
        )
        self.settings = view
        # Keep the persisted snapshot as the base so the local changes remain
        # visible to a later save/finish operation.
        self._settings_base = persisted.to_dict()
        return view

    def _update_settings(
        self, mutator, preserve_demo: bool = True
    ) -> config.Settings:
        """Apply local changes and a mutation to the latest disk transaction."""
        with self._settings_lock:
            changes = self._local_settings_changes()

            def transaction(current: config.Settings) -> config.Settings:
                updated = self._apply_settings_changes(current, changes)
                result = mutator(updated)
                if result is None:
                    result = updated
                if preserve_demo and self.demo_mode:
                    result.demo_mode = True
                return result

            updated = config.update_settings(transaction)
            self.settings = updated
            self._settings_base = updated.to_dict()
            return updated

    def _ctx(self, patch: dict | None = None) -> catalog.DownloadContext:
        patch = patch or {}
        with self._settings_lock:
            # Download contexts must not use a stale cache when another
            # instance saved settings without this instance saving a patch.
            self._refresh_settings_from_disk()
            profile = patch.get("profile", self.settings.profile)
            model = patch.get("whisper_model", "") or self.settings.whisper_model \
                or PROFILE_INFO.get(profile, PROFILE_INFO["balanced"])["whisper_model"]
            return catalog.DownloadContext(
                target_lang=patch.get("target_lang", self.settings.target_lang),
                source_lang=patch.get("source_lang", "en"),
                profile=profile,
                whisper_model=model,
            )

    def _push_log(self, msg: str) -> None:
        log = self._status["log"]
        if not log or log[-1] != msg:
            log.append(msg)
        del log[:-300]

    def _on_progress(self, stage: str, frac: float, msg: str) -> None:
        self._status.update({"stage": stage, "progress": frac, "message": msg})
        self._push_log(msg)

    def _serialize_job(self) -> dict | None:
        job = self.current_job
        if job is None:
            return None
        return {
            "config": job.config.__dict__,
            "detected_lang": job.detected_lang,
            "workdir": job.workdir,
            "output_path": job.config.output_path,
            "speakers": [s.__dict__ for s in job.speakers],
            "segments": [s.to_dict() for s in job.segments],
            "render_warnings": job.render_warnings,
        }

    def _recent_jobs(self) -> list[dict]:
        out: list[dict] = []
        root = config.jobs_dir()
        if not root.exists():
            return out
        for job_file in sorted(root.glob("*/job.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:8]:
            try:
                data = json.loads(job_file.read_text(encoding="utf-8"))
                cfg = data.get("config") or {}
                out.append({
                    "workdir": str(job_file.parent),
                    "video": Path(cfg.get("video_path", "")).name,
                    "target_lang": cfg.get("target_lang", ""),
                    "segments": len(data.get("segments") or []),
                    "created_at": data.get("created_at", ""),
                    "output_path": cfg.get("output_path", ""),
                })
            except Exception:
                continue
        return out

    def _disk_usage_mb(self) -> int:
        total = 0
        try:
            for p in config.app_data_dir().rglob("*"):
                if p.is_file():
                    try:
                        total += p.stat().st_size
                    except OSError:
                        pass
        except Exception:
            pass
        return total // (1024 * 1024)

    # ------------------------------------------------------------------
    # bootstrap / settings
    # ------------------------------------------------------------------
    def get_bootstrap(self) -> dict:
        try:
            with self._settings_lock:
                # Refresh both cached values together so another Api instance
                # cannot leave this bootstrap with a mixed settings/state view.
                self._refresh_settings_from_disk()
                self._state = config.load_state()
                settings_snapshot = self.settings.to_dict()
                first_run_done = bool(self._state.done)
                acceleration = self.settings.acceleration
                effective_threads = int(
                    self.settings.threads or self._recommendation.threads
                )
                ctx = self._ctx()
            components = []
            for comp in catalog.all_components(ctx):
                st = catalog.component_status(comp, ctx)
                components.append(comp.to_dict(st, ctx))
            voices = [
                {"id": v.id, "display": v.display, "lang": v.lang,
                 "gender": v.gender, "engine": v.engine}
                for v in catalog.ALL_VOICES
            ]
            return {
                "ok": True,
                "hardware": self._hardware.to_dict(),
                "recommendation": self._recommendation.to_dict(),
                "profiles": PROFILE_INFO,
                "presets": presets.preset_list(),
                "recommended_profile": self._recommendation.profile,
                "settings": settings_snapshot,
                "acceleration": acceleration_status(self._hardware, acceleration),
                "first_run_done": first_run_done,
                "demo_mode": self.demo_mode,
                "ffmpeg_found": media.find_ffmpeg() is not None,
                "components": components,
                "languages": catalog.LANGUAGES,
                "voices": voices,
                "recent_jobs": self._recent_jobs(),
                "app_data_mb": self._disk_usage_mb(),
                "effective_threads": effective_threads,
            }
        except Exception as exc:
            return _err(exc)

    def get_hardware(self) -> dict:
        return {
            "ok": True,
            "hardware": self._hardware.to_dict(),
            "recommendation": self._recommendation.to_dict(),
            "acceleration": acceleration_status(self._hardware, self.settings.acceleration),
        }

    def save_settings(self, patch: dict | None = None) -> dict:
        try:
            with self._settings_lock:
                patch = patch or {}
                allowed = set(self.settings.__dataclass_fields__)  # type: ignore[attr-defined]

                def apply_patch(current: config.Settings) -> config.Settings:
                    # Start from the latest persisted state, not a potentially
                    # stale copy held by another Api instance.
                    updated = config.Settings.from_dict(current.to_dict())
                    for k, v in patch.items():
                        if k in allowed:
                            if k == "acceleration":
                                v = normalize_acceleration(v)
                            elif k == "vulkan_adapter":
                                v = validate_vulkan_adapter(v)
                            setattr(updated, k, v)
                    return updated

                # Validate and apply the whole patch to a copy first. Otherwise
                # a later invalid field can leave live and disk settings different.
                updated = self._update_settings(
                    apply_patch, preserve_demo="demo_mode" not in patch
                )
                self.settings = updated
                self._state = config.load_state()
                result = {"ok": True, "settings": updated.to_dict()}
            return result
        except Exception as exc:
            return _err(exc)

    def _save_calibrations(self, calibrations: dict) -> None:
        """Merge learned rates into the latest settings without losing patches."""
        def merge(current: config.Settings) -> config.Settings:
            merged = dict(current.calibrated_cps or {})
            merged.update(calibrations)
            current.calibrated_cps = merged
            return current

        self._update_settings(merge)

    def finish_first_run(self) -> dict:
        try:
            with self._settings_lock:
                # Merge local edits with the latest disk state so finishing
                # neither loses unsaved edits nor undoes another instance's
                # patch.  Settings must reach disk before done=True is written.
                self._update_settings(lambda current: current)

                def mark_done(state: config.FirstRunState):
                    state.done = True
                    return state

                state = config.update_state(mark_done)
                self._state = state
            return {"ok": True}
        except Exception as exc:
            return _err(exc)

    def reset_first_run(self) -> dict:
        try:
            with self._settings_lock:

                def mark_not_done(state: config.FirstRunState):
                    state.done = False
                    return state

                state = config.update_state(mark_not_done)
                # Keep the live/bootstrap cache unchanged if the atomic save
                # fails; update_state raises before returning a new state.
                self._state = state
            return {"ok": True}
        except Exception as exc:
            return _err(exc)

    # ------------------------------------------------------------------
    # downloads
    # ------------------------------------------------------------------
    def start_downloads(self, component_ids: list | None = None, ctx_patch: dict | None = None) -> dict:
        try:
            with self._download_lock:
                if self._downloads.get("running"):
                    return {"ok": False, "error": "A download is already running."}
                ctx_patch = ctx_patch or {}
                settings_patch = {
                    key: ctx_patch[key]
                    for key in ("target_lang", "profile")
                    if key in ctx_patch
                }
                if settings_patch:
                    saved = self.save_settings(settings_patch)
                    if not saved or not saved.get("ok"):
                        return saved
                ctx = self._ctx(ctx_patch)
                ids = list(component_ids or [])
                self._downloads = {"running": True, "items": {}, "results": None}

                def _progress(cid, frac, msg):
                    self._downloads["items"][cid] = {"frac": frac, "message": msg}

                def _run():
                    manager = catalog.DownloadManager(progress=_progress, cancel=self._download_cancel)
                    try:
                        results = manager.run_plan(ctx, ids)
                    except Exception as exc:
                        results = {"_fatal": {"ok": False, "error": str(exc)}}
                    self._downloads["results"] = results
                    self._downloads["running"] = False

                self._download_cancel = threading.Event()
                thread = threading.Thread(target=_run, daemon=True)
                self._downloads["thread"] = thread
                thread.start()
            return {"ok": True, "ids": ids}
        except Exception as exc:
            return _err(exc)

    def get_download_status(self) -> dict:
        return {"ok": True, **{k: v for k, v in self._downloads.items() if k != "thread"}}

    def download_component(self, component_id: str, ctx_patch: dict | None = None) -> dict:
        return self.start_downloads([component_id], ctx_patch)

    def delete_component(self, component_id: str) -> dict:
        try:
            ctx = self._ctx()
            comp = catalog.component_by_id(component_id, ctx)
            if comp is None:
                return {"ok": False, "error": "Unknown component"}
            catalog.DownloadManager().delete(comp)
            return {"ok": True}
        except Exception as exc:
            return _err(exc)

    def cancel_downloads(self) -> dict:
        with self._download_lock:
            self._download_cancel.set()
        return {"ok": True}

    # ------------------------------------------------------------------
    # pipeline control
    # ------------------------------------------------------------------
    def pick_video(self) -> dict:
        try:
            if self.window is not None:
                import webview

                result = self.window.create_file_dialog(
                    webview.OPEN_DIALOG,
                    allow_multiple=False,
                    file_types=("Video files (*.mp4;*.mkv;*.mov;*.webm;*.avi;*.mpg;*.mpeg;*.ts)",),
                )
                path = ""
                if result:
                    path = result[0] if isinstance(result, (list, tuple)) else str(result)
                return {"ok": True, "path": path}
            return {"ok": True, "path": ""}
        except Exception as exc:
            return _err(exc)

    def pick_videos(self) -> dict:
        """Multi-file picker for the batch queue (empty list in browser mode)."""
        try:
            if self.window is not None:
                import webview

                result = self.window.create_file_dialog(
                    webview.OPEN_DIALOG,
                    allow_multiple=True,
                    file_types=("Video files (*.mp4;*.mkv;*.mov;*.webm;*.avi;*.mpg;*.mpeg;*.ts)",),
                )
                paths = [str(p) for p in (result or []) if p]
                return {"ok": True, "paths": paths}
            return {"ok": True, "paths": []}
        except Exception as exc:
            return _err(exc)

    def probe_video(self, path: str) -> dict:
        try:
            info = media.probe_info(path)
            return {"ok": True, "path": path, "duration": info["duration"],
                    "duration_text": _fmt_duration(info["duration"]),
                    "has_video": info["has_video"], "has_audio": info["has_audio"]}
        except Exception as exc:
            return _err(exc)

    def _build_config(self, patch: dict) -> JobConfig:
        with self._settings_lock:
            s = config.Settings.from_dict(self.settings.to_dict())
        video = str(patch.get("video_path", ""))
        cfg = JobConfig(
            video_path=video,
            output_path=str(patch.get("output_path", "") or ""),
            source_lang=patch.get("source_lang", s.source_lang),
            target_lang=patch.get("target_lang", s.target_lang),
            profile=patch.get("profile", s.profile),
            background_mode=patch.get("background_mode", s.background_mode),
            embed_subtitles=bool(patch.get("embed_subtitles", s.embed_subtitles)),
            translator=patch.get("translator", s.translator),
            emotion_hd=bool(patch.get("emotion_hd", s.emotion_hd)),
            diarization=bool(patch.get("diarization", s.diarization)),
            threads=int(patch.get("threads", s.threads or 0)),
            loudness_lufs=float(patch.get("loudness_lufs", s.loudness_lufs)),
            whisper_model=patch.get("whisper_model", "") or s.whisper_model,
            acceleration=patch.get("acceleration", s.acceleration),
            vulkan_adapter=validate_vulkan_adapter(
                patch.get("vulkan_adapter", s.vulkan_adapter)
            ),
            demo_mode=bool(self.demo_mode or patch.get("demo_mode", False)),
            calibrated_cps=dict(s.calibrated_cps or {}),
        )
        if not cfg.output_path and video:
            cfg.output_path = default_output_path(video, cfg.target_lang)
        return cfg

    def start_transcribe(self, config_patch: dict | None = None) -> dict:
        try:
            if self._status.get("running"):
                return {"ok": False, "error": "A job is already running."}
            cfg = self._build_config(config_patch or {})
            if not cfg.video_path:
                return {"ok": False, "error": "Please choose a video file first."}
            with self._job_lock:
                if self._status.get("running"):
                    return {"ok": False, "error": "A job is already running."}
                cancel = threading.Event()
                self._cancel = cancel
                self._status = {"running": True, "stage": "extract", "progress": 0.0,
                                "message": "Starting…", "log": [], "error": "",
                                "phase": "transcribe", "output_path": ""}

            def _run():
                pipeline = Pipeline(progress=self._on_progress, log=self._push_log,
                                      cancel=cancel, hardware=self._hardware)
                try:
                    job = pipeline.transcribe_phase(cfg)
                    self.current_job = job
                    self._status.update({"running": False, "stage": "review",
                                         "progress": 0.75, "phase": "review",
                                         "message": "Ready for review."})
                except PipelineCancelled:
                    self._status.update({"running": False, "stage": "cancelled",
                                         "error": "Cancelled by user.", "message": "Cancelled."})
                except Exception as exc:
                    traceback.print_exc()
                    self._status.update({"running": False, "stage": "error",
                                         "error": str(exc), "message": "Failed."})
                    self._push_log(f"ERROR: {exc}")

            self._thread = threading.Thread(target=_run, daemon=True)
            self._thread.start()
            return {"ok": True}
        except Exception as exc:
            return _err(exc)

    def render(self) -> dict:
        try:
            with self._job_lock:
                if self.current_job is None:
                    return {"ok": False, "error": "No project loaded. Transcribe a video first."}
                if self._status.get("running"):
                    return {"ok": False, "error": "A job is already running."}
                job = self.current_job
                cancel = threading.Event()
                self._cancel = cancel
                self._status.update({"running": True, "stage": "tts", "progress": 0.75,
                                     "phase": "render", "error": "", "message": "Rendering…"})

            def _run():
                pipeline = Pipeline(progress=self._on_progress, log=self._push_log,
                                      cancel=cancel, hardware=self._hardware)
                try:
                    out = pipeline.render_phase(job)
                    if pipeline.calibrations:
                        self._save_calibrations(pipeline.calibrations)
                        self._push_log(
                            "Learned speaking rates saved — future translations will fit the timing even better."
                        )
                    self._status.update({"running": False, "stage": "done", "progress": 1.0,
                                         "phase": "done", "output_path": out,
                                         "message": f"Done! {out}"})
                except PipelineCancelled:
                    self._status.update({"running": False, "stage": "cancelled",
                                         "error": "Cancelled by user.", "message": "Cancelled."})
                except Exception as exc:
                    traceback.print_exc()
                    self._status.update({"running": False, "stage": "error",
                                         "error": str(exc), "message": "Failed."})
                    self._push_log(f"ERROR: {exc}")

            self._thread = threading.Thread(target=_run, daemon=True)
            self._thread.start()
            return {"ok": True}
        except Exception as exc:
            return _err(exc)

    def get_status(self) -> dict:
        return {"ok": True, "status": dict(self._status), "has_job": self.current_job is not None}

    def cancel_job(self) -> dict:
        with self._job_lock:
            self._cancel.set()
        return {"ok": True}

    # ------------------------------------------------------------------
    # batch queue (several videos, no review step)
    # ------------------------------------------------------------------
    def start_batch(self, video_paths: list | None = None, config_patch: dict | None = None) -> dict:
        try:
            if self._status.get("running"):
                return {"ok": False, "error": "A job is already running."}
            paths = [str(p) for p in (video_paths or []) if str(p).strip()]
            if not paths:
                return {"ok": False, "error": "No videos selected for the batch."}
            patch = dict(config_patch or {})
            if "vulkan_adapter" in patch:
                patch["vulkan_adapter"] = validate_vulkan_adapter(patch["vulkan_adapter"])
            items = [BatchItem(video_path=p) for p in paths]
            with self._job_lock:
                if self._status.get("running"):
                    return {"ok": False, "error": "A job is already running."}
                cancel = threading.Event()
                self._cancel = cancel
                self._batch_running = True
                self._batch_items = [it.to_dict() for it in items]
                self._status.update({"running": True, "stage": "batch", "progress": 0.0,
                                     "phase": "batch", "error": "",
                                     "message": f"Batch: 0/{len(items)} done", "output_path": ""})

            def _on_update(item: BatchItem) -> None:
                self._batch_items = [it.to_dict() for it in items]
                done = sum(1 for it in items if it.status == "done")
                self._status["message"] = (
                    f"Batch: {done}/{len(items)} done — {item.name}: {item.status}"
                )
                if item.status in ("done", "failed", "cancelled"):
                    suffix = f" ({item.error})" if item.error else ""
                    self._push_log(f"Batch item {item.name}: {item.status}{suffix}")

            def _run() -> None:
                runner = None
                error = ""
                try:
                    runner = BatchRunner(
                        items,
                        make_cfg=lambda it: self._build_config(
                            {**patch, "video_path": it.video_path, "output_path": ""}
                        ),
                        make_pipeline=lambda: Pipeline(
                            progress=self._on_progress, log=self._push_log,
                            cancel=cancel, hardware=self._hardware,
                        ),
                        cancel=cancel,
                        on_update=_on_update,
                    )
                    runner.run()
                except Exception as exc:  # per-item errors are already caught
                    error = f"{type(exc).__name__}: {exc}"
                    traceback.print_exc()
                    self._push_log(f"ERROR: {error}")
                finally:
                    if runner is not None and runner.calibrations:
                        try:
                            self._save_calibrations(runner.calibrations)
                        except Exception as exc:
                            error = (
                                f"Could not save calibrations: "
                                f"{type(exc).__name__}: {exc}"
                            )
                            traceback.print_exc()
                            self._push_log(f"ERROR: {error}")
                    self._batch_items = [it.to_dict() for it in items]
                    try:
                        if runner is not None:
                            done, failed, cancelled = (
                                runner.count("done"), runner.count("failed"),
                                runner.count("cancelled"),
                            )
                        else:
                            done = failed = cancelled = 0
                    except Exception as exc:
                        error = f"Could not read batch result: {type(exc).__name__}: {exc}"
                        done = failed = cancelled = 0
                        traceback.print_exc()
                        self._push_log(f"ERROR: {error}")
                    stage = "error" if error else (
                        "done" if failed == 0 and cancelled == 0 else
                        "cancelled" if cancelled else "error"
                    )
                    message = (
                        f"Batch finished: {done} done, {failed} failed, "
                        f"{cancelled} cancelled."
                    )
                    if error:
                        message += f" Error: {error}"
                    self._status.update({
                        "running": False, "stage": stage, "progress": 1.0,
                        "error": error, "message": message,
                    })
                    # Publish running=False only after the final error/status
                    # fields are visible to get_batch_status() and the UI.
                    self._batch_running = False

            self._thread = threading.Thread(target=_run, daemon=True)
            self._thread.start()
            return {"ok": True, "items": len(items)}
        except Exception as exc:
            self._status.update({
                "running": False, "stage": "error", "error": str(exc),
                "message": str(exc),
            })
            self._batch_running = False
            return _err(exc)

    def get_batch_status(self) -> dict:
        return {"ok": True, "running": self._batch_running,
                "error": self._status.get("error", ""),
                "items": [dict(it) for it in self._batch_items]}

    # ------------------------------------------------------------------
    # review / editing
    # ------------------------------------------------------------------
    def get_job(self) -> dict:
        return {"ok": True, "job": self._serialize_job()}

    def update_segment(self, segment_id: int, patch: dict | None = None) -> dict:
        try:
            if self.current_job is None:
                return {"ok": False, "error": "No project loaded"}
            patch = patch or {}
            for seg in self.current_job.segments:
                if seg.id == int(segment_id):
                    if "target_text" in patch and patch["target_text"] != seg.target_text:
                        seg.target_text = str(patch["target_text"])
                        seg.dirty = True
                    if "source_text" in patch:
                        seg.source_text = str(patch["source_text"])
                    if "speaker_id" in patch and patch["speaker_id"] != seg.speaker_id:
                        seg.speaker_id = str(patch["speaker_id"])
                        seg.dirty = True
                    if "emotion_label" in patch and patch["emotion_label"] != seg.emotion.label:
                        seg.emotion = EmotionResult(
                            label=str(patch["emotion_label"]),
                            intensity=seg.emotion.intensity,
                            arousal=seg.emotion.arousal,
                            valence=seg.emotion.valence,
                            source="user",
                        )
                        seg.dirty = True
                    self.current_job.save(self.current_job.workdir)
                    return {"ok": True, "segment": seg.to_dict()}
            return {"ok": False, "error": "Segment not found"}
        except Exception as exc:
            return _err(exc)

    def set_speaker_voice(self, speaker_id: str, voice_id: str) -> dict:
        try:
            if self.current_job is None:
                return {"ok": False, "error": "No project loaded"}
            spk = self.current_job.speaker_by_id(speaker_id)
            if spk is None:
                return {"ok": False, "error": "Speaker not found"}
            if spk.voice_id != voice_id:
                spk.voice_id = voice_id
                for seg in self.current_job.segments:
                    if seg.speaker_id == speaker_id:
                        seg.dirty = True
                self.current_job.save(self.current_job.workdir)
            return {"ok": True, "speaker": spk.__dict__}
        except Exception as exc:
            return _err(exc)

    def open_job(self, workdir: str) -> dict:
        try:
            root = config.jobs_dir().resolve()
            target = Path(workdir).resolve()
            if root not in target.parents and target != root:
                return {"ok": False, "error": "Invalid job folder"}
            self.current_job = JobData.load(target)
            return {"ok": True, "job": self._serialize_job()}
        except Exception as exc:
            return _err(exc)

    def get_output_file(self) -> dict:
        if self.current_job and self.current_job.config.output_path:
            return {"ok": True, "path": self.current_job.config.output_path}
        return {"ok": False, "error": "No rendered output yet"}

    def open_output_folder(self, path: str = "") -> dict:
        try:
            target = path or ""
            if not target and self.current_job:
                target = self.current_job.config.output_path or self.current_job.workdir
            folder = str(Path(target).parent if Path(target).suffix else Path(target))
            if not Path(folder).exists():
                folder = str(config.jobs_dir())
            if os.name == "nt":
                os.startfile(folder)  # noqa: S606 - local desktop app
            elif os.uname().sysname == "Darwin":
                subprocess.Popen(["open", folder])
            else:
                subprocess.Popen(["xdg-open", folder])
            return {"ok": True, "folder": folder}
        except Exception as exc:
            return _err(exc)

    # ------------------------------------------------------------------
    # demo project (preview / first-run taste without AI models)
    # ------------------------------------------------------------------
    def _demo_video_path(self) -> str:
        candidates = [
            Path.cwd() / "demo" / "sample.mp4",
            Path(__file__).resolve().parents[2] / "demo" / "sample.mp4",
            config.jobs_dir() / "demo-project" / "sample.mp4",
        ]
        for c in candidates:
            if c.exists():
                return str(c)
        target = candidates[0]
        ffmpeg = media.find_ffmpeg()
        if ffmpeg:
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([
                    str(ffmpeg), "-y",
                    "-f", "lavfi", "-i", "testsrc=duration=34:size=640x360:rate=24",
                    "-f", "lavfi", "-i", "sine=frequency=196:duration=34",
                    "-shortest", "-c:v", "mpeg4", "-c:a", "aac", str(target),
                ], capture_output=True, timeout=120)
                if target.exists():
                    return str(target)
            except Exception:
                pass
        return ""

    def load_demo_project(self) -> dict:
        try:
            emotions = [
                ("happy", 0.85, 0.80, 0.55), ("neutral", 0.55, 0.50, 0.0),
                ("calm", 0.60, 0.32, 0.15), ("surprised", 0.80, 0.75, 0.20),
                ("sad", 0.70, 0.28, -0.45), ("angry", 0.82, 0.85, -0.40),
                ("neutral", 0.50, 0.48, 0.0), ("happy", 0.75, 0.72, 0.50),
            ]
            segments: list[Segment] = []
            t = 0.6
            for i, line in enumerate(DEMO_LINES_EN):
                dur = max(1.6, len(line) / 13.0)
                label, inten, arousal, valence = emotions[i % len(emotions)]
                segments.append(Segment(
                    id=i + 1, start=t, end=t + dur,
                    speaker_id="SPEAKER_00" if i % 2 == 0 else "SPEAKER_01",
                    source_text=line,
                    target_text=DEMO_TRANSLATIONS.get(line, {}).get("de", line),
                    source_lang="en",
                    emotion=EmotionResult(label=label, intensity=inten, arousal=arousal,
                                          valence=valence, source="prosody"),
                    dirty=True,
                ))
                t += dur + 0.7
            video = self._demo_video_path()
            cfg = JobConfig(
                video_path=video,
                output_path=default_output_path(video, "de") if video else "",
                source_lang="en", target_lang="de", profile="balanced",
                background_mode="voice_only", embed_subtitles=True,
                translator="argos", emotion_hd=True, diarization=True,
                threads=self._effective_threads(), loudness_lufs=-16.0,
                acceleration=self.settings.acceleration,
                vulkan_adapter=self.settings.vulkan_adapter,
                demo_mode=True,
            )
            job = JobData(
                config=cfg, segments=segments,
                speakers=[
                    SpeakerInfo(id="SPEAKER_00", voice_id="demo-male",
                                gender_guess="male", pitch_median_hz=118.0),
                    SpeakerInfo(id="SPEAKER_01", voice_id="demo-female",
                                gender_guess="female", pitch_median_hz=205.0),
                ],
                detected_lang="en",
                created_at="demo",
            )
            job.save(config.jobs_dir() / "demo-project")
            self.current_job = job
            return {"ok": True, "job": self._serialize_job()}
        except Exception as exc:
            return _err(exc)


# --------------------------------------------------------------------------
# Dev / browser server (same API over HTTP) — used for the live preview and
# for GUI-less testing. The shipped Windows app uses pywebview instead.
# --------------------------------------------------------------------------

def serve_dev(api: Api, host: str = "127.0.0.1", port: int = 8765) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    ui_dir = Path(__file__).parent / "ui"
    static_types = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                    ".js": "application/javascript; charset=utf-8"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet
            pass

        def _send(self, code: int, body: bytes, content_type: str):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                f = ui_dir / "index.html"
                self._send(200, f.read_bytes(), static_types[".html"]) if f.exists() else self._json(404, {"error": "ui missing"})
                return
            if path in ("/app.css", "/app.js"):
                f = ui_dir / path.lstrip("/")
                if f.exists():
                    self._send(200, f.read_bytes(), static_types[path[path.rfind("."):]])
                else:
                    self._json(404, {"error": "missing"})
                return
            if path == "/health":
                self._json(200, {"ok": True})
                return
            if path == "/download":
                info = api.get_output_file()
                p = Path(info.get("path", "")) if info.get("ok") else None
                if p and p.exists():
                    data = p.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Disposition", f'attachment; filename="{p.name}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self._json(404, {"ok": False, "error": "No rendered output yet"})
                return
            self._json(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            path = self.path.split("?")[0]
            if not path.startswith("/api/"):
                self._json(404, {"ok": False, "error": "not found"})
                return
            method = path[len("/api/"):]
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b"{}"
                args = json.loads(body.decode("utf-8") or "{}")
                if not isinstance(args, dict):
                    args = {"_args": args}
                fn = getattr(api, method, None)
                if fn is None or method.startswith("_"):
                    self._json(404, {"ok": False, "error": f"unknown method {method}"})
                    return
                result = fn(**args)
                if not isinstance(result, dict):
                    result = {"ok": True, "result": result}
                self._json(200, result)
            except Exception as exc:
                self._json(500, _err(exc))

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"AVSync dev server on http://{host}:{port} (demo={api.demo_mode})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
