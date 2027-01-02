"""Entry point.

Modes:
  avsync                      Desktop GUI (pywebview / Edge WebView2 on Windows)
  avsync --dev-server         Browser UI on http://127.0.0.1:8765 (preview/dev)
  avsync --demo               Same, with fake engines (no AI models needed)
  avsync --check              Print hardware detection + recommendation JSON
  avsync --cli-video VIDEO    Headless dubbing (transcribe + render, no review)

Windows users normally just double-click the app: the GUI opens and the
first-run wizard downloads the optional components they pick.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _ensure_frozen_console_streams() -> None:
    """Give PyInstaller's --noconsole build writable null streams.

    In a Windows GUI-subsystem exe Python may set stdout/stderr to None.
    Third-party progress bars (notably tqdm during HF downloads) then fail
    with ``NoneType.write`` even though the actual download is healthy.
    Source/dev runs keep their normal console streams untouched.
    """
    if not getattr(sys, "frozen", False):
        return
    for name in ("stdout", "stderr"):
        if getattr(sys, name, None) is None:
            setattr(sys, name, open(os.devnull, "w"))


def main(argv: list[str] | None = None) -> int:
    _ensure_frozen_console_streams()
    if os.environ.get("AVSYNC_TRACE"):
        # Diagnostic aid (support/CI): periodically dump all thread stacks
        # to stderr so a hung start shows exactly where it is stuck.
        # Inert unless AVSYNC_TRACE is set. A daemon thread is used on
        # purpose: faulthandler's own repeating timer is non-daemon and
        # would keep a finished/crashed process alive forever.
        import faulthandler
        import threading
        import time

        faulthandler.enable()

        def _trace_loop() -> None:
            while True:
                time.sleep(10)
                faulthandler.dump_traceback()

        threading.Thread(target=_trace_loop, daemon=True, name="avsync-trace").start()

    parser = argparse.ArgumentParser(prog="avsync", description="AI Video Audio Synchronizer")
    parser.add_argument("--gui", action="store_true", help="desktop GUI (default)")
    parser.add_argument("--dev-server", action="store_true", help="serve the UI in the browser")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--demo", action="store_true", help="fake engines (no model downloads)")
    parser.add_argument("--check", action="store_true", help="print hardware report and exit")
    parser.add_argument("--install-voice", metavar="VOICE_ID",
                        help="download + install one voice (catalog id, e.g. de_DE-thorsten-medium), then exit")
    parser.add_argument("--install-component", metavar="COMPONENT_ID",
                        help="download + install any catalog component (e.g. ffmpeg, asr-model), then exit")
    parser.add_argument("--synth-check", metavar="VOICE_ID", nargs="?", const="",
                        help="synthesize a test line with an installed voice and verify audible output, then exit")
    parser.add_argument("--kokoro-check", metavar="VOICE_ID", nargs="?", const="",
                        help="synthesize a test line with the Kokoro pack and verify audible output, then exit")
    parser.add_argument("--demucs-check", action="store_true",
                        help="separate a known test mix with Demucs and verify the music stem, then exit")
    parser.add_argument("--cli-video", metavar="VIDEO", help="transcribe + render a video headlessly")
    parser.add_argument("--cli-videos", nargs="+", metavar="VIDEO",
                        help="batch: transcribe + render several videos headlessly (no review)")
    parser.add_argument("--target", default="de", help="target language code (CLI mode)")
    parser.add_argument("--source", default="auto", help="source language or 'auto' (CLI mode)")
    parser.add_argument("--out", default="", help="output video path (CLI mode)")
    parser.add_argument("--profile", default="balanced", choices=["light", "balanced", "quality"])
    parser.add_argument("--background", default="voice_only", choices=["voice_only", "duck", "music"])
    parser.add_argument("--acceleration", choices=["cpu", "directml", "vulkan"], default=None,
                        help="Kokoro provider: CPU, Windows DirectML, or experimental Windows Vulkan/WebGPU")
    parser.add_argument("--vulkan-adapter", type=int, default=None, metavar="INDEX",
                        help="Dawn physical adapter index for the Vulkan/Kokoro prototype (default: 0)")
    args = parser.parse_args(argv)
    if args.vulkan_adapter is not None and args.vulkan_adapter < 0:
        parser.error("--vulkan-adapter must be a non-negative integer")

    # Absolute imports on purpose: PyInstaller runs this file as a
    # top-level __main__ without package context, where relative imports
    # fail ("attempted relative import with no known parent package").
    from avsync import config

    config.apply_env_defaults()
    demo = bool(args.demo or os.environ.get("AVSYNC_DEMO") == "1")

    if os.environ.get("AVSYNC_SMOKE_CHECK"):
        # CI smoke mode (used by the Windows GitHub runner): verify the
        # packaged exe starts, detects hardware, then exit BEFORE any GUI.
        import avsync as _pkg
        from avsync.hardware import detect_hardware, recommend_for

        _hw = detect_hardware()
        _rec = recommend_for(_hw.ram_total_mb, _hw.cpu_cores_logical)
        _report = {
            "version": _pkg.__version__,
            "executable": sys.argv[0],
            "hardware": _hw.to_dict(),
            "recommendation": _rec.to_dict(),
        }
        _out = config.app_data_dir() / "smoke-check.json"
        _out.parent.mkdir(parents=True, exist_ok=True)
        _out.write_text(json.dumps(_report, indent=2), encoding="utf-8")
        print(f"Smoke check written to {_out}")
        return 0

    if args.install_voice:
        return _run_install_voice(args.install_voice)

    if args.install_component:
        return _run_install_component(args.install_component, profile=args.profile)

    if args.synth_check is not None:
        return _run_synth_check(args.synth_check)

    if args.kokoro_check is not None:
        saved_settings = config.load_settings()
        return _run_kokoro_check(
            args.kokoro_check,
            acceleration=args.acceleration or saved_settings.acceleration,
            vulkan_adapter=(
                args.vulkan_adapter
                if args.vulkan_adapter is not None else saved_settings.vulkan_adapter
            ),
        )

    if args.demucs_check:
        return _run_demucs_check()

    if args.check:
        from avsync.acceleration import acceleration_status
        from avsync.hardware import detect_hardware, recommend_for

        hw = detect_hardware()
        rec = recommend_for(hw.ram_total_mb, hw.cpu_cores_logical)
        requested = args.acceleration or config.load_settings().acceleration
        print(json.dumps({
            "hardware": hw.to_dict(),
            "recommendation": rec.to_dict(),
            "acceleration": acceleration_status(hw, requested),
        }, indent=2))
        return 0

    if args.cli_videos:
        return _run_cli_batch(args, demo)

    if args.cli_video:
        return _run_cli(args, demo)

    from avsync.api import Api, serve_dev

    api = Api(demo_mode=demo)

    if args.dev_server:
        serve_dev(api, host=args.host, port=args.port)
        return 0

    # Desktop GUI via pywebview (WebView2 on Windows — no bundled Chromium).
    try:
        import webview
    except Exception:
        print(
            "Desktop GUI unavailable (pywebview not installed).\n"
            "Falling back to the browser UI at http://127.0.0.1:8765 — "
            "install the GUI extra with: pip install \"avsync[gui]\""
        )
        serve_dev(api, host="127.0.0.1", port=8765)
        return 0

    ui_index = Path(__file__).parent / "ui" / "index.html"
    window = webview.create_window(
        "AVSync — AI Video Audio Synchronizer",
        str(ui_index),
        js_api=api,
        width=1180,
        height=800,
        min_size=(920, 620),
    )
    api.window = window
    webview.start(debug=demo)
    return 0


def _install_component_headless(comp, ctx, report_name: str, report_fields: dict,
                                files_dir) -> int:
    """Shared headless install flow: status -> download -> mark -> JSON report.

    Returns 0 on success (or already installed), 1 on install failure.
    The unknown-component case (2) is handled by the callers.
    """
    import threading

    from avsync import catalog, config

    report_path = config.app_data_dir() / report_name

    def _write_report(ok: bool, error: str = "", exc: Exception | None = None) -> None:
        files = sorted(p.name for p in files_dir.glob("*")) if files_dir and files_dir.exists() else []
        _report = {**report_fields, "ok": ok, "error": error, "files": files}
        if exc is not None:
            import traceback

            _report["traceback"] = "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(_report, indent=2), encoding="utf-8")
        print(json.dumps(_report, indent=2))

    status = catalog.component_status(comp, ctx)
    if status["installed"]:
        print(f"Component {comp.id} is already installed.")
        _write_report(True)
        return 0

    def _progress(cid: str, frac, msg: str) -> None:
        pct = "  …  " if frac is None else f"{frac * 100:5.1f}%"
        print(f"[{cid}] {pct}  {msg}", flush=True)

    manager = catalog.DownloadManager(progress=_progress, cancel=threading.Event())
    try:
        path = manager.install(comp, ctx)
        config.mark_component_installed(comp.id, path)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        print(f"\nInstall failed for {comp.id}: {msg}", file=sys.stderr)
        _write_report(False, msg, exc)
        return 1
    print(f"\nComponent {comp.id} installed to {path or files_dir}")
    _write_report(True)
    return 0


def _run_install_voice(voice_id: str) -> int:
    """Headless voice download through the same catalog path as the wizard.

    Used by the Windows CI job to prove the real download/extract/flatten
    pipeline works in the packaged exe, and handy for scripting installs.
    """
    from avsync import catalog, config

    ctx = catalog.DownloadContext(target_lang="de", profile="balanced")
    comp = catalog.component_by_id(f"voice-{voice_id}", ctx)
    if comp is None:
        print(f"Unknown voice id: {voice_id!r}", file=sys.stderr)
        print("Known ids:", ", ".join(v.id for v in catalog.ALL_VOICES), file=sys.stderr)
        return 2
    return _install_component_headless(
        comp, ctx, "install-voice.json", {"voice_id": voice_id},
        files_dir=config.voices_dir() / voice_id,
    )


def _run_install_component(component_id: str, profile: str = "balanced") -> int:
    """Headless install of any catalog component (ffmpeg, asr-model, ...).

    The Windows CI job uses this to stage the real ffmpeg binary and the
    profile-selected Whisper model through the exact wizard paths before
    the end-to-end dubbing proof. Writes install-component.json.
    """
    from avsync import catalog, config

    # Match Api._ctx()/Pipeline: an empty settings override means the
    # selected profile's model, not DownloadContext's balanced default.
    ctx = catalog.DownloadContext(
        target_lang="de", profile=profile,
        whisper_model=catalog.PROFILE_INFO[profile]["whisper_model"],
    )
    comp = catalog.component_by_id(component_id, ctx)
    if comp is None:
        print(f"Unknown component id: {component_id!r}", file=sys.stderr)
        print("Known ids:", ", ".join(c.id for c in catalog.all_components(ctx)), file=sys.stderr)
        return 2
    if comp.id == "ffmpeg":
        files_dir = config.components_dir() / "ffmpeg"
    elif comp.id == "asr-model":
        files_dir = config.hf_cache_dir() / "hub"
    elif comp.id == "demucs-pack":
        files_dir = config.components_dir() / "demucs"
    else:
        files_dir = None
    return _install_component_headless(
        comp, ctx, "install-component.json", {"component_id": comp.id},
        files_dir=files_dir,
    )


def _run_synth_check(voice_id: str) -> int:
    """End-to-end proof that a real voice synthesizes audible speech.

    Writes synth-check.json next to the other reports in app-data and
    returns 0 only if speech was produced (duration + non-silent RMS).
    Used by the Windows CI job against the packaged exe.
    """
    import numpy as np

    from avsync import catalog, config
    from avsync.emotion import read_wav_pcm16
    from avsync.engines import SherpaPiperTts

    report: dict = {"ok": False, "voice_id": voice_id}
    try:
        tts = SherpaPiperTts(threads=2)
        candidates = [voice_id] if voice_id else [
            v.id for v in catalog.ALL_VOICES
            if v.engine == "piper" and tts.available(v.id)
        ]
        chosen = next((v for v in candidates if tts.available(v)), None)
        if chosen is None:
            raise RuntimeError(
                "No installed Piper voice found. "
                "Install one first, e.g.: avsync --install-voice de_DE-thorsten-medium"
            )
        report["voice_id"] = chosen
        out_path = str(config.app_data_dir() / "synth-check.wav")
        duration = tts.synth("Hello, this is a test of the voice.", chosen, 1.0, out_path)
        samples, sr = read_wav_pcm16(out_path)
        # read_wav_pcm16 returns raw int16; normalize before squaring
        # (int16**2 would overflow to NaN in float conversion downstream).
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1) / 32768.0
        rms = float(np.sqrt(np.mean(np.square(pcm)))) if len(pcm) else 0.0
        report.update({
            "duration_s": round(float(duration), 3),
            "sample_rate": int(sr),
            "rms": round(rms, 5),
            "wav": out_path,
        })
        report["ok"] = bool(duration >= 0.3 and rms > 0.01)
        if not report["ok"]:
            report["error"] = "synthesized audio is silent or too short"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    out = config.app_data_dir() / "synth-check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def _kokoro_decision_fields(tts, requested: str) -> tuple[dict, bool, bool]:
    """Return the final decision and accelerator/fallback classifications."""
    try:
        decision = dict(tts.last_decision or {})
    except (TypeError, ValueError):
        return {}, False, False
    if not decision:
        return decision, False, False
    from avsync.acceleration import VULKAN_PROVIDER

    actual = decision.get("actual_providers", []) or []
    if not isinstance(actual, (list, tuple, set)):
        actual = [actual]
    used_vulkan = bool(
        requested == "vulkan"
        and decision.get("requested") == "vulkan"
        and decision.get("active") is True
        and not decision.get("fallback_from")
        and VULKAN_PROVIDER in actual
    )
    # ``active=false`` can also mean that model initialization failed before
    # any CPU retry was attempted.  Only the recorded fallback transition is
    # evidence that the CPU fallback was actually used.
    used_cpu_fallback = bool(
        requested in ("vulkan", "directml")
        and decision.get("fallback_from") == requested
    )
    return decision, used_vulkan, used_cpu_fallback


def _run_kokoro_check(voice_id: str, acceleration: str = "cpu",
                      vulkan_adapter: int = 0) -> int:
    """End-to-end proof that the Kokoro pack synthesizes audible speech.

    Writes kokoro-check.json next to the other reports in app-data and
    returns 0 only if speech was produced (duration + non-silent RMS).
    ``ok`` is an audio proof only; the Vulkan/fallback fields separately
    classify the final execution decision.  Used by Windows CI and the
    hardware spike against the packaged exe.
    """
    import numpy as np

    from avsync import catalog, config
    from avsync.emotion import read_wav_pcm16
    from avsync.engines import KokoroTts

    report: dict = {
        "ok": False,
        "voice_id": voice_id,
        "vulkan_session_used": False,
        "cpu_fallback_used": False,
        "validation": "hardware_required" if acceleration == "vulkan" else "not_applicable",
    }
    tts = None

    def refresh_acceleration() -> None:
        if tts is None:
            return
        decision, used_vulkan, used_fallback = _kokoro_decision_fields(tts, acceleration)
        report["acceleration"] = decision or {"requested": acceleration}
        report["vulkan_session_used"] = used_vulkan
        report["cpu_fallback_used"] = used_fallback

    try:
        tts = KokoroTts(
            acceleration=acceleration, vulkan_adapter=vulkan_adapter
        )
        if not tts.available():
            raise RuntimeError(
                "Kokoro pack is not downloaded. Install it first, e.g.: "
                "avsync --install-component kokoro-pack"
            )
        candidates = [voice_id] if voice_id else [
            v.id for v in catalog.ALL_VOICES if v.engine == "kokoro"
        ]
        chosen = candidates[0] if candidates else "af_heart"
        report["voice_id"] = chosen
        report["acceleration"] = tts.last_decision or {"requested": acceleration}
        out_path = str(config.app_data_dir() / "kokoro-check.wav")
        duration = tts.synth("Hello, this is a test of the voice.", chosen, 1.0, out_path)
        refresh_acceleration()
        samples, sr = read_wav_pcm16(out_path)
        # read_wav_pcm16 returns raw int16; normalize before squaring.
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1) / 32768.0
        rms = float(np.sqrt(np.mean(np.square(pcm)))) if len(pcm) else 0.0
        report.update({
            "duration_s": round(float(duration), 3),
            "sample_rate": int(sr),
            "rms": round(rms, 5),
            "wav": out_path,
        })
        report["ok"] = bool(duration >= 0.3 and rms > 0.01)
        if not report["ok"]:
            report["error"] = "synthesized audio is silent or too short"
    except Exception as exc:
        refresh_acceleration()
        report["error"] = f"{type(exc).__name__}: {exc}"
    out = config.app_data_dir() / "kokoro-check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def _run_demucs_check() -> int:
    """Prove real Demucs separation inside this build.

    A short, deterministic 48 kHz mix is separated through the same
    ``DemucsSeparator`` used by the pipeline.  The report is written to
    app-data for the Windows CI job; success requires a stereo, non-silent
    music stem with the input's native rate and duration.
    """
    import wave

    import numpy as np

    from avsync import config
    from avsync.emotion import read_wav_pcm16
    from avsync.engines import DemucsSeparator, _write_wav_stereo

    report: dict = {"ok": False, "model": "htdemucs"}
    try:
        separator = DemucsSeparator()
        if not separator.available():
            raise RuntimeError(
                "Demucs model pack is not downloaded. Install it first with: "
                "avsync --install-component demucs-pack"
            )

        sample_rate = 48000  # pipeline's original_48k.wav rate on purpose
        duration_s = 2.0
        count = int(sample_rate * duration_s)
        t = np.arange(count, dtype=np.float32) / sample_rate
        bass = 0.22 * np.sin(2 * np.pi * 110 * t)
        other = 0.08 * np.sin(2 * np.pi * 440 * t) + 0.04 * np.sin(2 * np.pi * 1200 * t)
        # A little deterministic noise gives the separation a music-like
        # component instead of relying on pure sine waves alone.
        noise = np.random.default_rng(7).standard_normal(count).astype(np.float32) * 0.015
        voice = np.zeros(count, dtype=np.float32)
        for start in (0.2, 0.8, 1.4):
            mask = (t >= start) & (t < start + 0.2)
            voice[mask] = 0.18 * np.sin(2 * np.pi * 750 * t[mask]) * np.sin(
                np.pi * (t[mask] - start) / 0.2
            )
        mix = np.stack([bass + other + noise + voice, bass + other + noise + voice]).astype(np.float32)

        app_dir = config.app_data_dir()
        app_dir.mkdir(parents=True, exist_ok=True)
        input_path = str(app_dir / "demucs-check-in.wav")
        output_path = str(app_dir / "demucs-check-out.wav")
        _write_wav_stereo(input_path, mix, sample_rate)
        separator.separate_to_music(input_path, output_path)

        samples, output_sr = read_wav_pcm16(output_path)
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1) / 32768.0
        rms = float(np.sqrt(np.mean(np.square(pcm)))) if len(pcm) else 0.0
        output_duration = len(pcm) / output_sr if output_sr else 0.0
        with wave.open(output_path, "rb") as wf:
            channels = int(wf.getnchannels())
        report.update({
            "input_sample_rate": sample_rate,
            "sample_rate": int(output_sr),
            "duration_in_s": round(duration_s, 3),
            "duration_out_s": round(output_duration, 3),
            "channels": channels,
            "rms": round(rms, 5),
            "wav_in": input_path,
            "wav_out": output_path,
        })
        report["ok"] = bool(
            output_sr == sample_rate
            and channels == 2
            and abs(output_duration - duration_s) <= 0.25
            and rms > 0.0001
        )
        if not report["ok"]:
            report["error"] = "music stem failed rate/duration/channel/RMS verification"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"

    out = config.app_data_dir() / "demucs-check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def _cli_cfg(args, demo: bool, settings, video_path: str, output_path: str = ""):
    """JobConfig for headless CLI runs (single video and batch share this)."""
    from avsync.pipeline import default_output_path
    from avsync.segments import JobConfig
    from avsync.acceleration import validate_vulkan_adapter

    return JobConfig(
        video_path=video_path,
        output_path=output_path or default_output_path(video_path, args.target),
        source_lang=args.source,
        target_lang=args.target,
        profile=args.profile,
        background_mode=args.background,
        embed_subtitles=True,
        translator=settings.translator,
        emotion_hd=True,
        diarization=True,
        threads=settings.threads,
        loudness_lufs=settings.loudness_lufs,
        whisper_model=settings.whisper_model,
        acceleration=getattr(args, "acceleration", None) or settings.acceleration,
        vulkan_adapter=validate_vulkan_adapter(
            args.vulkan_adapter
            if getattr(args, "vulkan_adapter", None) is not None
            else settings.vulkan_adapter
        ),
        demo_mode=demo,
        calibrated_cps=dict(settings.calibrated_cps or {}),
    )


def _run_cli(args, demo: bool) -> int:
    from avsync.api import Api
    from avsync.pipeline import Pipeline, PipelineCancelled

    settings = Api(demo_mode=demo).settings
    cfg = _cli_cfg(args, demo, settings, args.cli_video, args.out)

    def progress(stage: str, frac: float, msg: str) -> None:
        print(f"[{stage}] {frac * 100:5.1f}%  {msg}", flush=True)

    pipeline = Pipeline(progress=progress, log=lambda m: None)
    try:
        job = pipeline.transcribe_phase(cfg)
        print(f"\n{len(job.segments)} lines transcribed. Rendering…")
        out = pipeline.render_phase(job)
        if pipeline.calibrations:
            from avsync import config as _config

            def merge_calibrations(current):
                current.calibrated_cps = {
                    **(current.calibrated_cps or {}), **pipeline.calibrations
                }
                current.demo_mode = current.demo_mode or demo
                return current

            settings = _config.update_settings(merge_calibrations)
        print(f"\nDone: {out}")
        return 0
    except PipelineCancelled:
        print("\nCancelled.")
        return 130
    except Exception as exc:
        import traceback

        traceback.print_exc()  # full TB on stderr: CI diagnosis depends on it
        print(f"\nFailed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def _run_cli_batch(args, demo: bool) -> int:
    """--cli-videos: dub several videos sequentially (no review step).

    Writes batch-report.json next to the other headless reports and exits
    0 (all done), 1 (some failed) or 130 (cancelled).
    """
    from avsync import config as _config
    from avsync.api import Api
    from avsync.batch import BatchItem, BatchRunner
    from avsync.pipeline import Pipeline

    if args.out:
        print("Warning: --out is ignored in batch mode; each video gets its "
              "default output name.", file=sys.stderr)
    settings = Api(demo_mode=demo).settings
    items = [BatchItem(video_path=p) for p in args.cli_videos]
    total = len(items)
    positions = {id(it): i + 1 for i, it in enumerate(items)}

    def progress(stage: str, frac: float, msg: str) -> None:
        print(f"[{stage}] {frac * 100:5.1f}%  {msg}", flush=True)

    def on_update(item: BatchItem) -> None:
        extra = item.detail or item.error
        suffix = f" — {extra}" if extra else ""
        print(f"[batch] {positions[id(item)]}/{total} {item.name}: {item.status}{suffix}",
              flush=True)

    runner = BatchRunner(
        items,
        make_cfg=lambda item: _cli_cfg(args, demo, settings, item.video_path),
        make_pipeline=lambda: Pipeline(progress=progress, log=lambda m: None),
        on_update=on_update,
    )
    runner.run()

    calibration_error = None
    if runner.calibrations:
        def merge_calibrations(current):
            current.calibrated_cps = {
                **(current.calibrated_cps or {}), **runner.calibrations
            }
            current.demo_mode = current.demo_mode or demo
            return current

        try:
            settings = _config.update_settings(merge_calibrations)
        except Exception as exc:
            calibration_error = f"{type(exc).__name__}: {exc}"
            print(f"\nBatch calibration save failed: {calibration_error}",
                  file=sys.stderr)

    report = {
        "ok": runner.ok,
        "total": total,
        "done": runner.count("done"),
        "failed": runner.count("failed"),
        "cancelled": runner.count("cancelled"),
        "items": [it.to_dict() for it in items],
    }
    if calibration_error:
        report["ok"] = False
        report["error"] = calibration_error
    report_path = _config.app_data_dir() / "batch-report.json"
    try:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"Warning: could not write batch report: {exc}", file=sys.stderr)

    print(f"\nBatch finished: {report['done']}/{total} dubbed, "
          f"{report['failed']} failed, {report['cancelled']} cancelled. "
          f"Report: {report_path}", flush=True)
    if calibration_error:
        return 1
    if report["cancelled"]:
        return 130
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
