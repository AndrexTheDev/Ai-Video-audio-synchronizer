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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="avsync", description="AI Video Audio Synchronizer")
    parser.add_argument("--gui", action="store_true", help="desktop GUI (default)")
    parser.add_argument("--dev-server", action="store_true", help="serve the UI in the browser")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--demo", action="store_true", help="fake engines (no model downloads)")
    parser.add_argument("--check", action="store_true", help="print hardware report and exit")
    parser.add_argument("--cli-video", metavar="VIDEO", help="transcribe + render a video headlessly")
    parser.add_argument("--target", default="de", help="target language code (CLI mode)")
    parser.add_argument("--source", default="auto", help="source language or 'auto' (CLI mode)")
    parser.add_argument("--out", default="", help="output video path (CLI mode)")
    parser.add_argument("--profile", default="balanced", choices=["light", "balanced", "quality"])
    parser.add_argument("--background", default="voice_only", choices=["voice_only", "duck", "music"])
    args = parser.parse_args(argv)

    from . import config

    config.apply_env_defaults()
    demo = bool(args.demo or os.environ.get("AVSYNC_DEMO") == "1")

    if os.environ.get("AVSYNC_SMOKE_CHECK"):
        # CI smoke mode (used by the Windows GitHub runner): verify the
        # packaged exe starts, detects hardware, then exit BEFORE any GUI.
        import avsync as _pkg
        from .hardware import detect_hardware, recommend_for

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

    if args.check:
        from .hardware import detect_hardware, recommend_for

        hw = detect_hardware()
        rec = recommend_for(hw.ram_total_mb, hw.cpu_cores_logical)
        print(json.dumps({"hardware": hw.to_dict(), "recommendation": rec.to_dict()}, indent=2))
        return 0

    if args.cli_video:
        return _run_cli(args, demo)

    from .api import Api, serve_dev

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


def _run_cli(args, demo: bool) -> int:
    from .api import Api
    from .pipeline import Pipeline, PipelineCancelled, default_output_path
    from .segments import JobConfig

    settings = Api(demo_mode=demo).settings
    cfg = JobConfig(
        video_path=args.cli_video,
        output_path=args.out or default_output_path(args.cli_video, args.target),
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
        demo_mode=demo,
    )

    def progress(stage: str, frac: float, msg: str) -> None:
        print(f"[{stage}] {frac * 100:5.1f}%  {msg}", flush=True)

    pipeline = Pipeline(progress=progress, log=lambda m: None)
    try:
        job = pipeline.transcribe_phase(cfg)
        print(f"\n{len(job.segments)} lines transcribed. Rendering…")
        out = pipeline.render_phase(job)
        if pipeline.calibrations:
            from . import config as _config

            settings.calibrated_cps = {**(settings.calibrated_cps or {}), **pipeline.calibrations}
            _config.save_settings(settings)
        print(f"\nDone: {out}")
        return 0
    except PipelineCancelled:
        print("\nCancelled.")
        return 130
    except Exception as exc:
        print(f"\nFailed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
