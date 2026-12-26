# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Windows app (onedir, no console).

Build on Windows:  packaging\build_windows.bat   (or see README)
collect_all() pulls the native libraries/data of the AI runtimes
(ctranslate2, sherpa-onnx, faster-whisper, Argos) and pywebview.
Models/voices are NOT bundled — the first-run wizard downloads them.
"""

from PyInstaller.utils.hooks import collect_all

datas = []
binaries = []
hiddenimports = [
    "avsync.api", "avsync.pipeline", "avsync.engines", "avsync.catalog",
    "avsync.emotion", "avsync.media", "avsync.timefit", "avsync.segments",
    "avsync.hardware", "avsync.config",
]

for pkg in ("faster_whisper", "ctranslate2", "sherpa_onnx", "argostranslate", "pywebview"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as exc:  # pragma: no cover - build-time only
        print(f"WARN: collect_all({pkg}) failed: {exc}")

datas += [("src/avsync/ui", "avsync/ui")]

a = Analysis(
    ["src/avsync/__main__.py"],
    pathex=["src"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["torch", "tensorflow", "tkinter"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AVSync",
    console=False,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="AVSync",
)
