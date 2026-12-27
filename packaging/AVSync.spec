# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Windows app (onedir, no console).

Build on Windows:  packaging\\build_windows.bat   (or see README)
collect_all() pulls the native libraries/data of the AI runtimes
(ctranslate2, sherpa-onnx, faster-whisper, Argos) and pywebview.
Models/voices are NOT bundled — the first-run wizard downloads them.

NOTE: All paths are resolved against SPECPATH (the directory containing
this file). PyInstaller >= 6 resolves relative spec paths against the
spec directory, not the process CWD, so "src/..." would silently point
to packaging/src/... and the build would fail.
"""

import os

from PyInstaller.utils.hooks import collect_all

SPEC_DIR = os.path.abspath(SPECPATH)                           # .../packaging
REPO_ROOT = os.path.dirname(SPEC_DIR)                          # repo root
SRC_DIR = os.path.join(REPO_ROOT, "src")
ENTRY = os.path.join(SRC_DIR, "avsync", "__main__.py")
UI_DIR = os.path.join(SRC_DIR, "avsync", "ui")
SIDECAR = os.path.join(SRC_DIR, "avsync", "chatterbox_sidecar.py")

datas = []
binaries = []
hiddenimports = [
    "avsync.api", "avsync.pipeline", "avsync.engines", "avsync.catalog",
    "avsync.emotion", "avsync.media", "avsync.timefit", "avsync.segments",
    "avsync.hardware", "avsync.config", "avsync.presets", "avsync.acceleration",
]

for pkg in (
    "faster_whisper", "ctranslate2", "sherpa_onnx", "onnxruntime",
    "sentencepiece", "sacremoses", "espeakng_loader", "phonemizer",
    "pywebview", "kokoro_onnx", "demucs_onnx", "soundfile", "_soundfile_data", "soxr",
    # demucs-onnx imports these lazily for model downloads/resampling;
    # newer HF Hub versions can use the native Xet loader for large files.
    "huggingface_hub", "hf_xet", "tqdm",
):
    try:
        d, b, h = collect_all(pkg)
        if pkg == "demucs_onnx":
            # Exporting a new model is a development-only extra and pulls
            # in torch.  The app only needs inference, not the exporter.
            h = [name for name in h if not name.startswith("demucs_onnx.export")]
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as exc:  # pragma: no cover - build-time only
        print(f"WARN: collect_all({pkg}) failed: {exc}")

datas += [(UI_DIR, "avsync/ui")]
# The Chatterbox sidecar is launched as a real file by a sidecar venv
# python (see engines.ChatterboxTts), so it must exist on disk in the bundle.
if os.path.exists(SIDECAR):
    datas += [(SIDECAR, "avsync")]

a = Analysis(
    [ENTRY],
    pathex=[SRC_DIR],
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
