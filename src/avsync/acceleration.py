"""Opt-in DirectML policy for the optional Kokoro engine.

DirectML is deliberately not a global ONNX Runtime switch.  It is only used
when the user asks for it, the Windows host has enough RAM and a detected
integrated GPU, and the installed runtime actually exposes the provider.
Whisper, Piper, SenseVoice and Demucs stay on their existing CPU paths.
"""

from __future__ import annotations

import importlib.metadata
import sys
from typing import Iterable

CPU_PROVIDER = "CPUExecutionProvider"
DIRECTML_PROVIDER = "DmlExecutionProvider"
MIN_DIRECTML_RAM_MB = 16 * 1024
# DirectML 1.24 added the int8 ConvInteger CPU kernels needed by Kokoro.
# Its Python wheels start at CPython 3.11; older Python keeps the plain CPU
# runtime rather than replacing it with an incompatible accelerator build.
MIN_DIRECTML_PYTHON = (3, 11)


def normalize_acceleration(value) -> str:
    """Keep settings/job files forward-compatible with unknown values."""
    return "directml" if value == "directml" else "cpu"


def _available_providers() -> list[str]:
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:
        return []


def _runtime_installed(providers: Iterable[str] | None = None) -> bool:
    if providers is not None and DIRECTML_PROVIDER in providers:
        return True
    try:
        importlib.metadata.distribution("onnxruntime-directml")
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def directml_status(hardware, requested: str = "cpu",
                    available_providers: Iterable[str] | None = None) -> dict:
    """Return a JSON-friendly description of the requested acceleration.

    ``available_providers`` is injectable for tests and for callers that have
    already loaded ONNX Runtime.  Importing ONNX Runtime is avoided on the
    normal CPU path unless a DirectML distribution is installed.
    """
    requested = normalize_acceleration(requested)
    providers = list(available_providers) if available_providers is not None else None
    runtime = _runtime_installed(providers)
    if providers is None and runtime:
        providers = _available_providers()
    provider_available = bool(providers and DIRECTML_PROVIDER in providers)

    windows = sys.platform.startswith("win")
    python_supported = sys.version_info >= MIN_DIRECTML_PYTHON
    ram_mb = int(getattr(hardware, "ram_total_mb", 0) or 0)
    integrated = bool(getattr(hardware, "gpu_is_integrated", False))
    eligible = (
        windows and python_supported and ram_mb >= MIN_DIRECTML_RAM_MB and integrated
    )

    if not windows:
        hardware_reason = "DirectML is available only on Windows."
    elif not python_supported:
        hardware_reason = "DirectML for Kokoro requires Python 3.11+; using CPU."
    elif ram_mb < MIN_DIRECTML_RAM_MB:
        hardware_reason = "DirectML for Kokoro needs at least 16 GB RAM."
    elif not integrated:
        hardware_reason = "No integrated GPU was confidently detected; DirectML stays off."
    else:
        hardware_reason = ""

    active = requested == "directml" and eligible and provider_available
    if requested == "directml" and not active:
        if not eligible:
            reason = hardware_reason
        elif not runtime:
            reason = "The DirectML runtime is not installed; using CPU."
        elif not provider_available:
            reason = "DirectML is not available in this ONNX Runtime build; using CPU."
        else:
            reason = "DirectML could not be enabled; using CPU."
    elif active:
        reason = "DirectML is enabled for Kokoro; CPU fallback remains available."
    elif eligible and provider_available:
        reason = "CPU mode (default). DirectML can be enabled for Kokoro optionally."
    else:
        reason = hardware_reason or "CPU mode (default)."

    return {
        "requested": requested,
        "eligible": eligible,
        "runtime_installed": runtime,
        "provider_available": provider_available,
        "active": active,
        "providers": [DIRECTML_PROVIDER, CPU_PROVIDER] if active else [CPU_PROVIDER],
        "message": reason,
    }


def provider_decision(requested: str, hardware=None,
                      available_providers: Iterable[str] | None = None) -> dict:
    """Resolve providers for an engine, always retaining a CPU fallback."""
    if hardware is None:
        # Detection is only needed for an explicit DirectML request.  The
        # normal CPU path must not pay the GPU-registry startup cost.
        if normalize_acceleration(requested) == "directml":
            from .hardware import detect_hardware

            hardware = detect_hardware()
        else:
            hardware = None
    return directml_status(hardware, requested, available_providers)
