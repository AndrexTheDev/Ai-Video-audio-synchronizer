"""Opt-in accelerator policy for the optional Kokoro engine.

DirectML and the experimental Vulkan/WebGPU route are deliberately not global
ONNX Runtime switches.  They are used only when the user explicitly asks for
them, on a conservatively eligible Windows host, with CPU as the fallback.
Whisper, Piper, SenseVoice and Demucs stay on their existing CPU paths.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import re
import sys
import threading
from typing import Iterable

CPU_PROVIDER = "CPUExecutionProvider"
DIRECTML_PROVIDER = "DmlExecutionProvider"
VULKAN_PROVIDER = "WebGpuExecutionProvider"
MIN_DIRECTML_RAM_MB = 16 * 1024
MIN_VULKAN_RAM_MB = MIN_DIRECTML_RAM_MB
MIN_VULKAN_PYTHON = (3, 11)
MIN_VULKAN_ORT = (1, 24, 4)
VULKAN_DISTRIBUTION = "onnxruntime-ep-webgpu"
VULKAN_BACKEND = "Vulkan"
VULKAN_BACKEND_OPTION = "dawnBackendType"
VULKAN_ADAPTER_OPTION = "adapterIndex"

# Plugin registration is process-wide in ONNX Runtime.  Serialize registration
# and device discovery because the GUI and a render thread can request status
# at roughly the same time.
_WEBGPU_LOCK = threading.Lock()
_WEBGPU_REGISTERED = False
# DirectML 1.24 added the int8 ConvInteger CPU kernels needed by Kokoro.
# Its Python wheels start at CPython 3.11; older Python keeps the plain CPU
# runtime rather than replacing it with an incompatible accelerator build.
MIN_DIRECTML_PYTHON = (3, 11)


def normalize_acceleration(value) -> str:
    """Keep settings/job files forward-compatible with unknown values."""
    return value if value in ("directml", "vulkan") else "cpu"


def validate_vulkan_adapter(value) -> int:
    """Validate an explicitly supplied Dawn adapter index."""
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        raise ValueError("Vulkan adapterIndex must be a non-negative integer.")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError("Vulkan adapterIndex must be a non-negative integer.")
    try:
        index = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Vulkan adapterIndex must be a non-negative integer.") from exc
    if index < 0:
        raise ValueError("Vulkan adapterIndex must be a non-negative integer.")
    return index


def normalize_vulkan_adapter(value) -> int:
    """Return a safe adapter index when loading old or damaged settings."""
    try:
        return validate_vulkan_adapter(value)
    except ValueError:
        return 0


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
    if requested == "vulkan":
        return vulkan_status(hardware, requested)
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


def _version_tuple(value) -> tuple[int, int, int]:
    match = re.match(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?", str(value or ""))
    if not match:
        return (0, 0, 0)
    return tuple(int(part or 0) for part in match.groups())


def _onnxruntime_version() -> str:
    try:
        import onnxruntime as ort

        version = str(getattr(ort, "__version__", "") or "")
        if version:
            return version
    except Exception:
        pass
    for distribution in ("onnxruntime", "onnxruntime-directml"):
        try:
            return importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
    return ""


def _vulkan_runtime_installed() -> bool:
    try:
        importlib.metadata.distribution(VULKAN_DISTRIBUTION)
        return True
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        return importlib.util.find_spec("onnxruntime_ep_webgpu") is not None
    except (ImportError, ValueError):
        return False


def _webgpu_device_probe() -> list:
    """Register the official plugin once and return its EP devices.

    Native ``OrtEpDevice`` objects are returned only to the session builder;
    they are never included in JSON status responses.
    """
    global _WEBGPU_REGISTERED

    import onnxruntime as ort
    import onnxruntime_ep_webgpu as webgpu_ep

    register = getattr(ort, "register_execution_provider_library", None)
    get_devices = getattr(ort, "get_ep_devices", None)
    if register is None or get_devices is None:
        raise RuntimeError("This ONNX Runtime does not support WebGPU plugin devices.")

    with _WEBGPU_LOCK:
        if not _WEBGPU_REGISTERED:
            register("avsync_webgpu", webgpu_ep.get_library_path())
            _WEBGPU_REGISTERED = True
        devices = list(get_devices())

    ep_name = webgpu_ep.get_ep_name()
    return [device for device in devices if getattr(device, "ep_name", "") == ep_name]


def vulkan_status(hardware=None, requested: str = "vulkan",
                  runtime_version: str | None = None) -> dict:
    """Describe the experimental Windows Vulkan/WebGPU Kokoro path.

    Device discovery happens only for an explicit Vulkan request.  ``active``
    means that the requested session can be attempted; it is not a claim that
    Vulkan inference has been validated on the host.
    """
    requested = normalize_acceleration(requested)
    if requested != "vulkan":
        return directml_status(hardware, requested)

    windows = sys.platform.startswith("win")
    python_supported = sys.version_info >= MIN_VULKAN_PYTHON
    if hardware is None and windows:
        from .hardware import detect_hardware

        hardware = detect_hardware()
    ram_mb = int(getattr(hardware, "ram_total_mb", 0) or 0)
    integrated = bool(getattr(hardware, "gpu_is_integrated", False))
    hardware_eligible = (
        windows and ram_mb >= MIN_VULKAN_RAM_MB and integrated
    )

    version = runtime_version or _onnxruntime_version()
    ort_supported = _version_tuple(version) >= MIN_VULKAN_ORT
    runtime_installed = _vulkan_runtime_installed()
    # The two distributions share the onnxruntime import path.  Refuse a
    # mixed installation rather than risking a silently replaced runtime.
    runtime_conflict = _runtime_installed()
    eligible = (
        hardware_eligible and python_supported and ort_supported
        and not runtime_conflict
    )

    devices: list = []
    probe_error = ""
    if eligible and runtime_installed:
        try:
            devices = _physical_vulkan_devices(_webgpu_device_probe())
        except Exception as exc:  # status must remain JSON-friendly and non-fatal
            probe_error = str(exc) or type(exc).__name__
    provider_available = bool(devices)
    active = eligible and runtime_installed and provider_available

    if not windows:
        reason = "Vulkan/WebGPU for Kokoro is Windows-only in this prototype; using CPU."
    elif not python_supported:
        reason = "Vulkan/WebGPU for Kokoro requires Python 3.11+; using CPU."
    elif ram_mb < MIN_VULKAN_RAM_MB:
        reason = "Vulkan/WebGPU for Kokoro needs at least 16 GB RAM; using CPU."
    elif not integrated:
        reason = "No integrated GPU was confidently detected; Vulkan/WebGPU stays off."
    elif runtime_conflict:
        reason = "DirectML and Vulkan runtimes cannot be mixed; use a separate environment and CPU."
    elif not runtime_installed:
        reason = "The Vulkan/WebGPU runtime is not installed; using CPU. Install avsync[vulkan]."
    elif not ort_supported:
        reason = "Vulkan/WebGPU for Kokoro requires ONNX Runtime 1.24.4+; using CPU."
    elif probe_error:
        reason = f"Vulkan/WebGPU could not be initialized ({probe_error}); using CPU."
    elif not provider_available:
        reason = "No Vulkan/WebGPU adapter was detected; using CPU."
    else:
        reason = "Vulkan/WebGPU requested for Kokoro; CPU fallback remains available. Hardware validation is still required."

    return {
        "requested": requested,
        "eligible": eligible,
        "hardware_eligible": hardware_eligible,
        "runtime_installed": runtime_installed,
        "runtime_conflict": runtime_conflict,
        "ort_version": version,
        "provider_available": provider_available,
        "active": active,
        "device_count": len(devices),
        "ep_devices": [
            _vulkan_device_description(device, index)
            for index, device in enumerate(devices)
        ],
        "adapter_mapping": "unverified",
        "providers": [VULKAN_PROVIDER, CPU_PROVIDER] if active else [CPU_PROVIDER],
        "attempt_providers": [VULKAN_PROVIDER] if active else [],
        "fallback_providers": [CPU_PROVIDER],
        "cpu_fallback": "explicit_retry",
        "backend": VULKAN_BACKEND,
        "backend_requested": VULKAN_BACKEND,
        "validation": "hardware_required",
        "message": reason,
        "probe_error": probe_error,
    }


def acceleration_status(hardware, requested: str = "cpu",
                        available_providers: Iterable[str] | None = None) -> dict:
    """Unified JSON-friendly status for CPU, DirectML, or Vulkan/WebGPU."""
    requested = normalize_acceleration(requested)
    if requested == "vulkan":
        return vulkan_status(hardware, requested)
    return directml_status(hardware, requested, available_providers)


def _physical_vulkan_devices(devices: Iterable) -> list:
    """Exclude virtual/compile-only devices from the inference candidates."""
    physical = []
    for device in devices:
        try:
            hardware = getattr(device, "device", None)
            metadata = getattr(hardware, "metadata", None) or {}
            is_virtual = str(metadata.get("is_virtual", "0")).lower() in ("1", "true")
        except Exception:
            # A malformed device must not become an inference candidate or
            # make the whole status request fail.
            continue
        if not is_virtual:
            physical.append(device)
    return physical


def _safe_attr(value, name, default=None):
    try:
        return getattr(value, name, default)
    except Exception:
        return default


def _safe_string(value) -> str:
    try:
        return str(value)
    except Exception:
        return ""


def _json_scalar(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return _safe_string(value)


def _string_map(value) -> dict[str, str]:
    """Convert ORT's string maps without leaking native objects into JSON."""
    result = {}
    try:
        for key, item in value.items():
            try:
                result[_safe_string(key)] = _safe_string(item)
            except Exception:
                continue
    except Exception:
        return {}
    return result


def _vulkan_device_description(device, index: int) -> dict:
    """Return a JSON-safe diagnostic view of one OrtEpDevice."""
    hardware = _safe_attr(device, "device")
    return {
        "index": index,
        "ep_name": _safe_string(_safe_attr(device, "ep_name", "")),
        "ep_vendor": _safe_string(_safe_attr(device, "ep_vendor", "")),
        "hardware": {
            "type": _safe_string(_safe_attr(hardware, "type", "")),
            "vendor": _safe_string(_safe_attr(hardware, "vendor", "")),
            "vendor_id": _json_scalar(_safe_attr(hardware, "vendor_id")),
            "device_id": _json_scalar(_safe_attr(hardware, "device_id")),
            "metadata": _string_map(_safe_attr(hardware, "metadata", {})),
        },
        "ep_metadata": _string_map(_safe_attr(device, "ep_metadata", {})),
        "ep_options": _string_map(_safe_attr(device, "ep_options", {})),
    }


def _vulkan_provider_option(options, key: str) -> str | None:
    """Read bare or fully qualified plugin options from an ORT session."""
    if not isinstance(options, dict):
        return None
    webgpu_options = options.get(VULKAN_PROVIDER, options)
    if not isinstance(webgpu_options, dict):
        return None
    for candidate in (key, f"ep.webgpuexecutionprovider.{key}"):
        if candidate in webgpu_options:
            return str(webgpu_options[candidate])
    return None


def create_vulkan_session(model_path: str, adapter_index: int = 0):
    """Create a verified WebGPU session with Dawn's Vulkan backend.

    The plugin accepts one EP device per session.  ``adapterIndex`` is Dawn's
    zero-based physical-adapter index for the requested backend; it is not an
    ORT context/device ID.  Both Python's automatic session retry and ORT's
    unsupported-node CPU fallback are disabled for this attempt.  The caller
    performs the explicit CPU retry after any error or verification failure.
    """
    adapter_index = validate_vulkan_adapter(adapter_index)

    import onnxruntime as ort

    devices = _physical_vulkan_devices(_webgpu_device_probe())
    if not devices:
        raise RuntimeError("No physical Vulkan/WebGPU adapter is available for Kokoro.")
    session_options = ort.SessionOptions()
    add_provider = getattr(session_options, "add_provider_for_devices", None)
    add_config = getattr(session_options, "add_session_config_entry", None)
    if add_provider is None or add_config is None:
        raise RuntimeError("This ONNX Runtime does not support WebGPU device sessions.")

    # This is an attempt to run the complete graph on WebGPU/Vulkan, not a
    # request to silently execute unsupported nodes on the CPU.
    add_config("session.disable_cpu_ep_fallback", "1")
    add_provider([devices[0]], {
        VULKAN_BACKEND_OPTION: VULKAN_BACKEND,
        VULKAN_ADAPTER_OPTION: str(adapter_index),
    })
    session = ort.InferenceSession(
        model_path,
        sess_options=session_options,
        enable_fallback=False,
    )
    try:
        actual = list(session.get_providers())
        provider_options = session.get_provider_options()
    except Exception as exc:
        raise RuntimeError("Could not verify the Vulkan/WebGPU session provider.") from exc
    if VULKAN_PROVIDER not in actual:
        raise RuntimeError(
            "The WebGPU provider was not registered; refusing a non-WebGPU session."
        )
    if DIRECTML_PROVIDER in actual:
        raise RuntimeError("A DirectML provider appeared in the Vulkan session; refusing it.")

    backend = _vulkan_provider_option(provider_options, VULKAN_BACKEND_OPTION)
    if backend is None:
        raise RuntimeError(
            "Could not verify dawnBackendType in the WebGPU session; "
            "refusing an unverified backend."
        )
    if backend.strip().casefold() != VULKAN_BACKEND.casefold():
        raise RuntimeError(
            f"Requested Vulkan but the WebGPU session reports {backend!r}; refusing it."
        )
    selected_adapter = _vulkan_provider_option(provider_options, VULKAN_ADAPTER_OPTION)
    try:
        selected_adapter = int(selected_adapter) if selected_adapter is not None else -1
    except (TypeError, ValueError, OverflowError):
        selected_adapter = -1
    if selected_adapter != adapter_index:
        raise RuntimeError(
            "Could not verify the requested Vulkan adapterIndex; refusing the session."
        )
    return session


def provider_decision(requested: str, hardware=None,
                      available_providers: Iterable[str] | None = None) -> dict:
    """Resolve providers for an engine, always retaining a CPU fallback."""
    requested = normalize_acceleration(requested)
    if requested == "vulkan":
        return vulkan_status(hardware, requested)
    if hardware is None:
        # Detection is only needed for an explicit DirectML request.  The
        # normal CPU path must not pay the GPU-registry startup cost.
        if requested == "directml":
            from .hardware import detect_hardware

            hardware = detect_hardware()
        else:
            hardware = None
    return directml_status(hardware, requested, available_providers)
