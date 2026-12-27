"""Hardware detection and profile recommendation.

Design target: a normal laptop with an integrated GPU (iGPU) and 8 GB DDR4
RAM. AVSync is CPU-only by default (the iGPU is never required — shared-memory
iGPUs make poor AI accelerators and would starve the OS). Optional DirectML
is limited to Kokoro on Windows with ≥16 GB RAM and an explicit opt-in; every
stage still loads/unloads its model one at a time so peak RAM stays predictable.

The recommendation logic is a pure function (`recommend_for`) so it can be
unit-tested for the 8 GB target machine without real hardware.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import threading
from dataclasses import dataclass, field


@dataclass
class HardwareInfo:
    os_name: str = ""
    cpu_name: str = ""
    cpu_cores_logical: int = 0
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    gpu_name: str = "Unknown (not needed — CPU mode)"
    gpu_is_integrated: bool = False

    def to_dict(self) -> dict:
        return {
            "os_name": self.os_name,
            "cpu_name": self.cpu_name,
            "cpu_cores_logical": self.cpu_cores_logical,
            "ram_total_mb": self.ram_total_mb,
            "ram_available_mb": self.ram_available_mb,
            "gpu_name": self.gpu_name,
            "gpu_is_integrated": self.gpu_is_integrated,
        }


@dataclass
class Recommendation:
    profile: str                # light | balanced | quality
    whisper_model: str          # faster-whisper model id size: tiny|base|small|medium
    beam_size: int
    threads: int
    reason: str
    warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "profile": self.profile,
            "whisper_model": self.whisper_model,
            "beam_size": self.beam_size,
            "threads": self.threads,
            "reason": self.reason,
            "warnings": self.warnings,
        }


# Profile descriptions for the UI (model download size / RAM are approximate,
# int8 compute on CPU).
PROFILE_INFO = {
    "light": {
        "label": "Light — fastest",
        "whisper_model": "base",
        "beam_size": 1,
        "model_size_mb": 145,
        "ram_mb": 700,
        "description": "Base model. Quick drafts on weak machines. Good accuracy for clear speech.",
    },
    "balanced": {
        "label": "Balanced — recommended",
        "whisper_model": "small",
        "beam_size": 3,
        "model_size_mb": 470,
        "ram_mb": 1200,
        "description": "Small model. Best speed/quality compromise; designed for 8 GB laptops.",
    },
    "quality": {
        "label": "Quality — slowest",
        "whisper_model": "medium",
        "beam_size": 5,
        "model_size_mb": 1500,
        "ram_mb": 2400,
        "description": "Medium model. Best accuracy for noisy audio/accents. Needs patience on 8 GB machines.",
    },
}


def recommend_for(ram_total_mb: int, cpu_cores: int) -> Recommendation:
    """Pure recommendation function (unit-tested for the 8 GB target)."""
    cores = max(1, cpu_cores or 1)
    ram = max(0, ram_total_mb or 0)
    warnings: list[str] = []

    if ram >= 12_000 and cores >= 6:
        profile = "quality"
        reason = (
            f"{ram // 1024} GB RAM and {cores} cores detected — Quality profile "
            "(medium model) is comfortable; Balanced is noticeably faster."
        )
    elif ram >= 7_500 and cores >= 4:
        # The 8 GB DDR4 iGPU laptop target. Sequential model loading keeps
        # peak RAM ≈ 1–1.5 GB for this machine, well inside budget.
        profile = "balanced"
        reason = (
            f"{ram // 1024} GB RAM and {cores} cores detected — Balanced profile "
            "(small model) fits easily because stages never hold two AI models in RAM at once."
        )
    elif ram >= 4_000:
        profile = "light"
        reason = (
            f"{ram // 1024} GB RAM detected — Light profile (base model) recommended "
            "to leave comfortable headroom for Windows and the browser."
        )
        if ram < 7_500:
            warnings.append(
                "Under 8 GB RAM: keep the browser/other apps closed while rendering "
                "for the smoothest experience."
            )
    else:
        profile = "light"
        reason = "Very little RAM detected — Light profile with the tiny model is the safe choice."
        warnings.append("Less than 4 GB RAM: transcription will be slow; consider the Light profile throughout.")

    if cores <= 2:
        warnings.append(
            "Dual-core CPU: expect roughly 0.3–0.5× real-time transcription. "
            "Long videos may take a while — AVSync shows progress and can be cancelled anytime."
        )
        if profile != "light":
            profile = "light"
            reason = "Only 2 CPU cores — Light profile keeps waiting times sane."

    info = PROFILE_INFO[profile]
    whisper_model = "tiny" if ram < 2500 else info["whisper_model"]
    threads = max(1, min(cores - 2, 8)) if cores >= 4 else max(1, cores - 1)
    return Recommendation(
        profile=profile,
        whisper_model=whisper_model,
        beam_size=info["beam_size"],
        threads=threads,
        reason=reason,
        warnings=warnings,
    )


# --------------------------------------------------------------------------
# Detection (best-effort, never raises)
# --------------------------------------------------------------------------

def _ram_windows() -> tuple[int, int]:
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        return stat.ullTotalPhys // (1024 * 1024), stat.ullAvailPhys // (1024 * 1024)
    return 0, 0


def _ram_linux() -> tuple[int, int]:
    total = avail = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) // 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) // 1024
    except Exception:
        pass
    return total, avail


def _run_quiet(cmd: list[str], timeout: float = 8.0) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (out.stdout or "").strip()
    except Exception:
        return ""


def _with_timeout(fn, seconds: float, fallback=""):
    """Run `fn()` in a daemon thread; return `fallback` if it overruns.

    Hardware-name lookups must NEVER block app start: on some machines
    (and CI runners) WMI/CIM queries take minutes while the WMI
    repository indexes. The numbers that matter (cores/RAM) come from
    fast APIs elsewhere; names are cosmetic.
    """
    box: dict = {}

    def _target():
        try:
            box["value"] = fn()
        except Exception:
            box["value"] = fallback

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(seconds)
    return box.get("value", fallback)


def _reg_cpu_name() -> str:
    import winreg

    key = winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE,
        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
    )
    try:
        value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        return str(value).strip()
    finally:
        winreg.CloseKey(key)


def _reg_gpu_names() -> list[str]:
    import winreg

    base = winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE,
        r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}",
    )
    names: list[str] = []
    try:
        idx = 0
        while True:
            try:
                sub = winreg.EnumKey(base, idx)
            except OSError:
                break
            idx += 1
            if not re.fullmatch(r"\d{4}", sub):
                continue
            try:
                key = winreg.OpenKey(base, sub)
                try:
                    value, _ = winreg.QueryValueEx(key, "DriverDesc")
                    name = str(value).strip()
                    if name:
                        names.append(name)
                finally:
                    winreg.CloseKey(key)
            except OSError:
                continue
        return names
    finally:
        winreg.CloseKey(base)


def _reg_gpu_name() -> str:
    names = _reg_gpu_names()
    return names[0] if names else ""


def is_integrated_gpu_name(name: str) -> bool:
    """Conservative, best-effort integrated-GPU classification.

    A missing/unknown name is never treated as an iGPU.  Discrete product
    families are excluded explicitly because names such as Intel Arc and
    AMD Radeon RX also contain vendor/graphics words.
    """
    value = (name or "").lower()
    if not value or "unknown" in value:
        return False
    if any(marker in value for marker in (
        "arc", "geforce", "quadro", "rtx", "gtx",
    )) or re.search(r"radeon.*\b(?:rx|pro)\b", value):
        return False
    if "intel" in value and any(marker in value for marker in (
        "uhd graphics", "iris", "hd graphics", "graphics 5", "graphics 6",
    )):
        return True
    if "amd" in value or "radeon" in value:
        mobile = re.search(r"\b\d{3,4}m\b", value)
        if re.search(r"\b\d{4}\b", value) and not mobile:
            return False
        if "radeon" in value and "graphics" in value:
            return True
        # Common APU names include a mobile suffix (780M, 890M, ...).
        if mobile:
            return True
    return False


def _preferred_gpu_info(names: list[str]) -> tuple[str, bool]:
    """Pick a usable integrated adapter for display and DirectML gating.

    A laptop can expose both a discrete GPU and its integrated GPU through
    the Windows driver registry.  Keep the integrated adapter visible when
    one exists; with no confident iGPU match, retain the first name and the
    conservative ``False`` eligibility result.
    """
    if not names:
        return "Unknown (not needed — CPU mode)", False
    integrated = [name for name in names if is_integrated_gpu_name(name)]
    return (integrated[0] if integrated else names[0]), bool(integrated)


def _gpu_windows_info() -> tuple[str, bool]:
    # Registry only. PowerShell/CIM fallbacks can stall for minutes on
    # some machines (WMI first-indexing) and must never block app start.
    names = _with_timeout(_reg_gpu_names, 3.0, [])
    return _preferred_gpu_info(names)


def _gpu_windows() -> str:
    return _gpu_windows_info()[0]


def _gpu_linux_names() -> list[str]:
    out = _run_quiet(["lspci"])
    names = []
    for line in out.splitlines():
        if "VGA compatible controller" in line or "3D controller" in line:
            name = re.sub(r"^.*controller:\s*", "", line).strip()[:80]
            if name:
                names.append(name)
    return names


def _gpu_linux_info() -> tuple[str, bool]:
    return _preferred_gpu_info(_gpu_linux_names())


def _gpu_linux() -> str:
    return _gpu_linux_info()[0]


def _cpu_name() -> str:
    if sys.platform.startswith("win"):
        name = _with_timeout(_reg_cpu_name, 3.0, "")
        if name:
            return name
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine() or "CPU"


def detect_hardware() -> HardwareInfo:
    cores = os.cpu_count() or 1
    total_mb = avail_mb = 0

    # psutil if available (accurate on all platforms), else native fallbacks.
    try:
        import psutil

        vm = psutil.virtual_memory()
        total_mb = vm.total // (1024 * 1024)
        avail_mb = vm.available // (1024 * 1024)
    except Exception:
        if sys.platform.startswith("win"):
            total_mb, avail_mb = _ram_windows()
        elif sys.platform.startswith("linux"):
            total_mb, avail_mb = _ram_linux()
        else:
            total_mb = avail_mb = 0

    gpu = "Unknown (not needed — CPU mode)"
    gpu_is_integrated = False
    if sys.platform.startswith("win"):
        gpu, gpu_is_integrated = _gpu_windows_info()
    elif sys.platform.startswith("linux"):
        gpu, gpu_is_integrated = _gpu_linux_info()

    os_name = f"{platform.system()} {platform.release()}".strip() or platform.system()
    return HardwareInfo(
        os_name=os_name,
        cpu_name=_cpu_name(),
        cpu_cores_logical=cores,
        ram_total_mb=total_mb,
        ram_available_mb=avail_mb,
        gpu_name=gpu,
        gpu_is_integrated=gpu_is_integrated,
    )
