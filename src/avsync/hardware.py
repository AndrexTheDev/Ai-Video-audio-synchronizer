"""Hardware detection and profile recommendation.

Design target: a normal laptop with an integrated GPU (iGPU) and 8 GB DDR4
RAM. AVSync is CPU-only by design (the iGPU is never required — shared-memory
iGPUs make poor AI accelerators and would starve the OS), and every stage
loads/unloads its model one at a time so peak RAM stays predictable.

The recommendation logic is a pure function (`recommend_for`) so it can be
unit-tested for the 8 GB target machine without real hardware.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass, field


@dataclass
class HardwareInfo:
    os_name: str = ""
    cpu_name: str = ""
    cpu_cores_logical: int = 0
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    gpu_name: str = "Unknown (not needed — CPU mode)"

    def to_dict(self) -> dict:
        return {
            "os_name": self.os_name,
            "cpu_name": self.cpu_name,
            "cpu_cores_logical": self.cpu_cores_logical,
            "ram_total_mb": self.ram_total_mb,
            "ram_available_mb": self.ram_available_mb,
            "gpu_name": self.gpu_name,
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


def _gpu_windows() -> str:
    out = _run_quiet([
        "powershell", "-NoProfile", "-Command",
        "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '; '",
    ])
    return out or "Unknown (not needed — CPU mode)"


def _gpu_linux() -> str:
    out = _run_quiet(["lspci"])
    for line in out.splitlines():
        if "VGA compatible controller" in line or "3D controller" in line:
            return re.sub(r"^.*controller:\s*", "", line).strip()[:80]
    return "Unknown (not needed — CPU mode)"


def _cpu_name() -> str:
    if sys.platform.startswith("win"):
        out = _run_quiet([
            "powershell", "-NoProfile", "-Command",
            "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
        ])
        if out:
            return out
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
    if sys.platform.startswith("win"):
        gpu = _gpu_windows()
    elif sys.platform.startswith("linux"):
        gpu = _gpu_linux()

    os_name = f"{platform.system()} {platform.release()}".strip() or platform.system()
    return HardwareInfo(
        os_name=os_name,
        cpu_name=_cpu_name(),
        cpu_cores_logical=cores,
        ram_total_mb=total_mb,
        ram_available_mb=avail_mb,
        gpu_name=gpu,
    )
