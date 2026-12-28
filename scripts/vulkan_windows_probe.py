#!/usr/bin/env python3
"""Isolated Windows WebGPU-plugin probe for the Vulkan hardware spike.

This is deliberately not a Kokoro benchmark.  It proves only that the pinned
plugin can be imported and registered.  If a physical EP device is found, it
also tries a tiny Mul graph with AVSync's strict Vulkan session path.  A tiny
graph is not proof of Kokoro compatibility or of the physical Dawn adapter.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import traceback
from pathlib import Path


def _json_safe(value):
    """Keep native ORT values out of the JSON report."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    try:
        return str(value)
    except Exception:
        return "<unprintable>"


def _no_vulkan_adapter_error(exc: Exception) -> bool:
    """Recognize Dawn's explicit zero-adapter result, not a graph failure."""
    message = str(exc)
    return "Dawn enumerated 0 adapter" in message and "out of range" in message


def _make_mul_model(path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])
    z = helper.make_tensor_value_info("z", TensorProto.FLOAT, [2, 3])
    node = helper.make_node("Mul", inputs=["x", "y"], outputs=["z"])
    graph = helper.make_graph([node], "avsync_vulkan_probe", [x, y], [z])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    onnx.save(model, str(path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=int, default=0, help="Dawn adapter index")
    parser.add_argument("--report", default="vulkan-probe.json", help="JSON report path")
    parser.add_argument(
        "--require-hardware",
        action="store_true",
        help="fail when no physical WebGPU EP device is discovered",
    )
    args = parser.parse_args(argv)

    report = {
        "schema": 1,
        "platform": sys.platform,
        "python": sys.version,
        "package_probe": "not_run",
        "device_probe": "not_run",
        "session_probe": "not_run",
        "kokoro_inference": "not_run",
        "hardware_validation": "not_proven",
        "adapter_mapping": "unverified",
        "device_count": 0,
        "devices": [],
    }
    exit_code = 1
    try:
        if not sys.platform.startswith("win"):
            raise RuntimeError("This probe must run on Windows with the pinned Vulkan runtime.")
        if args.adapter < 0:
            raise ValueError("adapter index must be non-negative")

        import importlib.metadata
        import numpy as np
        import onnxruntime as ort
        import onnxruntime_ep_webgpu as webgpu_ep
        from avsync import acceleration as accel

        report["ort_version"] = ort.__version__
        report["plugin_version"] = importlib.metadata.version("onnxruntime-ep-webgpu")
        report["plugin_library"] = webgpu_ep.get_library_path()
        report["ep_name"] = webgpu_ep.get_ep_name()
        if report["ort_version"] != "1.24.4" or report["plugin_version"] != "0.6.0":
            raise RuntimeError("The probe requires ONNX Runtime 1.24.4 and plugin 0.6.0.")

        # Use AVSync's exact registration and physical-device filtering path.
        devices = accel._physical_vulkan_devices(accel._webgpu_device_probe())
        report["package_probe"] = "passed"
        report["device_count"] = len(devices)
        report["devices"] = [
            accel._vulkan_device_description(device, index)
            for index, device in enumerate(devices)
        ]
        if not devices:
            report["device_probe"] = (
                "failed_no_physical_adapter" if args.require_hardware
                else "skipped_no_physical_adapter"
            )
            exit_code = 1 if args.require_hardware else 0
        else:
            report["device_probe"] = "found"
            report["session_probe"] = "attempted"
            with tempfile.TemporaryDirectory(prefix="avsync-vulkan-probe-") as directory:
                model_path = Path(directory) / "mul.onnx"
                _make_mul_model(model_path)
                session = accel.create_vulkan_session(
                    str(model_path), adapter_index=args.adapter
                )
                report["session_providers"] = list(session.get_providers())
                report["session_provider_options"] = _json_safe(
                    session.get_provider_options()
                )
                x = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
                y = np.array([[2, 3, 4], [5, 6, 7]], dtype=np.float32)
                result = session.run(None, {"x": x, "y": y})[0]
                expected = x * y
                if not np.allclose(result, expected, rtol=1e-5, atol=1e-5):
                    raise RuntimeError("Tiny Mul inference returned an incorrect result.")
                report["tiny_model_inference"] = "passed"
                report["session_probe"] = "tiny_model_inference_passed"
                report["note"] = (
                    "Tiny Mul only; not Kokoro inference and not independent "
                    "physical-adapter or driver proof."
                )
                del session
            exit_code = 0
    except Exception as exc:
        report["error"] = str(exc) or type(exc).__name__
        report["traceback"] = traceback.format_exc()
        no_vulkan_adapter = (
            report["package_probe"] == "passed"
            and report["device_probe"] == "found"
            and _no_vulkan_adapter_error(exc)
        )
        if no_vulkan_adapter:
            report["device_probe"] = "found_os_device_but_no_vulkan_adapter"
            report["session_probe"] = (
                "failed_no_vulkan_adapter" if args.require_hardware
                else "skipped_no_vulkan_adapter"
            )
            report["note"] = (
                "An OS/EP device exists, but Dawn reports no Vulkan adapter; "
                "session creation was rejected and no inference was attempted."
            )
            exit_code = 1 if args.require_hardware else 0
        else:
            if report["package_probe"] == "passed" and report["device_probe"] == "found":
                report["session_probe"] = "failed"
            else:
                report["package_probe"] = "failed"
            exit_code = 1
    finally:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
