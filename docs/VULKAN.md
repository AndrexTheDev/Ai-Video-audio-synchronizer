# Vulkan/WebGPU for Kokoro — research and prototype

**Status: experimental, source-only prototype; no real Vulkan inference has
been validated.**  This branch adds an opt-in `vulkan` mode for Kokoro, but the
default Windows package and its DirectML/CPU runtime are unchanged.  The
prototype is intended to support the isolated hardware spike described below,
not to claim production Vulkan support.

CPU remains the default and fallback.  DirectML, Demucs, Piper, Whisper,
SenseVoice, voice cloning, and licensing policy are unchanged.

## Conclusion

A Windows-only Kokoro experiment using ONNX Runtime's official WebGPU plugin EP
with Dawn's **Vulkan** backend is technically plausible.  It is **not yet
validated for AVSync's Kokoro model**.  The official plugin is a WebGPU
execution provider, not a standalone native Vulkan execution provider.

The implementation provides the integration and fallback harness for an
isolated Windows hardware spike.  If the released plugin, Vulkan driver, or
Kokoro graph cannot be proven to work, Vulkan must remain disabled rather than
silently substituting D3D12 or another provider.

## What the upstream evidence establishes

| Evidence | What it supports | What it does not establish |
|---|---|---|
| [Official WebGPU EP documentation](https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html) | The native EP uses Dawn and can target D3D12 or Vulkan on Windows. The Python plugin workflow registers a library, discovers EP devices, and attaches them to a session. | That AVSync's Kokoro graph has WebGPU kernels for every required node. |
| [Plugin EP usage documentation](https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/usage.html) | Registration and explicit `OrtEpDevice` session attachment are the supported integration route. | That a device named WebGPU necessarily means the Vulkan backend was selected. |
| [onnxruntime-ep-webgpu 0.6.0 on PyPI](https://pypi.org/project/onnxruntime-ep-webgpu/0.6.0/) | Windows x64 and arm64 wheels exist; Python 3.11+ and ONNX Runtime 1.24.4+ are required. The package supplies the plugin, not a GPU driver. | Successful inference on a particular Windows driver or Kokoro model. |
| [Plugin release 0.6.0](https://github.com/microsoft/onnxruntime/releases/tag/plugin-ep-webgpu/v0.6.0) | The release documents runtime compatibility and a known ORT 1.26.0 kernel-creation caveat; compatible session serialization depends on the ORT version. | That the newest ONNX Runtime is automatically compatible. |
| [WebGPU provider options at the 0.6.0 source tag](https://github.com/microsoft/onnxruntime/blob/2b68ec0faadd6bdb0c8121f3bc16e4551e9975ff/onnxruntime/core/providers/webgpu/webgpu_provider_options.h) | Source inspection shows `dawnBackendType` with `D3D12` and `Vulkan` values. | That the released wheel forwards this option correctly on every supported ORT version; this must be tested. |
| [Windows WebGPU CI workflow at the same tag](https://github.com/microsoft/onnxruntime/blob/2b68ec0faadd6bdb0c8121f3bc16e4551e9975ff/.github/workflows/windows_webgpu.yml) | The upstream Windows build enables both D3D12 and Vulkan Dawn backends. | That a user's Vulkan adapter or driver is available. |
| [Kokoro export script](https://github.com/thewh1teagle/kokoro-onnx/blob/main/scripts/export.py) | Kokoro export uses opset 17 and dynamic QInt8 quantization; the FP16 path mentions a Loop subgraph. | WebGPU/Vulkan compatibility of the actual int8 model. |

The inspected Windows 0.6.0 wheel listing contained the WebGPU provider and
D3D12/Agility-related files, but no `vulkan-1.dll`.  That listing alone neither
proves nor disproves Vulkan support: a Windows Vulkan loader/driver may be
provided by the system.  It does mean that packaging cannot assume the plugin
wheel is a complete Vulkan runtime.

A grep of the inspected `webgpu_execution_provider.cc` did not find `Loop`,
`ConvInteger`, or `MatMulInteger` registrations.  This is a risk signal, not an
exhaustive compatibility proof: kernels can be registered in other source
files or contrib-op registries.  The actual model and released binaries are the
authoritative test.

## Implemented prototype scope

- `cpu`, `directml`, and `vulkan` are accepted by settings, saved jobs, API
  config, CLI, batch, pipeline, and the UI.  Unknown values still normalize to
  `cpu`; the two accelerator checkboxes are mutually exclusive.  The optional
  `vulkan_adapter` setting (default `0`) and `--vulkan-adapter INDEX` select
  Dawn's zero-based physical adapter index; it is not an ORT context ID.
  The default WebGPU context owns one device per process; use a separate
  process for another adapter, or a custom WebGPU instance/device pair.
- The Vulkan policy is Windows-only and retains the conservative initial gate:
  Python 3.11+, ONNX Runtime 1.24.4+, a confidently detected integrated GPU,
  and at least 16 GB RAM.  DirectML and Vulkan distributions are treated as a
  conflict instead of being mixed in one `onnxruntime` import path.
- The official plugin is registered once with a lock.  Device discovery is
  attempted only for an explicit Vulkan request.  Native EP device objects are
  never put into JSON status responses.
- Session creation selects one non-virtual EP device and passes bare
  `dawnBackendType=Vulkan` plus the requested `adapterIndex` to
  `SessionOptions.add_provider_for_devices`.  The session sets
  `session.disable_cpu_ep_fallback=1` and `enable_fallback=False`, then
  verifies the WebGPU provider, reported Vulkan backend, and adapter index.
  Any missing or wrong metadata rejects the session for the caller's explicit
  CPU retry.
- Active Vulkan inference uses `Kokoro.from_session`.  Older `kokoro-onnx`
  versions without that API fall back to CPU rather than trying to emulate the
  plugin route through `ONNX_PROVIDER`.
- Session creation, provider verification, and inference failures all have an
  explicit CPU retry.  If the policy cannot attempt Vulkan at all, AVSync logs
  the unavailable reason and performs the same recorded CPU fallback rather
  than silently treating the request as CPU.  Logs and `last_decision` preserve
  the original request and `fallback_from`; status reports distinguish the
  attempted provider from fallback providers.  DirectML retains its existing
  provider selection and fallback behavior.
- Session metadata checks are not proof of physical hardware.  EP devices are
  not ordered as Dawn adapters, and `get_provider_options()` can echo requested
  values.  The physical-adapter mapping remains unresolved, so the initial
  session still selects `devices[0]`.  The requested Dawn index is therefore
  not guaranteed to identify the same physical GPU as that EP device.
- The optional source extra is `avsync[vulkan]`, pinning ONNX Runtime 1.24.4
  and `onnxruntime-ep-webgpu` 0.6.0 on Windows Python 3.11+.  It is an
  alternative to `directml`, not a runtime to combine with it.
- Vulkan is deliberately **not** added to `requirements.txt`, the default
  Windows PyInstaller spec, or the normal Windows CI package.  Real adapter,
  driver, graph, and packaged-exe validation remains required.

Status field `active` means that a Vulkan session can be attempted after the
policy and device checks.  It does not prove that Vulkan executed the model;
`validation` is deliberately `hardware_required`.  For an explicit Vulkan
request, `ep_devices` contains JSON-safe diagnostic views of the discovered
physical EP devices (EP/hardware vendor and IDs plus string metadata), and
`device_count` records the filtered count.  `adapter_mapping` is deliberately
`unverified`: these diagnostics do not establish a Dawn adapter mapping.

## Required Windows hardware spike

Use a separate Windows Python 3.11+ environment and a machine with a
Vulkan-capable integrated GPU and at least 16 GB RAM.  Do not weaken the
conservative gate to accommodate a prototype.

1. **Pin and record the runtime pair.**  Start with a compatible ONNX Runtime
   line rather than assuming the newest release works.  Record exact versions
   and wheel hashes.  Keep DirectML and plain ONNX Runtime in separate
   environments.
2. **Register and enumerate.**  Use `onnxruntime_ep_webgpu.get_library_path()`
   and `get_ep_name()` with `ort.register_execution_provider_library` and
   `ort.get_ep_devices()`.  Run `avsync --check --acceleration vulkan` (or inspect
   the UI status) and record `device_count`, each `ep_devices` entry's hardware
   vendor/IDs/metadata, and any `probe_error`.  The UI shows a compact device
   summary; the CLI JSON contains the complete `ep_devices` diagnostics.  These
   are JSON-safe diagnostics; native `OrtEpDevice` objects are never returned
   by the API.  Record whether device discovery reports a physical adapter,
   but do not infer a Dawn index from list order.
3. **Request Vulkan explicitly.**  Pass `dawnBackendType=Vulkan` and the bare
   `adapterIndex` through `SessionOptions.add_provider_for_devices`; do not
   replace them with fully qualified option keys.  The Python/ORT 1.24.4 API
   and plugin source support this route.  Check `get_provider_options()` for
   `WebGpuExecutionProvider`, Vulkan, and the requested index, and reject
   D3D12 or missing metadata.  ORT source confirms that disabling CPU EP
   fallback rejects main-graph nodes assigned to CPU.  Still obtain independent
   Dawn/Vulkan driver diagnostics: echoed options are not proof of the actual
   physical adapter or hardware backend.
4. **Create the real Kokoro session.**  Use the actual downloaded Kokoro int8
   ONNX and voices files and the installed `Kokoro.from_session` integration.
5. **Run real inference.**  Verify session creation, `get_providers()`, output
   duration, sample rate, non-silent RMS, and audible speech.  Compare against
   the existing CPU result and inspect any CPU node fallback.  The
   `--kokoro-check` report's `ok` field proves only audible speech.  For a
   Vulkan spike require `vulkan_session_used=true` and
   `cpu_fallback_used=false`, plus independent driver/backend diagnostics;
   `validation=hardware_required` must not be treated as a hardware pass.
6. **Test failure behavior.**  Repeat with the plugin absent, an incompatible
   ORT version, no Vulkan adapter, and session/inference failures.  Each case
   must produce a clear diagnostic and an explicit CPU retry.

A successful spike requires evidence of the Vulkan backend and real Kokoro
inference.  A session that merely starts, or a WebGPU device that silently runs
on CPU/D3D12, is not a pass.

## Packaging and validation gates

A future packaged Vulkan build needs its own Windows proof on Vulkan hardware:

- the plugin and its dependent native libraries load inside the packaged exe;
- Vulkan adapter discovery and explicit backend selection succeed;
- the real Kokoro model completes audible inference, with CPU fallback still
  available;
- the existing DirectML/CPU Kokoro proofs and Demucs CPU-only behavior still
  pass;
- startup, package size, and offline behavior are acceptable; and
- all bundled files have an approved license/redistribution review.

The existing Windows CI runners are useful for model-free and CPU packaging
checks, but they are not evidence of Vulkan inference.  A GPU/hardware job or a
manual Windows Vulkan machine is required for that claim.  Any future license
review is separate; this prototype does not change existing licensing decisions.

For an isolated package/registration check, the manually dispatched
`Vulkan plugin probe (Windows)` workflow installs only ONNX Runtime 1.24.4 and
`onnxruntime-ep-webgpu` 0.6.0 in a separate Python environment.  It uses
`scripts/vulkan_windows_probe.py` and uploads `vulkan-probe.json`.  If no
physical EP device is found, the default probe exits successfully after the
package/registration check and explicitly reports `skipped_no_physical_adapter`;
that is **not** a hardware pass.  If an OS/EP device exists but Dawn reports
zero Vulkan adapters, it likewise reports `skipped_no_vulkan_adapter` without
attempting inference.  `--require-hardware` makes either missing-adapter case a
failure.  When a Vulkan session can be created, the probe attempts a tiny Mul
graph through the same strict session path, but this still does not prove
Kokoro compatibility or independent physical-adapter mapping.  Run it with
`gh workflow run vulkan-probe.yml --ref <branch> -f adapter=0`; use a
self-hosted Windows GPU runner or a manual Windows machine for the real
hardware spike.

## Decision

**Keep the prototype opt-in and source-only until the hardware spike passes.**
If the real Kokoro graph or released Windows runtime fails any gate, keep Vulkan
disabled and retain the existing CPU/DirectML implementation.

## Sources inspected

- https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html
- https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/usage.html
- https://pypi.org/project/onnxruntime-ep-webgpu/0.6.0/
- https://github.com/microsoft/onnxruntime/releases/tag/plugin-ep-webgpu/v0.6.0
- https://github.com/microsoft/onnxruntime/blob/2b68ec0faadd6bdb0c8121f3bc16e4551e9975ff/onnxruntime/core/providers/webgpu/webgpu_provider_options.h
- https://github.com/microsoft/onnxruntime/blob/2b68ec0faadd6bdb0c8121f3bc16e4551e9975ff/onnxruntime/core/session/inference_session.cc (CPU EP fallback handling)
- https://github.com/microsoft/onnxruntime/blob/2b68ec0faadd6bdb0c8121f3bc16e4551e9975ff/onnxruntime/python/onnxruntime_inference_collection.py (ORT 0.6.0 device sessions and reported options)
- https://pypi.org/project/onnxruntime/1.24.4/ (official wheel API inspection)
- https://github.com/microsoft/onnxruntime/blob/2b68ec0faadd6bdb0c8121f3bc16e4551e9975ff/.github/workflows/windows_webgpu.yml
- https://github.com/thewh1teagle/kokoro-onnx/blob/main/scripts/export.py

No Vulkan runtime inference was performed during this investigation or by the
model-free unit tests.
