# Build the Windows app (AVSync.exe, onedir) from source.
# Run on Windows 10/11 with Python 3.10+ on PATH:  packaging\build_windows.bat
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (-not (Test-Path ".venv-build")) {
    python -m venv .venv-build
}
$py = ".venv-build\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt pyinstaller
# Both ONNX Runtime distributions share one import path.  DirectML 1.24 has
# the int8 ConvInteger CPU kernels required by Kokoro, but its wheels need
# Python 3.11+.  On Python 3.10 keep the plain CPU runtime unchanged.
$directmlSupported = (& $py -c "import sys; print(sys.version_info >= (3, 11))").Trim()
if ($directmlSupported -eq "True") {
    # Other packages declare a separate onnxruntime dependency. Remove every
    # runtime variant first, then install DirectML and only its own dependencies.
    & $py -m pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml
    if ($LASTEXITCODE -ne 0) { throw "Could not remove the previous ONNX Runtime build" }
    & $py -m pip install "onnxruntime-directml==1.24.4" flatbuffers numpy packaging protobuf sympy
    if ($LASTEXITCODE -ne 0) { throw "DirectML installation failed" }
    & $py -c "import onnxruntime as ort; assert 'DmlExecutionProvider' in ort.get_available_providers(), 'DirectML provider missing'"
    if ($LASTEXITCODE -ne 0) { throw "DirectML provider is missing" }
} else {
    Write-Host "Python 3.10: keeping plain CPU ONNX Runtime; DirectML requires Python 3.11+."
}

& $py -m PyInstaller packaging\AVSync.spec --noconfirm --clean
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }
$dmlDll = ".\dist\AVSync\_internal\onnxruntime\capi\DirectML.dll"
if ($directmlSupported -eq "True" -and -not (Test-Path $dmlDll)) {
    throw "DirectML.dll missing from the packaged app: $dmlDll"
}

Write-Host ""
Write-Host "Build finished: dist\AVSync\AVSync.exe"
Write-Host "Zip the dist\AVSync folder to distribute. Users run the wizard at first start (models download once)."
