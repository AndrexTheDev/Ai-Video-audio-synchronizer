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
# Install DirectML after the base requirements so its onnxruntime module is
# the one collected by PyInstaller.  AVSync still forces CPU unless the user
# explicitly enables Kokoro DirectML.
& $py -m pip install --force-reinstall "onnxruntime-directml==1.23.0"
& $py -c "import onnxruntime as ort; assert 'DmlExecutionProvider' in ort.get_available_providers(), 'DirectML provider missing'"

& $py -m PyInstaller packaging\AVSync.spec --noconfirm --clean
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }
$dmlDll = ".\dist\AVSync\_internal\onnxruntime\capi\DirectML.dll"
if (-not (Test-Path $dmlDll)) { throw "DirectML.dll missing from the packaged app: $dmlDll" }

Write-Host ""
Write-Host "Build finished: dist\AVSync\AVSync.exe"
Write-Host "Zip the dist\AVSync folder to distribute. Users run the wizard at first start (models download once)."
