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

& $py -m PyInstaller packaging\AVSync.spec --noconfirm --clean

Write-Host ""
Write-Host "Build finished: dist\AVSync\AVSync.exe"
Write-Host "Zip the dist\AVSync folder to distribute. Users run the wizard at first start (models download once)."
