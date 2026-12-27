@echo off
REM Build the Windows app (AVSync.exe). Requires Python 3.10+ on PATH.
powershell -ExecutionPolicy Bypass -File "%~dp0build_windows.ps1"
pause
