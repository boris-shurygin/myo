@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment is missing: .venv\Scripts\python.exe
  exit /b 1
)
".venv\Scripts\python.exe" scripts\view_emil_full_sample.py %*
if errorlevel 1 pause
