@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\view_emil_process.py %*
if errorlevel 1 pause
