@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\view_rlmuscle.py" %*
if errorlevel 1 pause
