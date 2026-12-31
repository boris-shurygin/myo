@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\view_rlmuscle.py" --replay "%~dp0.cache\rlmuscle\bicep90-stand-01" %*
if errorlevel 1 pause
