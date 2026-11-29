@echo off
pushd "%~dp0"
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\view_emil_interactive.py" %*
set "viewer_result=%errorlevel%"
popd
if not "%viewer_result%"=="0" pause
exit /b %viewer_result%
