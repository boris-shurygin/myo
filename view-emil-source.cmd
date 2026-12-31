@echo off
pushd "%~dp0"
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\review_emil_source.py" --full --framing arm --play %*
set "viewer_result=%errorlevel%"
popd
if not "%viewer_result%"=="0" pause
exit /b %viewer_result%
