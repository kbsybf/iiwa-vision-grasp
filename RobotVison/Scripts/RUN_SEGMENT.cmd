@echo off
if "%~1"=="" (
  echo Drag an image onto this file.
  pause
  exit /b 2
)
"%~dp0..\.venv-pose310\Scripts\python.exe" "%~dp006_plush_grasp.py" --image "%~1"
pause
