@echo off
setlocal
cd /d "%~dp0"
call "%~dp0SETUP_WINDOWS.cmd" camera
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" "HandEyeCalibration\handeye_window.py" %*
if errorlevel 1 pause
