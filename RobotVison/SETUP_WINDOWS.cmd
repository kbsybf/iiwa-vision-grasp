@echo off
setlocal
cd /d "%~dp0"
if /I "%~1"=="model" goto model
if /I "%~1"=="camera" if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import tkinter,cv2,vcamera,numpy" >nul 2>&1
  if not errorlevel 1 exit /b 0
)
if not exist ".venv\Scripts\python.exe" (
  call :make_venv 3.13 ".venv"
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install ".\Software\vcamera_python-26.1.15-cp313-cp313-win_amd64.whl" numpy==2.2.6 opencv-python
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import cv2,vcamera,tkinter; print(vcamera.GetVersionString())"
if errorlevel 1 goto failed
if /I "%~1"=="camera" exit /b 0
:model
if not exist ".venv-pose310\Scripts\python.exe" (
  call :make_venv 3.10 ".venv-pose310"
  if errorlevel 1 goto failed
)
".venv-pose310\Scripts\python.exe" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 goto failed
".venv-pose310\Scripts\python.exe" -m pip install -r "Scripts\requirements_model.txt"
if errorlevel 1 goto failed
".venv-pose310\Scripts\python.exe" -c "import torch; from transformers import Sam2Model,Sam2Processor,AutoModelForZeroShotObjectDetection; print('CUDA:', torch.cuda.is_available())"
if errorlevel 1 goto failed
echo Windows setup complete. See README_FIRST.md for GraspNet setup.
pause
exit /b 0
:failed
echo Setup failed. Check the error above. The error above identifies the missing Python version or dependency.
pause
exit /b 1

:make_venv
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Setup\NEW_VENV.ps1" -Version "%~1" -Destination "%~2"
exit /b %ERRORLEVEL%
