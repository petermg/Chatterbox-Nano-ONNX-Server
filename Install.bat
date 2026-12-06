@echo off
setlocal
cd /d "%~dp0"
title Chatterbox Nano ONNX - Install
py -3.12 -c "import sys; assert sys.maxsize > 2**32" >nul 2>&1
if errorlevel 1 (
    echo Python 3.12 64-bit is required.
    echo Install it using: winget install --id Python.Python.3.12 --exact
    echo Then reopen this installer. Other Python installations are left alone.
    pause
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -c "import sys; assert sys.version_info[:2] == (3,12) and sys.maxsize > 2**32"
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -c "import onnxruntime as o; assert 'CPUExecutionProvider' in o.get_available_providers(); print('ONNX Runtime:', o.__version__)"
if errorlevel 1 goto fail
echo.
echo 1. KitsuMate V2 (about 2.41 GB)
echo 2. Owensong (about 573 MB)
echo 3. Both
choice /c 123 /n /m "Choose backend [1/2/3]: "
if errorlevel 3 goto both
if errorlevel 2 goto owensong
set "BACKEND=v2"
goto download
:both
set "BACKEND=both"
goto download
:owensong
set "BACKEND=owensong"
:download
".venv\Scripts\python.exe" install_models.py %BACKEND%
if errorlevel 1 goto fail
echo.
echo Installation complete. Double-click Start.bat to run the server.
pause
exit /b 0
:fail
echo.
echo Installation failed. Read the error above. You can rerun Install.bat.
pause
exit /b 1
