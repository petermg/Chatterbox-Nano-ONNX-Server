@echo off
setlocal
cd /d "%~dp0"
title Chatterbox Nano ONNX - CPU TTS
if not exist ".venv\Scripts\python.exe" (
    echo Run Install.bat first.
    pause
    exit /b 1
)
if not "%~1"=="" goto custom
if not defined NANO_THREADS set "NANO_THREADS=0"
if not defined NANO_PORT set "NANO_PORT=8012"
if defined NANO_BACKEND goto launch
if not exist "models\v2\onnx\language_model_int8_mixed.onnx" goto only_owen
if not exist "models\owensong\tokenizer.json" goto only_v2
echo 1. KitsuMate V2
echo 2. Owensong
choice /c 12 /n /m "Choose backend [1/2]: "
if errorlevel 2 goto only_owen
:only_v2
set "NANO_BACKEND=v2"
goto launch
:only_owen
set "NANO_BACKEND=owensong"
:launch
".venv\Scripts\python.exe" nano_onnx_server.py --backend "%NANO_BACKEND%" --threads "%NANO_THREADS%" --port "%NANO_PORT%"
goto done
:custom
".venv\Scripts\python.exe" nano_onnx_server.py %*
:done
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%
