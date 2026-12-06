@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run Install.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" test_server.py %*
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%
