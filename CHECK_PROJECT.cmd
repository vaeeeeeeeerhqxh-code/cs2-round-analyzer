@echo off
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Python environment is missing. Read README.md.
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" "%~dp0src\check_defense.py"
pause
