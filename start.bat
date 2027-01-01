@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
if not exist venv\Scripts\pythonw.exe (
    echo First run install.bat once.
    pause
    exit /b 1
)
start "" venv\Scripts\pythonw.exe -m doubao_wm.app %*
