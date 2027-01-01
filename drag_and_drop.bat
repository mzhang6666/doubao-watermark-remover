@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
    echo First run install.bat once.
    pause
    exit /b 1
)
rem Drag images or a folder onto this file: they are passed to the command line tool below.
venv\Scripts\python.exe -m doubao_wm %*
echo.
pause
