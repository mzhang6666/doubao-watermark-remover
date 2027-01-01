@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo === Doubao watermark remover - install ===
echo.
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY goto nopy
%PY% -c "import sys; print('Python', sys.version.split()[0]); sys.exit(0 if sys.version_info >= (3, 9) else 1)"
if errorlevel 1 goto nopy

if not exist venv (
    echo Creating the virtual environment ...
    %PY% -m venv venv
    if errorlevel 1 goto fail
)
call venv\Scripts\activate.bat
python -m pip install --upgrade pip >nul 2>nul

set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
if /i "%~1"=="cuda" set "TORCH_INDEX="
echo.
echo Installing PyTorch (about 200 MB download for the CPU build; "install.bat cuda" uses the NVIDIA GPU build) ...
if defined TORCH_INDEX (
    python -m pip install torch --index-url %TORCH_INDEX% || python -m pip install torch --index-url https://mirrors.aliyun.com/pytorch-wheels/cpu/
) else (
    python -m pip install torch || python -m pip install torch -i https://pypi.tuna.tsinghua.edu.cn/simple
)
if errorlevel 1 goto fail

echo.
echo Installing the other dependencies ...
python -m pip install -r requirements.txt || python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 goto fail

echo.
echo Checking the LaMa model ...
python -m doubao_wm.lama || goto fail

echo.
echo Install finished. Double-click start.bat to open the window,
echo or drop images / a folder onto drag_and_drop.bat.
echo (build_portable.bat creates a portable folder with an exe.)
pause
exit /b 0

:nopy
echo.
echo Python 3.9 or newer was not found.
echo Install it from https://www.python.org/downloads/windows/ (Python 3.10 - 3.12 is safest)
echo and tick "Add python.exe to PATH" in the installer, then run install.bat again.
pause
exit /b 1

:fail
echo.
echo Install failed. Check the network connection and run install.bat again.
pause
exit /b 1
