@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
if not exist models\big-lama-weights.pth (
    echo models\big-lama-weights.pth is missing. Copy it from the full package - the file is too big for git.
    goto fail
)
call venv\Scripts\activate.bat
echo Installing PyInstaller ...
python -m pip install pyinstaller || python -m pip install pyinstaller -i https://pypi.tuna.tsinghua.edu.cn/simple || goto fail
echo.
echo Building the single-file exe dist\DoubaoWatermarkRemover.exe (everything inside; takes a few minutes) ...
set DWM_ONEFILE=1
pyinstaller --noconfirm --clean DoubaoWatermarkRemover.spec || goto fail
echo.
echo Done: dist\DoubaoWatermarkRemover.exe
echo Copy that ONE file anywhere; settings.json is created next to it.
echo It unpacks itself to the TEMP folder on every start, so the window takes 10-30 seconds to appear.
echo build_folder.bat makes a faster-starting folder version instead.
pause
exit /b 0
:fail
echo Build failed - send the messages above to the developer.
pause
exit /b 1
