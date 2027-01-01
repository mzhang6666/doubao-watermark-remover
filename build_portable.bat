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
echo Building the portable folder dist\DoubaoWatermarkRemover (about 1 GB; zip it to share) ...
pyinstaller --noconfirm --clean DoubaoWatermarkRemover.spec || goto fail
echo.
echo Done: dist\DoubaoWatermarkRemover\DoubaoWatermarkRemover.exe
echo Copy the WHOLE DoubaoWatermarkRemover folder; settings.json is created next to the exe.
pause
exit /b 0
:fail
echo Build failed - send the messages above to the developer.
pause
exit /b 1
