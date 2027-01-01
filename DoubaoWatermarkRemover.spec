# PyInstaller spec for DoubaoWatermarkRemover.
#   set DWM_ONEFILE=1  -> ONE self-contained DoubaoWatermarkRemover.exe (PyTorch, Qt and the model inside;
#                        unpacks ~1 GB to %TEMP% on every start, so the window takes 10-30 s to appear)
#   otherwise          -> a folder: DoubaoWatermarkRemover.exe next to _internal\ (starts in 1-2 s)
# Bundled data (the LaMa weights, the watermark template) lands in sys._MEIPASS, where
# doubao_wm/paths.py:resource_root() looks for it; settings.json and error.log go next to the exe.

import os

root = os.path.abspath(SPECPATH)  # noqa: F821
ONEFILE = os.environ.get("DWM_ONEFILE") == "1"
CONSOLE = os.environ.get("DWM_CONSOLE") == "1"      # diagnostics only: a console build prints errors instead of showing a dialog

a = Analysis(
    ["gui_entry.py"],
    pathex=[root],
    binaries=[],
    datas=[
        (os.path.join(root, "assets", "doubao_wm_template.png"), "assets"),
        (os.path.join(root, "models", "big-lama-weights.pth"), "models"),
    ],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # only packages outside torch's / PySide6's import chains (torch pulls in unittest, doctest, pydoc and
    # sympy at import time - checked with `python -c "import doubao_wm.app"` + sys.modules - so they stay)
    excludes=[
        "tkinter", "test",
        "matplotlib", "pandas", "scipy", "IPython", "jupyter", "notebook",
        "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
        "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtMultimedia",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821

if ONEFILE:
    exe = EXE(  # noqa: F821
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="DoubaoWatermarkRemover",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=CONSOLE,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
else:
    exe = EXE(  # noqa: F821
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="DoubaoWatermarkRemover",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=CONSOLE,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
    coll = COLLECT(  # noqa: F821
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name="DoubaoWatermarkRemover",
    )
