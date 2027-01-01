# PyInstaller spec: DoubaoWatermarkRemover.exe - a windowed, portable folder (run build_portable.bat on Windows).
# Bundled data (the LaMa weights, the watermark template) lands in sys._MEIPASS (`_internal`), where
# doubao_wm/paths.py:resource_root() looks for it; settings.json and error.log go next to the exe.

import os

root = os.path.abspath(SPECPATH)  # noqa: F821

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
    # only things torch / PySide6 never import at run time; the build is untested on Windows, so nothing risky
    excludes=[
        "tkinter", "unittest", "pydoc", "doctest", "test",
        "matplotlib", "pandas", "scipy", "IPython", "jupyter", "notebook", "sympy",
        "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
        "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtMultimedia",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821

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
    console=False,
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
