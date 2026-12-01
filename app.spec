# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for a one-folder Windows build of Delta Force AI.

Build with:  pyinstaller --noconfirm app.spec
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

PROJECT = Path(SPECPATH)

datas = [(str(PROJECT / "assets"), "assets")]
binaries = []
hiddenimports = []

# ultralytics imports its model/tracker yaml at runtime and resolves backends
# dynamically, so its whole tree has to come along.
#
# dxcam/comtypes are here for a different reason: dxcam is imported lazily
# inside dfa.capture and drives DXGI through comtypes, which generates its COM
# bindings at runtime. Without them bundled, the frozen app silently falls back
# to the mss capture path and loses the ~14 ms/frame that made the loop slow in
# the first place. Verify with the Capture chip after building: it must read
# "dxcam", not "mss".
for package in ("ultralytics", "tensorrt", "onnxruntime", "dxcam", "comtypes"):
    try:
        pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
        datas += pkg_datas
        binaries += pkg_binaries
        hiddenimports += pkg_hidden
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"collect_all({package}) skipped: {exc}")

for package in ("ultralytics", "torch", "torchvision", "onnxruntime", "mss", "cv2", "dxcam", "comtypes"):
    try:
        datas += copy_metadata(package)
    except Exception as exc:  # pragma: no cover
        print(f"copy_metadata({package}) skipped: {exc}")

hiddenimports += collect_submodules("dfa")
hiddenimports += [
    "gui",
    "gui.canvas",
    "gui.main_window",
    "gui.theme",
    "gui.widgets",
    "gui.tabs.label_tab",
    "gui.tabs.dataset_tab",
    "gui.tabs.train_tab",
    "gui.tabs.export_tab",
    "gui.tabs.run_tab",
    "gui.tabs.settings_tab",
    "win32api",
    "win32con",
    "win32gui",
    "win32clipboard",
    "torchvision.ops",
    "ultralytics.nn.tasks",
    "ultralytics.models.yolo.detect",
    "PIL._tkinter_finder",
]

excludes = [
    "tkinter",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtBluetooth",
    "PySide6.QtPositioning",
    "PySide6.QtSerialPort",
    "PySide6.QtTest",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtQml",
    "PySide6.QtSql",
    "PySide6.QtOpenGL",
    "IPython",
    "jupyter",
    "jupyter_core",
    "notebook",
    "pytest",
    "sphinx",
    "tensorflow",
    "keras",
    # Optional ultralytics extras that cost hundreds of MB and are never hit by
    # this app (no quantisation, no torch.compile, no audio/video decoding).
    "triton",
    "bitsandbytes",
    "transformers",
    "torchaudio",
    "av",
    "soundfile",
    "torch.utils.tensorboard",
    "tensorboard",
]

a = Analysis(
    [str(PROJECT / "run_gui.py")],
    pathex=[str(PROJECT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DeltaForceAI",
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
    icon=str(PROJECT / "assets" / "app.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="DeltaForceAI",
)
