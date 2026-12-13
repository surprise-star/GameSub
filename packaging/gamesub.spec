# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 规格：单目录（one-dir）打包 GameSub。

用法（在仓库根目录）：
    .venv\\Scripts\\python.exe -m PyInstaller packaging\\gamesub.spec --noconfirm

只打 exe 与 Python 依赖；模型、ffmpeg、词表由 packaging\\build.py 拷进 dist。
"""
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

try:
    ROOT = Path(SPECPATH).resolve()          # packaging/
    if not (ROOT / "gamesub.spec").exists():
        ROOT = Path.cwd() / "packaging"
except NameError:  # 少数调用方式下没有 SPECPATH
    ROOT = Path.cwd() / "packaging"
REPO = ROOT.parent                               # 仓库根
SRC = REPO / "src"

datas = []
binaries = []
hiddenimports = []

# 这些包有动态导入 / 二进制资源，交给 PyInstaller 自己的钩子大概率漏东西
for pkg in (
    "faster_whisper",
    "ctranslate2",
    "av",
    "onnxruntime",
    "tokenizers",
    "huggingface_hub",
    "zhconv",
    "tomlkit",
    "requests",
):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

hiddenimports += collect_submodules("gamesub")

a = Analysis(
    [str(ROOT / "entry.py")],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "pandas",
        "scipy",
        "IPython",
        "pytest",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.Qt3DCore",
        "PySide6.QtQuick3D",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="GameSub",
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
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="GameSub",
)
