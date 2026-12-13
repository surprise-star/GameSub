"""CUDA 运行库定位（pip 装的 nvidia-*-cu12 轮子）。

ctranslate2 在 Windows 上是运行时 LoadLibrary 找 cublas64_12.dll / cudnn64_9.dll，
所以必须在导入/建模型之前把对应目录挂进 DLL 搜索路径。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PACKAGES = ("cublas", "cudnn", "cuda_nvrtc")


def cuda_dll_dirs() -> list[Path]:
    """返回 site-packages 下存在的 nvidia/*/bin 目录。"""
    import site

    roots: list[str] = []
    try:
        roots.extend(site.getsitepackages())
    except AttributeError:  # 某些嵌入环境没有
        pass
    roots.append(sys.prefix)

    dirs: list[Path] = []
    for root in dict.fromkeys(roots):
        for pkg in PACKAGES:
            candidate = Path(root) / "nvidia" / pkg / "bin"
            if candidate.is_dir() and candidate not in dirs:
                dirs.append(candidate)
    return dirs


def prepare_cuda_dlls() -> list[Path]:
    """把 CUDA 目录加入 DLL 搜索路径与 PATH；返回挂上的目录。"""
    dirs = cuda_dll_dirs()
    if not dirs:
        return []
    if hasattr(os, "add_dll_directory"):
        for directory in dirs:
            try:
                os.add_dll_directory(str(directory))
            except OSError as exc:  # 已经被别的进程挂过时忽略
                print(f"[cuda] 跳过 {directory}: {exc}", file=sys.stderr)
    current = os.environ.get("PATH", "")
    prefix = os.pathsep.join(str(d) for d in dirs)
    if prefix not in current:
        os.environ["PATH"] = prefix + os.pathsep + current
    return dirs
