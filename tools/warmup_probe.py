"""测「同一台机器、两次独立进程」的 CUDA 预热耗时，用来判断 PTX JIT 缓存是否生效。

用法：
    .venv\\Scripts\\python.exe tools\\warmup_probe.py            # 用默认缓存目录
    $env:CUDA_CACHE_PATH='.cuda-cache'; ...                     # 指定缓存目录
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gamesub.asr import AsrEngine
from gamesub.paths import Paths

MODEL = Paths().models_dir / "faster-whisper-medium"


def main() -> int:
    print(f"CUDA_CACHE_PATH={os.environ.get('CUDA_CACHE_PATH', '(默认)')}")
    engine = AsrEngine(MODEL, device="cuda", compute_type="int8_float16")
    started = time.perf_counter()
    engine.load()
    load_cost = time.perf_counter() - started
    warm = engine.warmup()
    print(f"加载 {load_cost:.1f}s + 预热 {warm:.1f}s = {load_cost + warm:.1f}s，设备 {engine.device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
