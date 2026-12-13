"""打包入口：作为独立脚本启动，避免在 __main__.py 里用相对导入。

打包后是 windowed 程序，没有控制台，异常会“静默消失”；
所以这里先把 stdout/stderr 重定向到 logs\\crash.log，出了问题能查。
"""
from __future__ import annotations

import sys
from pathlib import Path


def _redirect_output() -> None:
    if not getattr(sys, "frozen", False):
        return
    try:
        log_dir = Path(sys.executable).parent / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        stream = open(log_dir / "crash.log", "a", buffering=1, encoding="utf-8", errors="replace")
        sys.stdout = stream
        sys.stderr = stream
        print("\n===== 启动 =====", flush=True)
    except Exception:  # noqa: BLE001 - 记录失败也不能阻止启动
        pass


_redirect_output()

from gamesub.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
