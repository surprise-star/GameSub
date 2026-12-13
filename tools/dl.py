"""带进度输出的下载器（绕开系统代理，用 urllib 直连）。

用法：python tools/dl.py <url> <输出文件>
"""
from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path


def download(url: str, dest: Path, timeout: float = 60.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers={"User-Agent": "GameSub/0.1"})
    dest.parent.mkdir(parents=True, exist_ok=True)

    with opener.open(req, timeout=timeout) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        start = time.time()
        done = 0
        last_report = 0.0
        with dest.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last_report >= 2.0:
                    last_report = now
                    speed = done / max(now - start, 0.001) / 1024 / 1024
                    if total:
                        pct = done * 100 / total
                        print(f"  {done/1024/1024:.1f}/{total/1024/1024:.1f} MB "
                              f"({pct:.1f}%) {speed:.2f} MB/s", flush=True)
                    else:
                        print(f"  {done/1024/1024:.1f} MB {speed:.2f} MB/s", flush=True)

    elapsed = time.time() - start
    size_mb = dest.stat().st_size / 1024 / 1024
    print(f"完成：{dest} {size_mb:.1f} MB，用时 {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    download(sys.argv[1], Path(sys.argv[2]))
