"""从 ModelScope 下载 faster-whisper-large-v3（本机 HF 不通，只能走 ModelScope）。

用法：python tools/get_large_v3.py
产物：data/models/faster-whisper-large-v3/
"""
from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://modelscope.cn/models/pengzhendong/faster-whisper-large-v3/resolve/master/"
OUT = Path(__file__).resolve().parents[1] / "data" / "models" / "faster-whisper-large-v3"
FILES = ["config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json", "model.bin"]


def fetch(name: str, dest: Path) -> None:
    url = BASE + name
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers={"User-Agent": "GameSub/0.1"})
    with opener.open(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        start = time.time()
        last = 0.0
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 512)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last >= 3.0:
                    last = now
                    speed = done / max(now - start, 0.001) / 1024 / 1024
                    pct = f" {done * 100 / total:.1f}%" if total else ""
                    print(f"  {name}: {done/1024/1024:.0f}/{total/1024/1024:.0f} MB{pct} {speed:.1f} MB/s", flush=True)
    tmp.replace(dest)
    print(f"完成 {name}：{dest.stat().st_size/1024/1024:.1f} MB", flush=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = OUT / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"跳过已存在 {name}", flush=True)
            continue
        fetch(name, dest)
    print("全部完成", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
