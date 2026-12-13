"""把 dist 目录打成 zip（不压缩存储，模型本身压不动，纯打包更快）。

用法：
    python packaging/make_zip.py main      # dist\\GameSub  → dist\\GameSub-v主包.zip
    python packaging/make_zip.py large     # 只打 large-v3 模型（解压到主包目录里）
"""
from __future__ import annotations

import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DIST = REPO / "dist"


def add_tree(zf: zipfile.ZipFile, root: Path, arc_prefix: str) -> tuple[int, int]:
    count = 0
    total = 0
    for item in root.rglob("*"):
        if not item.is_file():
            continue
        arc = f"{arc_prefix}/{item.relative_to(root).as_posix()}"
        zf.write(item, arc)
        count += 1
        total += item.stat().st_size
    return count, total


def main() -> int:
    what = (sys.argv[1] if len(sys.argv) > 1 else "main").lower()
    t0 = time.perf_counter()
    if what == "main":
        src = DIST / "GameSub"
        out = DIST / "GameSub-主包.zip"
        prefix = "GameSub"
    elif what == "large":
        src = REPO / "data" / "models" / "faster-whisper-large-v3"
        out = DIST / "GameSub-large-v3模型.zip"
        prefix = "data/models/faster-whisper-large-v3"
    else:
        print("用法：make_zip.py [main|large]")
        return 2

    if not src.exists():
        print(f"不存在：{src}")
        return 2
    print(f"打包 {src} → {out.name}（存储模式，不压缩）", flush=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        count, total = add_tree(zf, src, prefix)
    size = out.stat().st_size
    print(
        f"完成：{count} 个文件，{total / 2**30:.2f} GB → {size / 2**30:.2f} GB，"
        f"用时 {time.perf_counter() - t0:.0f}s"
    )
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
