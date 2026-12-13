"""打包后的收尾：把模型 / ffmpeg / 词表 / 便携标记拷进 dist\\GameSub。

用法：
    python packaging/build.py                 # 只带 medium（约 2.3 GB）
    python packaging/build.py --with-large    # 再带 large-v3（约 5.2 GB）

前提：已经跑过
    .venv\\Scripts\\python.exe -m PyInstaller packaging\\gamesub.spec --noconfirm
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DIST = REPO / "dist" / "GameSub"


def copy_tree(src: Path, dst: Path) -> int:
    """整目录复制，返回复制的字节数。"""
    if not src.exists():
        print(f"[skip] 不存在：{src}")
        return 0
    total = 0
    for item in src.rglob("*"):
        if not item.is_file():
            continue
        target = dst / item.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
        total += item.stat().st_size
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-large", action="store_true", help="连 large-v3 一起打进去")
    args = ap.parse_args()

    if not (DIST / "GameSub.exe").exists():
        print(f"先跑 PyInstaller：dist\\GameSub\\GameSub.exe 不存在（{DIST}）")
        return 2

    # 便携模式：exe 同目录有 portable.txt 时，data/ 就在程序旁边
    (DIST / "portable.txt").write_text("便携模式：所有数据放在程序目录下\n", encoding="utf-8")

    free = shutil.disk_usage(DIST).free
    print(f"目标盘剩余 {free / 2**30:.1f} GB")

    size = 0
    size += copy_tree(REPO / "data" / "dicts", DIST / "data" / "dicts")
    print(f"词表已拷（{size / 2**20:.0f} MB）", flush=True)

    models = ["faster-whisper-medium"]
    if args.with_large:
        models.append("faster-whisper-large-v3")
    for name in models:
        n = copy_tree(REPO / "data" / "models" / name, DIST / "data" / "models" / name)
        size += n
        print(f"{name} 已拷（{n / 2**30:.2f} GB，累计 {size / 2**30:.2f} GB）", flush=True)

    ffmpeg_src = next((REPO / "tools" / "ffmpeg").glob("ffmpeg-*"), None)
    if ffmpeg_src is not None:
        n = copy_tree(ffmpeg_src, DIST / "tools" / "ffmpeg")
        size += n
        print(f"ffmpeg 已拷（{n / 2**20:.0f} MB）", flush=True)

    fonts = REPO / "data" / "fonts"
    if fonts.exists():
        size += copy_tree(fonts, DIST / "data" / "fonts")

    total = sum(f.stat().st_size for f in DIST.rglob("*") if f.is_file())
    print(f"\n完成：{DIST}  合计 {total / 2**30:.2f} GB")
    print("试运行：dist\\GameSub\\GameSub.exe --self-check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
