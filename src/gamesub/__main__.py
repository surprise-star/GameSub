"""命令行入口：默认做启动自检；加 --gui 打开最小界面（P6a-lite）。"""
from __future__ import annotations

import argparse
import logging
import sys

from . import __version__
from .config import load_config, save_config
from .logging_setup import setup_logging
from .paths import Paths

log = logging.getLogger("gamesub")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gamesub", description="GameSub 本地游戏视频字幕工具")
    parser.add_argument("--version", action="version", version=f"GameSub {__version__}")
    parser.add_argument("--home", default=None, help="数据目录（默认见 paths.default_home）")
    parser.add_argument("--log-level", default=None, choices=["debug", "info", "warning", "error"])
    parser.add_argument("--self-check", action="store_true", help="只做启动自检后退出")
    parser.add_argument("--gui", action="store_true", help="打开图形界面（P6a-lite 预览版）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = Paths(args.home).ensure()
    cfg, warnings = load_config(paths.config_file)
    level = args.log_level or cfg.get("general", {}).get("log_level", "info")
    log_file = setup_logging(level, paths.logs_dir)

    for message in warnings:
        log.warning("配置：%s", message)

    if not paths.config_file.exists():
        save_config(cfg, paths.config_file)
        log.info("已写入默认配置：%s", paths.config_file)

    log.info("GameSub %s 启动自检：home=%s log=%s", __version__, paths.home, log_file)

    if args.self_check:
        return 0

    # 双击 exe（没有任何参数）时直接开界面；命令行里跑 --self-check 才只自检
    if args.gui or getattr(sys, "frozen", False):
        from .gui_main import run_gui

        log.info("打开图形界面")
        return run_gui(paths)

    return 0


if __name__ == "__main__":
    sys.exit(main())
