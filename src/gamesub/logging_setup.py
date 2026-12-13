"""日志初始化：控制台 + 按天滚动文件，UTF-8。"""
from __future__ import annotations

import logging
import sys
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
BACKUP_DAYS = 14

_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}


def get_logger(name: str) -> logging.Logger:
    """取模块 logger；handler 由 :func:`setup_logging` 统一配置。"""
    return logging.getLogger(name)


def setup_logging(
    level: str = "info",
    log_dir: Path | str | None = None,
    console: bool | None = None,
) -> Path | None:
    """配置根 logger；返回日志文件路径（log_dir 为 None 时只输出控制台）。

    可重复调用：会先清空已有 handler，避免测试里日志重复。
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    root.setLevel(_LEVELS.get(str(level).lower(), logging.INFO))

    if console is None:
        console = sys.stderr is not None
    if console:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(logging.Formatter(FORMAT, DATE_FORMAT))
        root.addHandler(stream)

    if log_dir is None:
        return None

    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    log_file = directory / "gamesub.log"
    file_handler = TimedRotatingFileHandler(
        log_file,
        when="midnight",
        backupCount=BACKUP_DAYS,
        encoding="utf-8",
        delay=True,
    )
    file_handler.setFormatter(logging.Formatter(FORMAT, DATE_FORMAT))
    root.addHandler(file_handler)
    return log_file
