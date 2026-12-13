"""运行期目录解析。

优先级：环境变量 GAMESUB_HOME > 便携模式（exe 同目录有 portable.txt）>
%APPDATA%\\GameSub > 开发态仓库根目录下的 data/。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "GameSub"


def is_frozen() -> bool:
    """是否为打包后的运行环境。"""
    return bool(getattr(sys, "frozen", False))


def repo_root() -> Path:
    """开发态仓库根目录（src/gamesub/paths.py → 上溯三层）。"""
    return Path(__file__).resolve().parents[2]


def default_home() -> Path:
    env = os.environ.get("GAMESUB_HOME")
    if env:
        return Path(env).expanduser()
    if is_frozen():
        exe_dir = Path(sys.executable).parent
        if (exe_dir / "portable.txt").exists():
            return exe_dir
        appdata = os.environ.get("APPDATA")
        return Path(appdata) / APP_NAME if appdata else exe_dir
    return repo_root() / "data"


class Paths:
    """所有落盘位置都从这里取，避免散落的路径拼接。"""

    def __init__(self, home: Path | str | None = None) -> None:
        self.home = Path(home) if home is not None else default_home()

    def __repr__(self) -> str:  # 便于日志排查
        return f"Paths(home={self.home})"

    @property
    def config_file(self) -> Path:
        return self.home / "config.toml"

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"

    @property
    def projects_dir(self) -> Path:
        """历史遗留：v2.5 起不做工程文件，仅为兼容旧路径保留。"""
        return self.home / "projects"

    @property
    def cache_dir(self) -> Path:
        return self.home / "cache"

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    @property
    def dicts_dir(self) -> Path:
        """用户词表目录（F3.1：一个游戏一个 json）。"""
        return self.home / "dicts"

    @property
    def fonts_dir(self) -> Path:
        return self.home / "fonts"

    def ensure(self) -> "Paths":
        """建好必要目录（幂等）。v2.5 起不做工程文件，故不建 projects/。"""
        for d in (self.home, self.logs_dir, self.cache_dir, self.dicts_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self
