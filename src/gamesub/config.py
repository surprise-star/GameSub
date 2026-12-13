"""config.toml 的默认值、校验与读写。"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import tomlkit

from .paths import Paths

DEFAULTS: dict[str, dict[str, Any]] = {
    "general": {"portable": False, "output_dir": "", "log_level": "info",
                "first_run_done": False},
    "asr": {
        "model": "medium",
        "compute_type": "int8",
        "device": "auto",
        "language": "zh",
        "hotwords_mode": "auto",
    },
    "ai": {
        "enabled": True,
        "base_url": "https://api.deepseek.com/v1",
        "api_key_dpapi": "",
        "api_key_env": "GAMESUB_API_KEY",
        "model": "deepseek-chat",
        "max_chars_per_request": 500,
        "timeout_sec": 30,
        "retries": 2,
        # 主播档案："" = 关闭（实测开启后整体准确率反而下降约 1.7 个百分点）；
        # "auto" = 跟着词表找 personas/<词表名>.json；其他值当路径读。
        "persona": "",
    },
    "confidence": {"threshold": 0.7, "w1": 0.8, "w2": 0.2},
    "subtitles": {"zh_convert": True, "style": "default", "fonts_dir": "fonts"},
    "export": {"mode": "burn", "quality": 3, "encoder": "auto", "container_fallback": True},
    "player": {"enabled": True, "seek_before": 0.3},
    "ocr": {"enabled": False, "sample_fps": 0.2, "min_confidence": 0.7},
}

# 枚举型字段：非法值回落到默认值并给出警告
ENUMS: dict[tuple[str, str], set[str]] = {
    ("general", "log_level"): {"debug", "info", "warning", "error"},
    ("asr", "compute_type"): {"int8", "int8_float16", "int8_float32", "float16", "float32"},
    ("asr", "device"): {"auto", "cuda", "cpu"},
    ("asr", "model"): {"medium", "large-v3"},
    ("asr", "hotwords_mode"): {"auto", "on", "off"},
    ("export", "mode"): {"burn", "soft", "subtitle_only"},
    ("export", "encoder"): {"auto", "nvenc", "x265", "x264"},
}

# 数值范围：闭区间
RANGES: dict[tuple[str, str], tuple[float, float]] = {
    ("confidence", "threshold"): (0.0, 1.0),
    ("confidence", "w1"): (0.0, 1.0),
    ("confidence", "w2"): (0.0, 1.0),
    ("export", "quality"): (1, 5),
    ("player", "seek_before"): (0.0, 5.0),
    ("ai", "max_chars_per_request"): (50, 8000),
    ("ai", "timeout_sec"): (5, 300),
    ("ai", "retries"): (0, 10),
}


def default_config() -> dict[str, Any]:
    return copy.deepcopy(DEFAULTS)


def _merge_defaults(target: dict[str, Any], defaults: dict[str, Any]) -> None:
    """把缺失的键补成默认值；未知键保留（便于手改配置不丢字段）。"""
    for key, value in defaults.items():
        if key not in target:
            target[key] = copy.deepcopy(value)
        elif isinstance(value, dict) and isinstance(target[key], dict):
            _merge_defaults(target[key], value)


def validate_config(cfg: dict[str, Any]) -> list[str]:
    """就地修正非法值，返回给人看的警告列表。"""
    warnings: list[str] = []
    for (section, key), allowed in ENUMS.items():
        value = cfg.get(section, {}).get(key)
        if value not in allowed:
            fallback = DEFAULTS[section][key]
            warnings.append(f"[{section}] {key}={value!r} 非法，回落到 {fallback!r}")
            cfg.setdefault(section, {})[key] = fallback

    for (section, key), (low, high) in RANGES.items():
        value = cfg.get(section, {}).get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            fallback = DEFAULTS[section][key]
            warnings.append(f"[{section}] {key}={value!r} 不是数字，回落到 {fallback!r}")
            cfg.setdefault(section, {})[key] = fallback
        elif not low <= value <= high:
            clamped = min(max(value, low), high)
            warnings.append(f"[{section}] {key}={value!r} 超范围，夹到 {clamped!r}")
            cfg[section][key] = clamped

    for section, key in (("general", "portable"), ("general", "first_run_done"),
                         ("ai", "enabled"),
                         ("subtitles", "zh_convert"), ("export", "container_fallback"),
                         ("player", "enabled")):
        value = cfg.get(section, {}).get(key)
        if not isinstance(value, bool):
            fallback = DEFAULTS[section][key]
            warnings.append(f"[{section}] {key}={value!r} 不是布尔值，回落到 {fallback!r}")
            cfg.setdefault(section, {})[key] = fallback

    return warnings


def load_config(path: Path | str | None = None) -> tuple[dict[str, Any], list[str]]:
    """读取配置；文件不存在时返回默认配置。返回 (配置, 警告)。"""
    cfg_path = Path(path) if path is not None else Paths().config_file
    cfg = default_config()
    warnings: list[str] = []

    if cfg_path.exists():
        try:
            raw = tomlkit.parse(cfg_path.read_text(encoding="utf-8"))
            data = raw.unwrap()
            if isinstance(data, dict):
                _merge_defaults(data, DEFAULTS)
                cfg = data
            else:
                warnings.append(f"{cfg_path} 内容不是 TOML 表，已改用默认配置")
        except Exception as exc:  # 解析失败不能拖垮启动
            warnings.append(f"{cfg_path} 解析失败：{exc}；已改用默认配置")
    else:
        warnings.append(f"{cfg_path} 不存在，使用默认配置")

    warnings.extend(validate_config(cfg))
    return cfg, warnings


def save_config(cfg: dict[str, Any], path: Path | str | None = None) -> Path:
    """写回 TOML（UTF-8，先写临时文件再替换，避免写坏）。"""
    cfg_path = Path(path) if path is not None else Paths().config_file
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    text = tomlkit.dumps(cfg)
    tmp = cfg_path.with_suffix(cfg_path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(cfg_path)
    return cfg_path
