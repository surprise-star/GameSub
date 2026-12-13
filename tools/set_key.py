"""把 API Key 用 DPAPI 加密后写进 config.toml（从标准输入读，不进命令行历史）。

用法：
    "sk-xxxx" | python tools/set_key.py
    python tools/set_key.py --clear      # 清空已存的 Key
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gamesub.config import load_config, save_config  # noqa: E402
from gamesub.paths import Paths  # noqa: E402
from gamesub.secrets import protect, resolve_api_key, store_api_key  # noqa: E402


def main() -> int:
    paths = Paths().ensure()
    cfg, warnings = load_config(paths.config_file)
    for warning in warnings:
        print(f"[配置] {warning}")

    if "--clear" in sys.argv:
        cfg.setdefault("ai", {})["api_key_dpapi"] = ""
        save_config(cfg, paths.config_file)
        print(f"已清空：{paths.config_file}")
        return 0

    key = sys.stdin.read().strip()
    if not key:
        print("没有从标准输入读到 Key")
        return 2

    blob = store_api_key(cfg, key)
    save_config(cfg, paths.config_file)

    back, source = resolve_api_key(cfg)
    ok = back == key
    masked = key[:5] + "…" + key[-4:] if len(key) > 12 else "（太短）"
    print(f"已保存：{paths.config_file}")
    print(f"密文长度 {len(blob)}（base64），解密校验 {'通过' if ok else '失败'}，来源 {source}")
    print(f"Key 指纹：{masked}")
    assert "sk-" not in Path(paths.config_file).read_text(encoding="utf-8"), "配置里出现了明文 Key"
    print("配置文件中未出现明文 Key")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
