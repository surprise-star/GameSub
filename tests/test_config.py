"""config 模块的单元测试：默认值、往返、非法值修正、缺文件容错。"""
from __future__ import annotations

import tomlkit

from gamesub.config import DEFAULTS, default_config, load_config, save_config, validate_config


def test_default_config_is_independent_copy():
    first = default_config()
    second = default_config()
    first["asr"]["model"] = "large-v3"
    assert second["asr"]["model"] == DEFAULTS["asr"]["model"]


def test_missing_file_returns_defaults_with_warning(tmp_path):
    cfg, warnings = load_config(tmp_path / "nope.toml")
    assert cfg["asr"]["model"] == "medium"
    assert any("不存在" in w for w in warnings)


def test_roundtrip_keeps_values(tmp_path):
    cfg = default_config()
    cfg["asr"]["model"] = "large-v3"
    cfg["export"]["mode"] = "soft"
    path = save_config(cfg, tmp_path / "config.toml")
    loaded, warnings = load_config(path)
    assert loaded["asr"]["model"] == "large-v3"
    assert loaded["export"]["mode"] == "soft"
    assert warnings == []


def test_partial_file_gets_defaults(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[asr]\nmodel = "large-v3"\n', encoding="utf-8")
    cfg, _ = load_config(path)
    assert cfg["asr"]["model"] == "large-v3"
    assert cfg["asr"]["language"] == "zh"
    assert cfg["ai"]["base_url"].startswith("https://api.deepseek.com")


def test_invalid_model_falls_back_to_medium(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[asr]\nmodel = "small"\n', encoding="utf-8")
    cfg, warnings = load_config(path)
    assert cfg["asr"]["model"] == "medium"
    assert any("非法" in w for w in warnings)


def test_invalid_enum_falls_back(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[export]\nmode = "magic"\n', encoding="utf-8")
    cfg, warnings = load_config(path)
    assert cfg["export"]["mode"] == "burn"
    assert any("非法" in w for w in warnings)


def test_out_of_range_is_clamped():
    cfg = default_config()
    cfg["export"]["quality"] = 99
    cfg["confidence"]["threshold"] = -1
    warnings = validate_config(cfg)
    assert cfg["export"]["quality"] == 5
    assert cfg["confidence"]["threshold"] == 0.0
    assert len(warnings) == 2


def test_wrong_type_is_repaired():
    cfg = default_config()
    cfg["player"]["enabled"] = "yes"
    warnings = validate_config(cfg)
    assert cfg["player"]["enabled"] is True
    assert warnings


def test_broken_toml_falls_back(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("this is not toml [[[", encoding="utf-8")
    cfg, warnings = load_config(path)
    assert cfg["asr"]["model"] == "medium"
    assert any("解析失败" in w for w in warnings)


def test_saved_file_is_valid_toml(tmp_path):
    cfg = default_config()
    path = save_config(cfg, tmp_path / "config.toml")
    parsed = tomlkit.parse(path.read_text(encoding="utf-8")).unwrap()
    assert parsed["subtitles"]["style"] == "default"
