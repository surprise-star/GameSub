"""词表包单测：校验 / 注入 / 命中 / 增删改 / AI 解析。"""
from __future__ import annotations

import json

import pytest

from gamesub.dictionary import (
    DictPack,
    Term,
    add_term,
    approx_tokens,
    build_generate_prompt,
    duplicate_pack,
    hotwords_for,
    load_pack,
    misspelling_pairs,
    normalize_misspellings,
    parse_generated,
    remove_term,
    save_pack,
    term_hits,
    terms_for_prompt,
    update_term,
)


def _write(tmp_path, data, name="cs2.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _pack(n=0, verified=True):
    return DictPack(
        game="demo",
        terms=[Term(f"术语{i}", "term", [f"别名{i}"], verified) for i in range(n)],
    )


def test_load_valid_pack(tmp_path):
    path = _write(
        tmp_path,
        {
            "game": "cs2",
            "display_name": "CS2",
            "terms": [
                {"name": "Dust II", "category": "map", "aliases": ["沙二"], "verified": True},
                {"name": "AK-47", "category": "weapon"},
            ],
        },
    )
    pack, report = load_pack(path)
    assert report.ok and report.loaded == 2 and not report.skipped
    assert pack.title == "CS2"
    assert pack.terms[0].verified is True
    assert pack.terms[1].verified is False  # 缺省 false
    assert pack.path == path


def test_load_bad_json(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{oops", encoding="utf-8")
    pack, report = load_pack(path)
    assert pack is None and report.ok is False
    assert "JSON 解析失败" in report.error


def test_skip_rules_and_counts(tmp_path):
    path = _write(
        tmp_path,
        {
            "game": "x",
            "terms": [
                {"category": "map"},  # 缺 name
                {"name": "好", "category": "not-a-category"},  # category 非法
                {"name": "坏", "category": "map", "aliases": "沙二"},  # aliases 不是数组
                {"name": "ok", "category": "map", "aliases": ["a", 1, " "], "verified": 1},
                {"name": "OK", "category": "map"},  # 重名（大小写不同）
                "不是对象",
            ],
        },
    )
    pack, report = load_pack(path)
    assert pack is not None
    assert report.loaded == 1
    assert len(report.skipped) == 5
    assert any("缺少 name" in s for s in report.skipped)
    assert any("category 非法" in s for s in report.skipped)
    assert any("aliases 不是数组" in s for s in report.skipped)
    assert any("重名" in s for s in report.skipped)
    assert any("不是对象" in s for s in report.skipped)
    assert pack.terms[0].aliases == ["a"]
    assert pack.terms[0].verified is True


def test_list_root_tolerated(tmp_path):
    path = _write(tmp_path, [{"name": "A", "category": "map"}], name="mymap.json")
    pack, report = load_pack(path)
    assert pack is not None and pack.game == "mymap"
    assert report.skipped and "顶层不是对象" in report.skipped[0]


def test_terms_for_prompt_only_verified_and_limit():
    pack = _pack(n=30, verified=True)
    pack.terms.append(Term("未验证术语", "term", [], verified=False))
    prompt = terms_for_prompt(pack)
    assert prompt.startswith("游戏术语：")
    assert "未验证术语" not in prompt
    assert prompt.count("（") == 20  # 每条都带一个别名括号


def test_terms_for_prompt_budget():
    pack = DictPack(
        game="g",
        terms=[Term("很长的术语名称" * 3, "term", ["同样很长的别名" * 3], True) for _ in range(20)],
    )
    prompt = terms_for_prompt(pack)
    assert prompt
    assert approx_tokens(prompt) <= 224


def test_terms_for_prompt_empty_when_nothing_verified():
    assert terms_for_prompt(_pack(n=3, verified=False)) == ""


def test_hotwords_contains_name_and_alias():
    pack = DictPack(game="g", terms=[Term("Dust II", "map", ["沙二"], True), Term("X", "term", [], False)])
    words = hotwords_for(pack).split()
    assert "Dust" in words and "II" in words and "沙二" in words
    assert "X" not in words


def test_hotwords_dedupes_name_as_alias():
    pack = DictPack(game="g", terms=[Term("示例技能", "role", ["示例技能", "示例技能"], True)])
    assert hotwords_for(pack) == "示例技能"
    assert terms_for_prompt(pack) == "游戏术语：示例技能"


def test_term_hits():
    pack = DictPack(
        game="g",
        terms=[Term("AK-47", "weapon", ["阿卡"]), Term("Dust II", "map", ["沙二"])],
    )
    assert term_hits("我拿ak-47打", pack) == ["AK-47"]
    assert term_hits("去沙二", pack) == ["Dust II"]
    assert term_hits("无关内容", pack) == []
    assert term_hits("随便", None) == []


def test_misspellings_normalize_but_aliases_are_kept():
    pack = DictPack(
        game="g",
        terms=[
            Term("示例词", "term", [], True, ["老张", "老王"]),
            Term("银狼", "role", ["银狼小姐"], True, []),
        ],
    )
    assert normalize_misspellings("老张，你别玩了", pack) == "示例词，你别玩了"
    assert normalize_misspellings("老王和老张都在", pack) == "示例词和示例词都在"
    # 合法别名不该被改写
    assert normalize_misspellings("银狼小姐来了", pack) == "银狼小姐来了"
    assert normalize_misspellings("无关", None) == "无关"
    assert [p[0] for p in misspelling_pairs(pack)] == ["老张", "老王"]


def test_load_parses_misspellings(tmp_path):
    path = _write(
        tmp_path,
        {
            "game": "g",
            "terms": [{"name": "示例词", "category": "term", "misspellings": ["老张"], "verified": True}],
        },
    )
    pack, report = load_pack(path)
    assert report.ok and pack is not None
    assert pack.terms[0].misspellings == ["老张"]
    assert "misspellings" in pack.to_dict()["terms"][0]


def test_crud():
    pack = _pack(n=0)
    add_term(pack, Term("A", "map", ["a1"]))
    with pytest.raises(ValueError):
        add_term(pack, Term("a", "map"))
    with pytest.raises(ValueError):
        add_term(pack, Term("B", "nope"))

    update_term(pack, "A", name="Alpha", verified=True, aliases=["a1", "阿尔法"])
    term = pack.find("alpha")
    assert term is not None and term.name == "Alpha" and term.verified and len(term.aliases) == 2

    with pytest.raises(KeyError):
        remove_term(pack, "缺")
    remove_term(pack, "Alpha")
    assert pack.terms == []


def test_duplicate_pack_is_independent():
    pack = DictPack(game="cs2", terms=[Term("A", "map", ["a"], True)])
    copy = duplicate_pack(pack, "cs2-copy", display_name="副本")
    copy.terms[0].name = "B"
    assert pack.terms[0].name == "A"
    assert copy.game == "cs2-copy" and copy.title == "副本"


def test_save_and_reload(tmp_path):
    pack = DictPack(
        game="cs2",
        display_name="CS2",
        terms=[Term("Dust II", "map", ["沙二"], True)],
        game_version="2026-11",
        source="manual",
    )
    path = save_pack(pack, tmp_path / "cs2.json")
    assert path.exists()
    reloaded, report = load_pack(path)
    assert report.ok and report.loaded == 1
    assert reloaded.terms[0].name == "Dust II"
    assert reloaded.terms[0].aliases == ["沙二"]
    assert reloaded.terms[0].verified is True
    assert reloaded.display_name == "CS2"


def test_build_generate_prompt():
    prompt = build_generate_prompt("CS2", "cs2")
    assert "CS2" in prompt and '"game":"cs2"' in prompt
    assert "aliases" in prompt and "120~250" in prompt


def test_parse_generated_with_fence():
    text = '好的，结果如下：\n```json\n{"game":"cs2","terms":[{"name":"Dust II","category":"map","aliases":["沙二"]}]}\n```'
    pack, report = parse_generated(text, game="cs2")
    assert pack is not None and report.loaded == 1
    assert pack.terms[0].verified is False
    assert pack.source == "ai"


def test_parse_generated_without_fence_and_with_noise():
    text = '前言 {"game":"d","terms":[{"name":"A","category":"role"}]} 后记'
    pack, _ = parse_generated(text, game="d")
    assert pack is not None and pack.terms[0].name == "A"


def test_parse_generated_invalid():
    pack, report = parse_generated("抱歉，我无法完成", game="d")
    assert pack is None and report.ok is False
    assert "找不到 JSON" in report.error
