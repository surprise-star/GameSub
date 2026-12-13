"""主播档案：拼提示词、读写、按词表找配套档案。"""
from __future__ import annotations

import json

from gamesub.persona import Persona, load_persona, persona_for_dict, save_persona
from gamesub.proofread import build_messages
from gamesub.subtitles import Cue


def test_empty_persona_has_no_block() -> None:
    assert Persona().is_empty()
    assert Persona().prompt_block() == ""


def test_profile_block_contains_rules_and_guard() -> None:
    p = Persona(
        name="主播甲",
        nicknames=["示例词"],
        catchphrases=["各位"],
        speaking_style=["短句多"],
        lore=["星铁主播"],
        avoid=["不要改成书面语"],
    )
    block = p.prompt_block()
    assert "主播甲" in block and "示例词" in block and "各位" in block
    # 防御线必须在：允许它判断错字，不允许它改人设
    assert "拿不准就保留原样" in block
    assert "不要为了贴合人设改写原话" in block


def test_roundtrip(tmp_path) -> None:
    p = Persona(name="主播甲", catchphrases=["各位"], nicknames=["示例词"])
    path = tmp_path / "p.json"
    save_persona(p, path)
    again = load_persona(path)
    assert again is not None
    assert again.name == "主播甲"
    assert again.catchphrases == ["各位"]


def test_load_tolerates_broken_file(tmp_path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert load_persona(bad) is None
    assert load_persona(tmp_path / "missing.json") is None


def test_from_dict_accepts_string_fields() -> None:
    p = Persona.from_dict({"name": "主播甲", "catchphrases": "各位"})
    assert p.catchphrases == ["各位"]


def test_persona_for_dict_matches_dict_stem(tmp_path) -> None:
    (tmp_path / "personas").mkdir()
    (tmp_path / "personas" / "honkai.json").write_text(
        json.dumps({"name": "主播甲"}, ensure_ascii=False), encoding="utf-8"
    )
    got = persona_for_dict(tmp_path / "personas", tmp_path / "dicts" / "honkai.json")
    assert got is not None and got.name == "主播甲"
    assert persona_for_dict(tmp_path / "personas", None) is None


def test_build_messages_includes_persona_and_terms() -> None:
    cue = Cue(index=0, start=0.0, end=1.0, text="老张")
    p = Persona(name="主播甲", catchphrases=["各位"])
    messages = build_messages([cue], None, p)
    system = messages[0]["content"]
    assert "主播背景" in system and "各位" in system


def test_block_is_capped() -> None:
    p = Persona(name="主播甲", catchphrases=["口癖" * 400])
    assert len(p.prompt_block()) <= 1200
