"""设置页的纯逻辑测试（不构造窗口）。"""

from __future__ import annotations

import pytest

from gamesub.settings_page import DEVICE_CHOICES, ENCODER_CHOICES, MODEL_CHOICES, rows_to_terms


def test_rows_to_terms_drops_empty_and_duplicates():
    rows = [
        {"name": "  ", "category": "map"},
        {"name": "甲", "category": "map"},
        {"name": "甲", "category": "term"},
    ]
    terms = rows_to_terms(rows)
    assert [t.name for t in terms] == ["甲"]
    assert terms[0].category == "map"


def test_rows_to_terms_falls_back_to_term_for_bad_category():
    terms = rows_to_terms([{"name": "乙", "category": "装备"}])
    assert terms[0].category == "term"


def test_rows_to_terms_splits_aliases_and_misspellings():
    terms = rows_to_terms(
        [
            {
                "name": "示例词",
                "category": "role",
                "aliases": "老张，老王、王哥",
                "misspellings": "老张,老章",
                "verified": True,
            }
        ]
    )
    assert terms[0].aliases == ["老张", "老王", "王哥"]
    assert terms[0].misspellings == ["老张", "老章"]
    assert terms[0].verified is True


def test_rows_to_terms_accepts_lists():
    terms = rows_to_terms([{"name": "丙", "aliases": ["a", "b"], "misspellings": []}])
    assert terms[0].aliases == ["a", "b"]
    assert terms[0].misspellings == []


def test_choice_tables_have_expected_values():
    assert [v for v, _ in MODEL_CHOICES] == ["medium", "large-v3"]
    assert [v for v, _ in DEVICE_CHOICES] == ["auto", "cuda", "cpu"]
    assert "auto" in [v for v, _ in ENCODER_CHOICES]


@pytest.mark.parametrize("value", ["medium", "large-v3"])
def test_model_choices_match_config_enum(value):
    from gamesub.config import ENUMS

    assert value in ENUMS[("asr", "model")]
