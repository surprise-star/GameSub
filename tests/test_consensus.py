"""双模型交叉校验单测（F4.10）。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gamesub.consensus import (  # noqa: E402
    ConsensusStats,
    compare_texts,
    flag_disagreements,
    match_cues,
    text_similarity,
)
from gamesub.subtitles import Cue  # noqa: E402


def make(index: int, start: float, end: float, text: str) -> Cue:
    cue = Cue(index=index, start=start, end=end, text=text)
    cue.score = 0.8
    return cue


def test_text_similarity_basic():
    assert text_similarity("你好", "你好") == 1.0
    assert text_similarity("", "") == 1.0
    assert text_similarity("你好", "") == 0.0
    assert 0.0 < text_similarity("我把这个角色的技能冷却关了", "我把这个角色的技能冷却管了") < 1.0


def test_match_by_time_overlap():
    primary = [make(0, 0.0, 2.0, "甲"), make(1, 2.0, 4.0, "乙")]
    secondary = [make(0, 0.1, 2.1, "甲"), make(1, 4.5, 6.0, "丙")]
    pairs = match_cues(primary, secondary)
    assert len(pairs) == 2
    assert pairs[0].secondary is not None and pairs[0].similarity == 1.0
    assert pairs[1].secondary is None


def test_one_secondary_used_once():
    primary = [make(0, 0.0, 2.0, "甲"), make(1, 0.1, 2.1, "甲")]
    secondary = [make(0, 0.0, 2.0, "甲")]
    pairs = match_cues(primary, secondary)
    assert pairs[0].secondary is not None
    assert pairs[1].secondary is None


def test_flag_differences_and_missing():
    primary = [make(0, 0.0, 2.0, "我把这个角色的技能冷却关了"), make(1, 2.0, 4.0, "只有我有的这句")]
    secondary = [make(0, 0.0, 2.0, "我把这个角色的技能冷却管了")]
    st = flag_disagreements(primary, secondary)
    assert st.total == 2
    assert st.matched == 1
    assert st.differing == 1
    assert st.missing == 1
    assert "model_diff" in primary[0].flags
    assert primary[0].alt_text == "我把这个角色的技能冷却管了"
    assert "model_missing" in primary[1].flags
    assert st.examples[0][0].startswith("我把这个角色")


def test_identical_results_produce_no_flags():
    primary = [make(0, 0.0, 2.0, "一样的")]
    secondary = [make(0, 0.0, 2.0, "一样的")]
    st = flag_disagreements(primary, secondary)
    assert st.differing == 0 and st.missing == 0
    assert primary[0].flags == []


def test_wildly_different_text_is_flagged_as_segmentation():
    primary = [make(0, 0.0, 2.0, "那不一样的吗说白了")]
    secondary = [make(0, 0.0, 2.0, "不")]
    st = flag_disagreements(primary, secondary)
    assert st.differing == 0
    assert st.segmented == 1
    assert "model_seg" in primary[0].flags
    assert primary[0].alt_text == "不"


def test_compare_texts_does_not_mutate():
    primary = [make(0, 0.0, 2.0, "我把这个角色的技能冷却关了")]
    secondary = [make(0, 0.0, 2.0, "我把这个角色的技能冷却管了")]
    st = compare_texts(primary, secondary)
    assert isinstance(st, ConsensusStats)
    assert st.differing == 1
    assert primary[0].flags == []
    assert primary[0].alt_text == ""


def test_summary_wording():
    st = ConsensusStats(total=3, matched=2, missing=1, differing=1)
    text = st.summary()
    assert "3" in text and "1" in text
    assert st.to_dict()["total"] == 3
