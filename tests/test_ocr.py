"""画面文字辅助（F2.11）的单测：只订正同音专名，不碰常用词。"""
from __future__ import annotations

from gamesub.dictionary import DictPack, Term
from gamesub.ocr import (
    OcrToken,
    apply_ocr_fixes,
    known_forms,
    merge_tokens,
    pinyin_key,
    py_dist,
    save_cache,
    load_cache,
)
from gamesub.subtitles import Cue


def make_pack() -> DictPack:
    return DictPack(
        game="崩坏：星穹铁道",
        terms=[
            Term("符玄", "role", aliases=["符玄大人"]),
            Term("符玄", "role"),
            Term("银狼", "role", aliases=["板鸭"], misspellings=["银郎"]),
            Term("专武", "term"),
        ],
    )


def make_cue(text: str, start: float = 0.0, end: float = 2.0) -> Cue:
    return Cue(index=0, start=start, end=end, text=text)


def test_known_forms_maps_misspellings():
    forms = known_forms(make_pack())
    assert forms["银郎"] == "银狼"
    assert forms["板鸭"] == "银狼"
    assert forms["符玄大人"] == "符玄"


def test_homophone_screen_word_fixes_text():
    pack = make_pack()
    cues = [make_cue("我抽到了服悬")]
    tokens = [OcrToken("符玄", 0.2, 1.8, 0.95)]
    assert apply_ocr_fixes(cues, tokens, pack) == 1
    assert cues[0].text == "我抽到了符玄"
    assert "ocr_fix" in cues[0].flags


def test_common_words_are_not_replaced():
    pack = make_pack()
    cues = [make_cue("他已经抽到了")]
    # 「已经」是常用词，不在词表里 → 即使画面出现了也不改
    tokens = [OcrToken("已经", 0.0, 2.0, 0.99)]
    assert apply_ocr_fixes(cues, tokens, pack) == 0
    assert cues[0].text == "他已经抽到了"


def test_time_window_mismatch_is_ignored():
    pack = make_pack()
    cues = [make_cue("我抽到了服悬", start=0.0, end=2.0)]
    tokens = [OcrToken("符玄", 30.0, 32.0, 0.99)]
    assert apply_ocr_fixes(cues, tokens, pack) == 0
    assert cues[0].text == "我抽到了服悬"


def test_word_not_in_dict_is_ignored():
    pack = make_pack()
    cues = [make_cue("我们抽卡")]
    tokens = [OcrToken("抽卡", 0.0, 2.0, 0.99)]  # 画面词不在词表
    assert apply_ocr_fixes(cues, tokens, pack) == 0


def test_existing_correct_name_is_kept():
    pack = make_pack()
    cues = [make_cue("我抽到了符玄")]
    tokens = [OcrToken("符玄", 0.0, 2.0, 0.99)]
    assert apply_ocr_fixes(cues, tokens, pack) == 0
    assert "ocr_fix" not in cues[0].flags


def test_merge_tokens_joins_consecutive_same_text():
    tokens = [
        OcrToken("符玄", 0.0, 0.5),
        OcrToken("符玄", 0.6, 1.0),
        OcrToken("银狼", 5.0, 5.5),
    ]
    merged = merge_tokens(tokens)
    assert len(merged) == 2
    assert merged[0].text == "符玄"
    assert merged[0].start == 0.0 and merged[0].end == 1.0


def test_cache_roundtrip(tmp_path):
    tokens = [OcrToken("符玄", 1.0, 2.0, 0.9)]
    path = tmp_path / "a.ocr.json"
    save_cache(path, tokens)
    loaded = load_cache(path)
    assert loaded is not None
    assert loaded[0].text == "符玄"
    assert load_cache(tmp_path / "missing.json") is None


def test_pinyin_helpers():
    assert py_dist(pinyin_key("服悬"), pinyin_key("符玄")) == 0
    assert py_dist(pinyin_key("服悬"), pinyin_key("银狼")) > 0
