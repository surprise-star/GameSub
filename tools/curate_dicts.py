"""把 AI 生成的词表草稿人工校一遍：改分类、删幻觉条目、去重复别名、标 verified。

一次性脚本，但保留下来便于以后换游戏时照抄改列表。
用法：python tools/curate_dicts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gamesub.dictionary import DictPack, Term, load_pack, save_pack  # noqa: E402
from gamesub.paths import Paths  # noqa: E402

# 暗区突围：无限 —— 删掉不属于塔科夫类搜打撤的条目（毒圈/空投是吃鸡概念），以及标题词
AB_REMOVE = {"毒圈", "空投", "安全区", "无限", "突围"}
AB_RECATEGORY = {
    "手雷": "term",
    "闪光弹": "term",
    "烟雾弹": "term",
    "燃烧瓶": "term",
    "震爆弹": "term",
    "近战武器": "term",
    "战术匕首": "term",
    "霰弹枪": "term",
    "卡莫纳": "map",
}
AB_VERIFIED = [
    "农场", "山谷", "北山", "军港", "电视台", "矿区", "前线要塞", "港口",
    "M4A1", "AK-12", "AKM", "HK416", "SCAR-L", "MP5", "UMP45", "AWM",
    "撤离点", "柯恩币", "弹挂", "三级甲",
]

HSR_REMOVE = {"二相乐园"}
HSR_RECATEGORY: dict[str, str] = {}
HSR_VERIFIED = [
    "星穹列车", "贝洛伯格", "仙舟罗浮", "匹诺康尼",
    "模拟宇宙", "差分宇宙", "忘却之庭",
    "星神", "命途", "星核", "遗器", "光锥", "行迹", "星魂", "跃迁",
    "开拓者", "三月七", "丹恒", "流萤", "黄泉",
]


def curate(src: Path, dst: Path, display_name: str, remove: set[str], recat: dict[str, str], verified: list[str]) -> DictPack:
    pack, report = load_pack(src)
    assert pack is not None, report.error

    kept: list[Term] = []
    seen: set[str] = set()
    dropped: list[str] = []
    for term in pack.terms:
        if term.name in remove or term.name in seen:
            dropped.append(term.name)
            continue
        seen.add(term.name)
        term.category = recat.get(term.name, term.category)
        term.aliases = [a for a in term.aliases if a and a != term.name]
        term.verified = term.name in set(verified)
        kept.append(term)

    kept.sort(key=lambda t: (not t.verified, t.category, t.name))
    out = DictPack(
        game=pack.game,
        terms=kept,
        display_name=display_name,
        game_version=pack.game_version,
        source="ai+human",
        path=dst,
    )
    save_pack(out, dst)
    missing = [name for name in verified if name not in seen]
    print(f"{dst.name}: {len(kept)} 条（verified {sum(t.verified for t in kept)}），删除 {len(dropped)}：{'、'.join(dropped)}")
    if missing:
        print(f"  ⚠ 想标 verified 但不存在：{'、'.join(missing)}")
    return out


def main() -> int:
    paths = Paths().ensure()
    dd = paths.dicts_dir

    curate(dd / "_draft_ab.json", dd / "arena-breakout-infinite.json", "暗区突围：无限", AB_REMOVE, AB_RECATEGORY, AB_VERIFIED)
    curate(dd / "_draft_hsr.json", dd / "honkai-star-rail.json", "崩坏：星穹铁道", HSR_REMOVE, HSR_RECATEGORY, HSR_VERIFIED)

    for name in ("_draft_ab.json", "_draft_hsr.json"):
        (dd / name).unlink(missing_ok=True)
    print("草稿已删除")
    return 0


if __name__ == "__main__":
    sys.exit(main())
