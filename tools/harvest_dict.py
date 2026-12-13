"""从「同主播的一批成片」里收割专名与错形，生成词表草稿。

三条产出：
1. **错形表（高置信、零风险）**：两个模型对同一段音频给出「读音相同、写法不同」的结果，
   其中一边正好是词表里的已知写法 → 另一边就是错形，自动进 `misspellings`。
2. **新词候选**：把每条视频的识别文本交给 AI，让它挑出人名/角色/地图/黑话，
   本地再校验「确实在文本里出现过」并统计出现的视频数。
3. 报告：两份清单 + 统计，人工确认后用 `--write` 写回词表。

用法：
    python tools/harvest_dict.py --media "素材\\示例素材" --dict data/dicts/你的词表.json
    python tools/harvest_dict.py --media ... --dict ... --write      # 错形直接写回词表
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gamesub.asr import AsrEngine  # noqa: E402
from gamesub.dictionary import load_pack, save_pack  # noqa: E402
from gamesub.media import decode_audio  # noqa: E402
from gamesub.subtitles import build_cues  # noqa: E402

CACHE_DIR = Path("data/harvest")

EXTRACT_PROMPT = (
    "下面是一个游戏直播解说的语音识别文本（可能有错字）。请找出其中出现的**专有名词**："
    "角色名、游戏术语、装备/技能名、主播黑话。\n"
    "对每个专有名词，给出一对：`asr` = 文本里实际出现的写法（原样照抄），"
    "`correct` = 它正确的写法（按游戏里的官方写法；若文本里已经正确，两个字段写一样的）。\n"
    "要求：asr 必须原样出现在给定文本里；只输出 JSON："
    "{\"pairs\": [{\"asr\": \"技能冷确\", \"correct\": \"技能冷却\"}]}，最多 40 对。\n\n文本：\n"
)


def pinyin_key(text: str) -> str:
    from pypinyin import Style, lazy_pinyin

    return "".join(lazy_pinyin(text, style=Style.NORMAL, errors="ignore"))


def py_dist(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 1:
        return 9
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


_ENGINES: dict[str, AsrEngine] = {}


def get_engine(model: str) -> AsrEngine:
    """同一模型只加载一次（预热 30s+，十部片重复加载会浪费十几分钟）。"""
    engine = _ENGINES.get(model)
    if engine is None:
        engine = AsrEngine(Path("data/models") / f"faster-whisper-{model}")
        engine.load()
        engine.warmup()
        _ENGINES[model] = engine
    return engine


def transcribe(media: Path, model: str) -> list[dict]:
    cache = CACHE_DIR / f"{media.stem}.{model}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    audio = decode_audio(media, sample_rate=16000)
    engine = get_engine(model)
    t0 = time.perf_counter()
    result = engine.transcribe(
        audio, language="zh", vad_filter=True, beam_size=1, word_timestamps=False,
        initial_prompt=None,  # 收割阶段不带 prompt，避免被词表带偏
    )
    cues = build_cues(result.segments)
    data = [{"start": round(c.start, 2), "end": round(c.end, 2), "text": c.text} for c in cues]
    print(f"  {media.name} / {model}: {len(data)} 条，{time.perf_counter() - t0:.0f}s", flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def overlap(a: dict, b: dict) -> float:
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def pair_segments(primary: list[dict], secondary: list[dict]) -> list[tuple[str, str]]:
    used: set[int] = set()
    pairs = []
    for a in primary:
        best, best_ov = None, 0.0
        for i, b in enumerate(secondary):
            if i in used:
                continue
            ov = overlap(a, b)
            if ov > best_ov:
                best, best_ov = i, ov
        if best is None or best_ov <= 0:
            continue
        b = secondary[best]
        short = min(a["end"] - a["start"], b["end"] - b["start"])
        if short <= 0 or best_ov / short < 0.5:
            continue
        used.add(best)
        pairs.append(("".join(a["text"].split()), "".join(b["text"].split())))
    return pairs


def diff_variants(pairs: list[tuple[str, str]], known: dict[str, str]) -> Counter:
    """对两个模型的分歧做字符级 diff，把「一边已知写法、另一边同音不同字」挑出来。"""
    found: Counter = Counter()
    by_len = defaultdict(list)
    for form, canon in known.items():
        by_len[len(form)].append((form, canon))

    for ta, tb in pairs:
        if ta == tb:
            continue
        sm = SequenceMatcher(None, ta, tb)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "replace":
                continue
            ca, cb = ta[i1:i2], tb[j1:j2]
            if len(ca) != len(cb) or len(ca) < 2:
                continue
            for side, other in ((ca, cb), (cb, ca)):
                if side in known and other != side:
                    if len(other) == len(side) and py_dist(pinyin_key(side), pinyin_key(other)) <= 1:
                        found[(known[side], other)] += 1
                else:
                    # 两边都不是已知写法，但其中一边与已知写法同音 → 另一方算变体
                    for form, canon in by_len[len(side)]:
                        if side == form and other != form:
                            if py_dist(pinyin_key(form), pinyin_key(other)) <= 1:
                                found[(canon, other)] += 1
                        elif py_dist(pinyin_key(side), pinyin_key(form)) <= 1 and side != form:
                            found[(canon, side)] += 1
    return found


def known_forms(pack) -> dict[str, str]:
    out: dict[str, str] = {}
    for term in pack.terms:
        for f in [term.name, *term.aliases]:
            out[f] = term.name
    return out


def ai_pairs(texts: list[str], client, chunk_chars: int = 3000) -> list[tuple[str, str]]:
    """让 AI 给出「ASR 写法 → 正确写法」的对照，本地再校验 asr 确实出现过。"""
    from gamesub.ai_client import AiError

    joined = "\n".join(texts)
    found: list[tuple[str, str]] = []
    for i in range(0, len(joined), chunk_chars):
        chunk = joined[i : i + chunk_chars]
        try:
            res = client.chat(
                [{"role": "user", "content": EXTRACT_PROMPT + chunk}],
                temperature=0.2,
                json_mode=True,
                max_tokens=1500,
            )
        except AiError as exc:
            print(f"  AI 提取失败：{exc}")
            continue
        data = res.text
        start, end = data.find("{"), data.rfind("}")
        if start < 0 or end <= start:
            continue
        try:
            obj = json.loads(data[start : end + 1])
        except json.JSONDecodeError:
            continue
        for item in obj.get("pairs", []):
            asr = str(item.get("asr", "")).strip()
            correct = str(item.get("correct", "")).strip()
            if not (2 <= len(correct) <= 8 and 2 <= len(asr) <= 10):
                continue
            if asr not in joined:
                continue
            found.append((asr, correct))
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--media", required=True)
    ap.add_argument("--dict", required=True)
    ap.add_argument("--primary", default="medium")
    ap.add_argument("--secondary", default="large-v3")
    ap.add_argument("--limit-videos", type=int, default=0)
    ap.add_argument("--write", action="store_true", help="把高置信错形写回词表")
    ap.add_argument("--no-ai", action="store_true", help="不调用 AI 找新词")
    ap.add_argument("--out", default="data/harvest/report.json")
    args = ap.parse_args()

    media_dir = Path(args.media)
    dict_path = Path(args.dict)
    pack, report = load_pack(dict_path)
    if pack is None:
        print(f"词表读不出来：{report.summary()}")
        return 1

    videos = sorted([p for p in media_dir.iterdir() if p.suffix.lower() in {".mp4", ".mkv", ".mov"}])
    if args.limit_videos:
        videos = videos[: args.limit_videos]
    if not videos:
        print("没找到视频")
        return 1

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    known = known_forms(pack)
    variants: Counter = Counter()
    texts_by_video: dict[str, list[str]] = {}
    doc_hits: dict[str, set[str]] = defaultdict(set)

    def unload_all() -> None:
        for eng in _ENGINES.values():
            try:
                eng.unload()
            except Exception:  # noqa: BLE001 —— 卸载失败不该影响收割
                pass
        _ENGINES.clear()

    # 两个模型同时驻留会把 8 GB 显存顶满（实测 7.1/8.1 GB），ctranslate2 明显变慢，
    # 所以按模型分两趟跑：每趟只驻留一个模型，跑完卸载再换下一个。
    for model in (args.primary, args.secondary):
        print(f"=== 模型 {model}：{len(videos)} 部 ===", flush=True)
        for m in videos:
            transcribe(m, model)
        unload_all()
        print(f"=== {model} 跑完并卸载 ===", flush=True)

    for m in videos:
        p = transcribe(m, args.primary)
        s = transcribe(m, args.secondary)
        pairs = pair_segments(p, s)
        texts_by_video[m.stem] = [t for t, _ in pairs] + [t for _, t in pairs]
        variants.update(diff_variants(pairs, known))

    print("\n=== 已知词的同音错形（← 错形 ×次数）===")
    grouped: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for (canon, form), cnt in variants.most_common():
        grouped[canon].append((form, cnt))
    if not grouped:
        print("（这批视频里没发现同音错形）")
    for canon, items in list(grouped.items())[:20]:
        print(f"{canon:10s} ← " + ", ".join(f"{f}×{c}" for f, c in items[:6]))

    candidates: list[str] = []
    if not args.no_ai:
        from gamesub.ai_client import client_from_config
        from gamesub.config import load_config
        from gamesub.secrets import resolve_api_key

        cfg, _w = load_config(Path("data/config.toml"))
        key, _src = resolve_api_key(cfg)
        client = client_from_config(cfg, key)
        if client is None:
            print("\n（没有可用 Key，跳过 AI 找新词）")
        else:
            print("\n=== AI 给出的「ASR 写法 → 正确写法」 ===", flush=True)
            for stem, texts in texts_by_video.items():
                joined = "\n".join(texts)
                for asr, correct in ai_pairs(texts, client):
                    doc_hits[correct].add(stem)
                    if asr != correct:
                        variants[(correct, asr)] += joined.count(asr) or 1
            candidates = sorted(
                [t for t, docs in doc_hits.items() if t not in known],
                key=lambda t: (-len(doc_hits[t]), t),
            )
            for t in candidates[:40]:
                print(f"{t:10s} 出现在 {len(doc_hits[t])} 个视频")

    payload = {
        "dict": dict_path.name,
        "videos": [m.name for m in videos],
        "variants": {c: [{"form": f, "count": n} for f, n in items] for c, items in grouped.items()},
        "candidates": [{"text": t, "videos": len(doc_hits[t])} for t in candidates],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n报告写入 {out}（错形 {sum(variants.values())} 处 / 新词候选 {len(candidates)} 条）")

    if args.write and grouped:
        added = 0
        for canon, items in grouped.items():
            term = next((t for t in pack.terms if t.name == canon), None)
            if term is None:
                continue
            for form, _n in items:
                if form not in term.misspellings and form != canon and form not in term.aliases:
                    term.misspellings.append(form)
                    added += 1
        save_pack(pack, dict_path)
        print(f"已写回 {dict_path.name}：新增错形 {added} 条")
    return 0


if __name__ == "__main__":
    sys.exit(main())
