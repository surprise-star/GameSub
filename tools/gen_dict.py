"""用 AI 生成一份词表包（F3.6 的第一半：生成 + 落盘）。

用法：
    python tools/gen_dict.py --game "崩坏：星穹铁道" --slug hsr [--out data/dicts/hsr.json] [--force]

生成的条目默认 `verified=false`（F3.6），需要人工把确认过的改成 true 才会注入模型。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gamesub.ai_client import client_from_config  # noqa: E402
from gamesub.config import load_config  # noqa: E402
from gamesub.dictionary import build_generate_prompt, parse_generated, save_pack  # noqa: E402
from gamesub.paths import Paths  # noqa: E402
from gamesub.secrets import resolve_api_key  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", required=True, help="游戏全名，例如 崩坏：星穹铁道")
    parser.add_argument("--slug", required=True, help="文件名/游戏标识，例如 hsr")
    parser.add_argument("--out", default="", help="输出路径，默认 data/dicts/<slug>.json")
    parser.add_argument("--force", action="store_true", help="允许覆盖已有文件")
    args = parser.parse_args()

    paths = Paths().ensure()
    cfg, _ = load_config(paths.config_file)
    key, source = resolve_api_key(cfg)
    if not key:
        print("没有可用的 API Key：先在设置里存，或设环境变量 GAMESUB_API_KEY")
        return 2

    client = client_from_config(cfg, key)
    print(f"生成词表：{args.game}（{client.describe()}，Key 来源 {source}）")
    prompt = build_generate_prompt(args.game, args.slug)
    result = client.chat(
        [
            {"role": "system", "content": "你是游戏术语整理助手，只输出 JSON。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=8000,
        json_mode=True,
    )
    print(f"模型 {result.model}：输入 {result.prompt_tokens} tokens，输出 {result.completion_tokens} tokens")

    pack, report = parse_generated(result.text, game=args.slug)
    if pack is None:
        print(f"解析失败：{report.error}")
        print(result.text[:800])
        return 1
    pack.display_name = args.game
    pack.source = "ai"
    if report.skipped:
        print(f"跳过 {len(report.skipped)} 条：{'；'.join(report.skipped[:5])}")

    out = Path(args.out) if args.out else paths.dicts_dir / f"{args.slug}.json"
    if out.exists() and not args.force:
        print(f"已存在：{out}（加 --force 覆盖）")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    save_pack(pack, out)

    by_cat: dict[str, int] = {}
    for term in pack.terms:
        by_cat[term.category] = by_cat.get(term.category, 0) + 1
    print(f"已保存 {out}：{len(pack.terms)} 条 {by_cat}，全部 verified=false")
    for term in pack.terms[:15]:
        print(f"  {term.category:6s} {term.name}" + (f"（{'/'.join(term.aliases)}）" if term.aliases else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
