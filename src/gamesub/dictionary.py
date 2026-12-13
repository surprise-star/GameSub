"""词表包：加载 / 校验 / 注入 / 命中 / 增删改 / AI 生成。

需求对应 v2.5 的 F3.1~F3.6、§4.1：

- 词表是一个 UTF-8 JSON 文件，含 ``game`` / ``display_name`` / ``terms``。
- 逐条校验：缺 ``name``、``category`` 非法、``aliases`` 不是数组 → 跳过该条并记原因。
- 注入只取 ``verified=true`` 的前 20 条拼 ``initial_prompt``（≤224 token）；
  ``hotwords`` 是否可用由 ``asr.supports_hotwords()`` 运行时探测。
- ``aliases`` 同时参与匹配与注入。

设计原则：本模块不联网、不依赖 Qt，方便单测；AI 生成只负责「拼提示词」和
「解析 AI 返回的 JSON」，真正的 HTTP 调用在 P4 的 ``ai.py`` 里做。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

CATEGORIES = ("map", "weapon", "role", "term")
MAX_INJECT_TERMS = 20
PROMPT_TOKEN_BUDGET = 224

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class Term:
    """一个术语。

    - ``aliases``：合法的别名（同一个东西的另一种正确叫法），参与匹配与注入。
    - ``misspellings``：**错误写法 / 同音误听**（如「老张」之于「示例词」），不参与匹配，
      只用于事后把错形替换成正名（见 :func:`normalize_misspellings`）。
    """

    name: str
    category: str = "term"
    aliases: list[str] = field(default_factory=list)
    verified: bool = False
    misspellings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "category": self.category,
            "aliases": list(self.aliases),
            "verified": self.verified,
            "misspellings": list(self.misspellings),
        }

    def display(self) -> str:
        """注入用的一行：``Dust II（沙二/沙漠2）``；别名与名称重复时去掉。"""
        aliases = [a for a in self.aliases if a and a != self.name]
        if not aliases:
            return self.name
        return f"{self.name}（{'/'.join(aliases)}）"


@dataclass
class DictPack:
    """一个词表包。``path`` 为 None 表示还没落盘（例如刚从 AI 生成、待保存）。"""

    game: str
    terms: list[Term] = field(default_factory=list)
    display_name: str = ""
    game_version: str = ""
    generated_at: str = ""
    source: str = ""
    path: Path | None = None

    @property
    def title(self) -> str:
        return self.display_name or self.game

    def verified_terms(self) -> list[Term]:
        return [t for t in self.terms if t.verified]

    def find(self, name: str) -> Term | None:
        key = name.strip().lower()
        for term in self.terms:
            if term.name.strip().lower() == key:
                return term
        return None

    def to_dict(self) -> dict:
        return {
            "game": self.game,
            "display_name": self.display_name or self.game,
            "game_version": self.game_version,
            "generated_at": self.generated_at,
            "source": self.source,
            "terms": [t.to_dict() for t in self.terms],
        }


@dataclass
class LoadReport:
    """导入报告：成功几条、跳过几条、为什么。"""

    path: Path | None = None
    loaded: int = 0
    skipped: list[str] = field(default_factory=list)
    ok: bool = True
    error: str = ""

    def summary(self) -> str:
        if not self.ok:
            return f"词表读取失败：{self.error}"
        if not self.skipped:
            return f"成功 {self.loaded} 条"
        return f"成功 {self.loaded} 条，跳过 {len(self.skipped)} 条"


# --------------------------------------------------------------------------- #
# 校验与加载
# --------------------------------------------------------------------------- #
def _parse_term(raw: object, index: int) -> tuple[Term | None, str | None]:
    """校验一条术语；返回 (术语, 跳过原因)，两者恰有一个非 None。"""
    where = f"第 {index + 1} 条"
    if not isinstance(raw, dict):
        return None, f"{where}：不是对象"

    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        return None, f"{where}：缺少 name"

    category = raw.get("category", "term")
    if category not in CATEGORIES:
        return None, f"{where}（{name}）：category 非法（{category!r}）"

    aliases_raw = raw.get("aliases", [])
    if not isinstance(aliases_raw, list):
        return None, f"{where}（{name}）：aliases 不是数组"

    aliases = [a.strip() for a in aliases_raw if isinstance(a, str) and a.strip()]

    miss_raw = raw.get("misspellings", [])
    if not isinstance(miss_raw, list):
        return None, f"{where}（{name}）：misspellings 不是数组"
    misspellings = [m.strip() for m in miss_raw if isinstance(m, str) and m.strip()]

    verified = raw.get("verified", False)
    return (
        Term(
            name=name.strip(),
            category=category,
            aliases=aliases,
            verified=bool(verified),
            misspellings=misspellings,
        ),
        None,
    )


def pack_from_mapping(data: object, *, path: Path | None = None, fallback_game: str = "") -> tuple[DictPack | None, LoadReport]:
    """把已解析的 JSON 对象变成 ``DictPack``；坏条目进跳过清单，不抛异常。"""
    report = LoadReport(path=path)

    if isinstance(data, list):
        # 宽容：有人会直接给一个 terms 数组，用文件名兜底当游戏名。
        data = {"game": fallback_game, "terms": data}
        report.skipped.append("顶层不是对象，已按 terms 数组处理")
    if not isinstance(data, dict):
        return None, LoadReport(path=path, ok=False, error="顶层既不是对象也不是数组")

    game = data.get("game")
    if not isinstance(game, str) or not game.strip():
        game = fallback_game
    if not game:
        return None, LoadReport(path=path, ok=False, error="缺少 game 字段，且无法从文件名推断")

    raw_terms = data.get("terms")
    if not isinstance(raw_terms, list):
        return None, LoadReport(path=path, ok=False, error="terms 不是数组")

    terms: list[Term] = []
    seen: set[str] = set()
    for i, raw in enumerate(raw_terms):
        term, reason = _parse_term(raw, i)
        if term is None:
            report.skipped.append(reason or f"第 {i + 1} 条：未知问题")
            continue
        key = term.name.lower()
        if key in seen:
            report.skipped.append(f"第 {i + 1} 条（{term.name}）：重名")
            continue
        seen.add(key)
        terms.append(term)

    pack = DictPack(
        game=game.strip(),
        terms=terms,
        display_name=str(data.get("display_name") or game),
        game_version=str(data.get("game_version") or ""),
        generated_at=str(data.get("generated_at") or ""),
        source=str(data.get("source") or ""),
        path=path,
    )
    report.loaded = len(terms)
    return pack, report


def load_pack(path: Path) -> tuple[DictPack | None, LoadReport]:
    """读一个词表文件。任何异常都变成报告，不向上抛。"""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        return None, LoadReport(path=path, ok=False, error=f"读不到文件：{exc}")

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, LoadReport(path=path, ok=False, error=f"JSON 解析失败：第 {exc.lineno} 行 {exc.msg}")

    return pack_from_mapping(data, path=path, fallback_game=path.stem)


def load_dir(dict_dir: Path) -> list[tuple[DictPack | None, LoadReport]]:
    """加载目录下所有 ``*.json``；坏包也返回，交给调用方展示报告。"""
    dict_dir = Path(dict_dir)
    if not dict_dir.exists():
        return []
    return [load_pack(p) for p in sorted(dict_dir.glob("*.json"))]


def save_pack(pack: DictPack, path: Path | None = None) -> Path:
    """原子写入（先写 .tmp 再替换），不留半截文件。"""
    target = Path(path or pack.path or f"{pack.game}.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(pack.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    pack.path = target
    return target


# --------------------------------------------------------------------------- #
# 注入：initial_prompt / hotwords
# --------------------------------------------------------------------------- #
def approx_tokens(text: str) -> float:
    """粗估 token：中日韩字符按 1 计，其它字符按 0.3 计。

    这里不引入 tokenizer（多一个重依赖），224 的红线只需要「别超太多」。
    """
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff")
    return cjk + (len(text) - cjk) * 0.3


def terms_for_prompt(
    pack: DictPack,
    *,
    limit: int = MAX_INJECT_TERMS,
    budget: float = PROMPT_TOKEN_BUDGET,
) -> str:
    """把 verified 术语拼成 ``initial_prompt`` 的一句话。

    只取前 ``limit`` 条、总长不超过 ``budget`` 个 token（按 ``approx_tokens`` 估）。
    """
    verified = pack.verified_terms()[:limit]
    if not verified:
        return ""

    parts: list[str] = []
    used = approx_tokens("游戏术语：")
    for term in verified:
        piece = term.display()
        cost = approx_tokens(piece) + approx_tokens("、")
        if used + cost > budget:
            break
        parts.append(piece)
        used += cost
    if not parts:
        return ""
    return "游戏术语：" + "、".join(parts)


def hotwords_for(pack: DictPack, *, limit: int = MAX_INJECT_TERMS) -> str:
    """``hotwords`` 参数用的空格分隔串（名称 + 别名）。

    faster-whisper 只是把它拼进 prompt，这里保持「不超 20 条 + 预算内」。
    """
    words: list[str] = []
    seen: set[str] = set()
    used = 0.0
    for term in pack.verified_terms():
        for word in [term.name, *term.aliases]:
            key = word.strip()
            if not key or key.lower() in seen:
                continue
            cost = approx_tokens(key) + 1
            if len(words) >= limit * 2 or used + cost > PROMPT_TOKEN_BUDGET:
                return " ".join(words)
            seen.add(key.lower())
            words.append(key)
            used += cost
    return " ".join(words)


# --------------------------------------------------------------------------- #
# 命中统计
# --------------------------------------------------------------------------- #
def term_hits(text: str, pack: DictPack | None) -> list[str]:
    """返回 ``text`` 里命中的术语名（大小写不敏感；中文按子串匹配）。"""
    if pack is None or not text:
        return []
    lowered = text.lower()
    hits: list[str] = []
    for term in pack.terms:
        for word in [term.name, *term.aliases]:
            if word and word.lower() in lowered:
                hits.append(term.name)
                break
    return hits


def misspelling_pairs(pack: DictPack | None) -> list[tuple[str, str]]:
    """``[(错形, 正名), ...]``，长的在前（避免「老张」先于「老张寒」被替换）。"""
    if pack is None:
        return []
    pairs: list[tuple[str, str]] = []
    for term in pack.terms:
        for wrong in term.misspellings:
            wrong = wrong.strip()
            if wrong and wrong != term.name:
                pairs.append((wrong, term.name))
    pairs.sort(key=lambda p: len(p[0]), reverse=True)
    return pairs


def normalize_misspellings(text: str, pack: DictPack | None) -> str:
    """把术语的「错误写法」替换成正名（如 老张 → 示例词）。

    只替换 ``misspellings`` 里显式登记的错形，不动 ``aliases``（那是合法别名，
    比如「银狼小姐」不该被改写成「银狼」）。
    """
    if not text:
        return text
    for wrong, right in misspelling_pairs(pack):
        if wrong in text:
            text = text.replace(wrong, right)
    return text


# --------------------------------------------------------------------------- #
# 增删改
# --------------------------------------------------------------------------- #
def add_term(pack: DictPack, term: Term) -> None:
    if pack.find(term.name):
        raise ValueError(f"术语已存在：{term.name}")
    if term.category not in CATEGORIES:
        raise ValueError(f"category 非法：{term.category}")
    pack.terms.append(term)


def update_term(pack: DictPack, key: str, **fields: object) -> Term:
    term = pack.find(key)
    if term is None:
        raise KeyError(key)
    if "name" in fields and fields["name"]:
        new_name = str(fields["name"]).strip()
        if new_name and new_name.lower() != term.name.lower() and pack.find(new_name):
            raise ValueError(f"术语已存在：{new_name}")
        term.name = new_name
    if "category" in fields and fields["category"]:
        category = str(fields["category"])
        if category not in CATEGORIES:
            raise ValueError(f"category 非法：{category}")
        term.category = category
    if "aliases" in fields and fields["aliases"] is not None:
        aliases = fields["aliases"]
        if not isinstance(aliases, list):
            raise ValueError("aliases 必须是数组")
        term.aliases = [str(a).strip() for a in aliases if str(a).strip()]
    if "misspellings" in fields and fields["misspellings"] is not None:
        misspellings = fields["misspellings"]
        if not isinstance(misspellings, list):
            raise ValueError("misspellings 必须是数组")
        term.misspellings = [str(m).strip() for m in misspellings if str(m).strip()]
    if "verified" in fields and fields["verified"] is not None:
        term.verified = bool(fields["verified"])
    return term


def remove_term(pack: DictPack, key: str) -> None:
    term = pack.find(key)
    if term is None:
        raise KeyError(key)
    pack.terms.remove(term)


def duplicate_pack(pack: DictPack, new_game: str, *, display_name: str = "") -> DictPack:
    """同名包另存为副本（F3.3 的「另存为」）。"""
    new_game = new_game.strip()
    if not new_game:
        raise ValueError("新包名不能为空")
    return DictPack(
        game=new_game,
        terms=[
            Term(t.name, t.category, list(t.aliases), t.verified, list(t.misspellings))
            for t in pack.terms
        ],
        display_name=display_name or new_game,
        game_version=pack.game_version,
        generated_at=pack.generated_at,
        source=pack.source,
    )


# --------------------------------------------------------------------------- #
# AI 生成（只拼提示词、解析结果；HTTP 调用在 P4）
# --------------------------------------------------------------------------- #
def build_generate_prompt(game: str, slug: str = "") -> str:
    """F3.6 / 12.1 的词表生成提示词。"""
    slug = slug or game
    return (
        f"你在为游戏《{game}》整理字幕识别用的术语表。\n"
        "只列你能确定的名称，宁缺毋滥。\n"
        '输出 JSON：\n{"game":"' + slug + '","terms":[{"name":"","category":"map|weapon|role|term","aliases":[]}]}\n'
        "要求：\n"
        "- 覆盖地图名、武器名、角色/干员名、战术术语、玩家黑话\n"
        "- aliases 填中文音译、简称、常见误听写法\n"
        "- 不确定的不要编造\n"
        "- 总数 120~250 条"
    )


def parse_generated(text: str, *, game: str = "") -> tuple[DictPack | None, LoadReport]:
    """解析 AI 返回的 JSON（容忍 ```json 围栏）；默认全部 ``verified=false``。"""
    match = _FENCE_RE.search(text or "")
    payload = match.group(1) if match else (text or "")

    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        # 再试一次：截取第一个 { 到最后一个 }
        start, end = payload.find("{"), payload.rfind("}")
        if start < 0 or end <= start:
            return None, LoadReport(ok=False, error="AI 返回里找不到 JSON")
        try:
            data = json.loads(payload[start : end + 1])
        except json.JSONDecodeError as exc:
            return None, LoadReport(ok=False, error=f"AI 返回的 JSON 解析失败：{exc}")

    pack, report = pack_from_mapping(data, fallback_game=game)
    if pack is not None:
        pack.source = "ai"
        for term in pack.terms:
            term.verified = False
    return pack, report
