"""主播档案（persona）：给校对 AI 一段「这是谁、他平时怎么说」的背景。

设计原则（重要）：
- 档案只影响**校对措辞**（怎么断句、哪些词是口癖要保留、哪些称呼是固定的），
  不参与识别、不参与术语替换——那两件事分别由词表和错形表确定性完成。
- 档案是**纯文本背景**，不是规则。提示词里必须保留「拿不准就保留原样」，
  否则 AI 会为了「像主播」而改写原话（这是最危险的失败模式）。
- 一个词表可以配一份档案，命名约定：`personas/<词表文件名去掉 .json>.json`。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

MAX_PROFILE_CHARS = 1200  # 档案太长会挤占术语表与上下文预算


@dataclass
class Persona:
    name: str = ""                       # 主播称呼，如「主播甲」
    nicknames: list[str] = field(default_factory=list)  # 观众/他本人怎么叫自己
    catchphrases: list[str] = field(default_factory=list)  # 口癖，必须原样保留
    speaking_style: list[str] = field(default_factory=list)  # 说话习惯（短句、数字念法等）
    lore: list[str] = field(default_factory=list)  # 固定梗、身份设定
    avoid: list[str] = field(default_factory=list)  # 明确不希望出现的改写

    def is_empty(self) -> bool:
        return not any([self.name, self.nicknames, self.catchphrases,
                        self.speaking_style, self.lore, self.avoid])

    def prompt_block(self) -> str:
        """拼成一段给 AI 的背景说明；空档案返回空串。"""
        if self.is_empty():
            return ""
        lines: list[str] = ["主播背景（用于判断哪些写法是「他本来就这么说」，不是错字）："]
        if self.name:
            lines.append(f"- 主播叫「{self.name}」。")
        if self.nicknames:
            lines.append(f"- 观众与他自己会叫他：{'、'.join(self.nicknames)}，这些都要原样保留。")
        if self.catchphrases:
            lines.append(f"- 口癖（必须原样保留，不要改成书面语）：{'、'.join(self.catchphrases)}。")
        if self.speaking_style:
            lines.append("- 说话习惯：" + "；".join(self.speaking_style) + "。")
        if self.lore:
            lines.append("- 固定梗/设定：" + "；".join(self.lore) + "。")
        if self.avoid:
            lines.append("- 不要：" + "；".join(self.avoid) + "。")
        lines.append("- 以上只用于判断「是不是错字」，不要为了贴合人设改写原话；拿不准就保留原样。")
        text = "\n".join(lines)
        return text[:MAX_PROFILE_CHARS]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "nicknames": list(self.nicknames),
            "catchphrases": list(self.catchphrases),
            "speaking_style": list(self.speaking_style),
            "lore": list(self.lore),
            "avoid": list(self.avoid),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Persona":
        def _list(key: str) -> list[str]:
            value = data.get(key) or []
            if isinstance(value, str):
                return [value]
            return [str(v) for v in value if v]

        return cls(
            name=str(data.get("name", "")),
            nicknames=_list("nicknames"),
            catchphrases=_list("catchphrases"),
            speaking_style=_list("speaking_style"),
            lore=_list("lore"),
            avoid=_list("avoid"),
        )


def load_persona(path: Path | str) -> Persona | None:
    """读一份档案；文件不存在或格式坏了都返回 None（宁可没有背景，也不要崩）。"""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return Persona.from_dict(data)


def save_persona(persona: Persona, path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(persona.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def persona_for_dict(personas_dir: Path | str, dict_path: Path | str | None) -> Persona | None:
    """按命名约定找词表配套的档案：personas/<词表名>.json。"""
    if not dict_path:
        return None
    stem = Path(dict_path).stem
    return load_persona(Path(personas_dir) / f"{stem}.json")


def cue_display_text(text: str) -> str:
    """调试用：把档案块压成一行。"""
    return " ".join(text.split())
