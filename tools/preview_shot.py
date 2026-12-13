"""把预览面板渲染成 PNG（不依赖真实视频/显卡），用于检查样式与位置。

用法：
    python tools/preview_shot.py [输出路径]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PySide6.QtCore import QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFontDatabase, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from gamesub.preview import SCENE_H, SCENE_W, SubtitleItem  # noqa: E402
from gamesub.styles import PRESETS  # noqa: E402

# offscreen 平台没有字体目录，手动把系统雅黑挂进来（真机上由系统直接提供）。
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhl.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
]


def _load_fonts() -> None:
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            QFontDatabase.addApplicationFont(path)


def render(out: Path, style_key: str = "default", text: str = "示例词，只要你给我把技能点满", dx: int = 0, dy: int = 0) -> None:
    app = QApplication.instance() or QApplication([])  # noqa: F841
    _load_fonts()
    img = QImage(SCENE_W, SCENE_H, QImage.Format.Format_RGB32)
    img.fill(QColor("#101725"))
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    item = SubtitleItem()
    item.set_frame_size(SCENE_W, SCENE_H)
    item.set_style(PRESETS[style_key])
    item.set_text(text)
    item.set_offsets(dx, dy)
    item.setPos(0, 0)

    # 只画字幕层，背景用一个假画面。
    painter.fillRect(QRectF(0, 0, SCENE_W, SCENE_H), QColor("#101725"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#16203a"))
    painter.drawRect(QRectF(0, SCENE_H * 0.72, SCENE_W, SCENE_H * 0.28))

    painter.save()
    painter.translate(0, 0)
    item.paint(painter, None, None)
    painter.restore()
    painter.end()

    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out))
    print(f"wrote {out}")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/preview_demo.png")
    render(target)
