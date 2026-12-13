"""右侧预览：视频画面 + 实时字幕叠加（QPainter 绘制）、鼠标拖动改位置。

用 ``QGraphicsView`` 而不是把控件叠在 ``QVideoWidget`` 上，是因为 ``QVideoWidget``
在 Windows 上走独立视频表面，子控件不一定画得上去；``QGraphicsVideoItem`` 和
字幕项在同一个场景里，层级稳定。
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSizeF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsScene, QGraphicsView

from .styles import SubtitleStyle
from .subtitles import Cue

#: 场景坐标固定成 1080p，和样式、字幕偏移的单位一致。
SCENE_W = 1920
SCENE_H = 1080


class SubtitleItem(QGraphicsItem):
    """在画面坐标里画一条字幕（带描边/阴影/底框）。"""

    def __init__(self) -> None:
        super().__init__()
        self._text = ""
        self._style: SubtitleStyle | None = None
        self._dx = 0
        self._dy = 0
        self._w = SCENE_W
        self._h = SCENE_H

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt 命名
        return QRectF(0, 0, self._w, self._h)

    def set_frame_size(self, width: int, height: int) -> None:
        self._w = max(16, int(width))
        self._h = max(16, int(height))

    def set_text(self, text: str) -> None:
        if text == self._text:
            return
        self._text = text
        self.update()

    def set_style(self, style: SubtitleStyle) -> None:
        self._style = style
        self.update()

    def set_offsets(self, dx: int, dy: int) -> None:
        self._dx, self._dy = int(dx), int(dy)
        self.update()

    def paint(self, painter: QPainter, option, widget=None) -> None:  # noqa: ARG002
        text = (self._text or "").strip()
        style = self._style
        if not text or style is None:
            return

        height = self._h
        font = QFont(style.font)
        font.setPixelSize(style.font_px(height))
        font.setBold(bool(style.bold))
        painter.setFont(font)

        cx, baseline = style.anchor(height, self._w, self._dx, self._dy)
        width = QFontMetricsF(font).horizontalAdvance(text)
        path = QPainterPath()
        path.addText(QPointF(cx - width / 2.0, baseline), font, text)

        painter.setRenderHint(QPainter.Antialiasing, True)
        s = style.scale(height)

        if style.box:
            pad = style.outline_px(height) + max(2, round(8 * s))
            rect = path.boundingRect().adjusted(-pad, -pad * 0.55, pad, pad * 0.55)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(style.box))
            painter.drawRoundedRect(rect, 6.0 * s, 6.0 * s)

        if style.shadow:
            painter.setPen(Qt.NoPen)
            shadow = QColor(0, 0, 0, 150)
            painter.setBrush(shadow)
            painter.drawPath(path.translated(2.0 * s, 2.0 * s))

        outline_px = style.outline_px(height)
        if outline_px > 0:
            pen = QPen(QColor(style.outline))
            pen.setWidthF(outline_px * 2.0)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(path)

        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(style.fill)))
        painter.drawPath(path)


class PreviewView(QGraphicsView):
    """视频预览 + 字幕叠加。拖动字幕时发 ``moved(dx, dy)``（1080p 像素）。"""

    moved = Signal(int, int)

    def __init__(self, *, with_video: bool = True, parent=None) -> None:  # noqa: ANN001
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        scene = self.scene()
        scene.setSceneRect(0, 0, SCENE_W, SCENE_H)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor("#111111"))
        self.setMinimumHeight(190)
        self.setDragMode(QGraphicsView.NoDrag)

        self.video_item = None
        if with_video:
            try:
                from PySide6.QtMultimediaWidgets import QGraphicsVideoItem

                self.video_item = QGraphicsVideoItem()
                self.video_item.setSize(QSizeF(SCENE_W, SCENE_H))
                self.video_item.setPos(0, 0)
                scene.addItem(self.video_item)
            except Exception:  # pragma: no cover - 取决于机器上的多媒体后端
                self.video_item = None

        self.subtitle_item = SubtitleItem()
        self.subtitle_item.setAcceptedMouseButtons(Qt.NoButton)
        self.subtitle_item.setZValue(10)
        scene.addItem(self.subtitle_item)

        self._style = SubtitleStyle()
        self._cue: Cue | None = None
        self._last: QPointF | None = None

    # ---------- 外部接口 ----------
    @property
    def current_cue(self) -> Cue | None:
        return self._cue

    def set_style(self, style: SubtitleStyle) -> None:
        self._style = style
        self.subtitle_item.set_style(style)

    def set_cue(self, cue: Cue | None) -> None:
        self._cue = cue
        if cue is None:
            self.subtitle_item.set_text("")
            self.subtitle_item.set_offsets(0, 0)
            return
        self.subtitle_item.set_style(self._style)
        self.subtitle_item.set_offsets(cue.pos_x, cue.pos_y)
        self.subtitle_item.set_text(cue.text)

    def set_text(self, text: str) -> None:
        self.subtitle_item.set_text(text)

    def set_video_size(self, width: int, height: int) -> None:
        """让字幕按真实画面比例排版（场景仍是 1080p 坐标）。"""
        self.subtitle_item.set_frame_size(width, height)

    def clear(self) -> None:
        self.set_cue(None)

    # ---------- 缩放与拖动 ----------
    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.button() == Qt.LeftButton and self._cue is not None:
            self._last = self.mapToScene(event.position().toPoint())
            self.setCursor(Qt.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if self._last is not None:
            pos = self.mapToScene(event.position().toPoint())
            delta = pos - self._last
            if abs(delta.x()) >= 1 or abs(delta.y()) >= 1:
                self.moved.emit(int(round(delta.x())), int(round(delta.y())))
                self._last = pos
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._last = None
        self.unsetCursor()
        super().mouseReleaseEvent(event)
