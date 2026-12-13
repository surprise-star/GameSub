"""一条可拖动的时间轴：拖字幕条本身＝整体平移，拖两端＝拉长/缩短。

纯几何部分（时间↔像素、命中区判定）写成模块级函数，方便单测；Qt 部分只负责画和收鼠标事件。
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .review import MIN_CUE_DURATION, neighbors, set_edge, shift_cue
from .subtitles import Cue

#: 拖动判定：离条子两端多少像素内算「拉边」。
EDGE_PX = 7.0
#: 可见窗口在当前条左右各留多少秒。
PAD_LEFT = 2.5
PAD_RIGHT = 5.0
#: 窗口最短时长，避免短条被放得过大。
MIN_WINDOW = 6.0


def visible_range(cue: Cue, duration: float = 0.0) -> tuple[float, float]:
    """当前条左右各留一点余量；有总时长时把它夹在片长内。"""
    start = max(0.0, cue.start - PAD_LEFT)
    end = cue.end + PAD_RIGHT
    if duration > 0:
        end = min(max(end, start + MIN_WINDOW), duration)
        start = max(0.0, min(start, end - MIN_WINDOW))
    if end - start < MIN_WINDOW:
        end = start + MIN_WINDOW
    return start, end


def time_to_x(t: float, t0: float, t1: float, width: float) -> float:
    span = max(1e-6, t1 - t0)
    return (t - t0) / span * max(1.0, width)


def x_to_time(x: float, t0: float, t1: float, width: float) -> float:
    span = max(1e-6, t1 - t0)
    return t0 + (x / max(1.0, width)) * span


def hit_zone(x: float, bar_x0: float, bar_x1: float, edge: float = EDGE_PX) -> str | None:
    """点在条子的哪一段：``start`` / ``end`` / ``body`` / ``None``。"""
    if x < bar_x0 - edge or x > bar_x1 + edge:
        return None
    if abs(x - bar_x0) <= edge:
        return "start"
    if abs(x - bar_x1) <= edge:
        return "end"
    if bar_x0 <= x <= bar_x1:
        return "body"
    return None


class CueTimeline(QWidget):
    """显示当前条附近几秒，拖条＝平移、拖两端＝改起止。"""

    changed = Signal(int)

    def __init__(self, parent=None) -> None:  # noqa: ANN001
        super().__init__(parent)
        self.setMinimumHeight(64)
        self.setMaximumHeight(84)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.setToolTip("拖中间的条＝整体平移；拖左右两端＝改开始/结束时间")

        self._cues: list[Cue] = []
        self._index = -1
        self._duration = 0.0
        self._position = 0.0
        self._mode: str | None = None
        self._last_x: float | None = None
        self._t0 = 0.0
        self._t1 = 1.0

    # ---------- 外部接口 ----------
    def set_cues(self, cues: list[Cue]) -> None:
        self._cues = cues
        self.update()

    def set_index(self, index: int) -> None:
        self._index = index
        self.update()

    def set_duration(self, duration: float) -> None:
        self._duration = max(0.0, float(duration))
        self.update()

    def set_position(self, seconds: float) -> None:
        self._position = max(0.0, float(seconds))
        self.update()

    @property
    def current(self) -> Cue | None:
        if 0 <= self._index < len(self._cues):
            return self._cues[self._index]
        return None

    # ---------- 绘制 ----------
    def _bar_rect(self, cue: Cue) -> QRectF:
        w = self.width()
        x0 = time_to_x(cue.start, self._t0, self._t1, w)
        x1 = time_to_x(cue.end, self._t0, self._t1, w)
        return QRectF(x0, 22.0, max(4.0, x1 - x0), 24.0)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#141a24"))

        cue = self.current
        if cue is None:
            painter.setPen(QColor("#8b93a7"))
            painter.drawText(self.rect(), Qt.AlignCenter, "选中一条字幕后，这里可以拖动调整时间")
            return

        self._t0, self._t1 = visible_range(cue, self._duration)
        w = float(self.width())

        # 刻度：整秒
        painter.setFont(QFont("Consolas", 8))
        tick = int(self._t0)
        while tick <= self._t1 + 0.001:
            if tick >= self._t0:
                x = time_to_x(float(tick), self._t0, self._t1, w)
                painter.setPen(QPen(QColor("#2a3346")))
                painter.drawLine(QPointF(x, 16), QPointF(x, 52))
                painter.setPen(QColor("#7d879c"))
                painter.drawText(QPointF(x + 2, 14), f"{tick}s")
            tick += 1

        # 其它条：灰色
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#2f3a4f"))
        for other in self._cues:
            if other is cue or other.end < self._t0 or other.start > self._t1:
                continue
            painter.drawRoundedRect(self._bar_rect(other), 4, 4)

        # 当前条：高亮 + 两端把手
        rect = self._bar_rect(cue)
        painter.setBrush(QColor("#3f7bd9"))
        painter.drawRoundedRect(rect, 5, 5)
        painter.setBrush(QColor("#d7e4ff"))
        painter.drawRect(QRectF(rect.left() - 2, rect.top(), 4, rect.height()))
        painter.drawRect(QRectF(rect.right() - 2, rect.top(), 4, rect.height()))

        painter.setPen(QColor("#c9d4ea"))
        painter.setFont(QFont("Consolas", 8))
        label = f"{cue.start:.2f}s → {cue.end:.2f}s（{cue.end - cue.start:.2f}s）"
        painter.drawText(QPointF(4, self.height() - 4), label)

        # 播放头
        if self._t0 <= self._position <= self._t1:
            px = time_to_x(self._position, self._t0, self._t1, w)
            painter.setPen(QPen(QColor("#ff7a45"), 1.5))
            painter.drawLine(QPointF(px, 6), QPointF(px, 54))

    # ---------- 拖动 ----------
    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        cue = self.current
        if cue is None or event.button() != Qt.LeftButton:
            return
        rect = self._bar_rect(cue)
        zone = hit_zone(event.position().x(), rect.left(), rect.right())
        if zone is None:
            return
        self._mode = zone
        self._last_x = event.position().x()
        self.setCursor(Qt.SizeHorCursor if zone != "body" else Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        cue = self.current
        if cue is None:
            return
        rect = self._bar_rect(cue)
        if self._mode is None:
            zone = hit_zone(event.position().x(), rect.left(), rect.right())
            self.setCursor(
                Qt.SizeHorCursor if zone in ("start", "end") else (Qt.OpenHandCursor if zone == "body" else Qt.ArrowCursor)
            )
            return

        x = event.position().x()
        dt = x_to_time(x, self._t0, self._t1, self.width()) - x_to_time(
            self._last_x or x, self._t0, self._t1, self.width()
        )
        self._last_x = x
        prev_end, next_start = neighbors(self._cues, self._index)
        idx = self._index

        if self._mode == "body":
            if shift_cue(cue, dt, prev_end=prev_end, next_start=next_start):
                self.changed.emit(idx)
        elif self._mode == "start":
            _shift_edge(cue, "start", dt, prev_end, next_start, self.changed, idx)
        elif self._mode == "end":
            _shift_edge(cue, "end", dt, prev_end, next_start, self.changed, idx)
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._mode = None
        self._last_x = None
        self.unsetCursor()


def _shift_edge(cue, edge, dt, prev_end, next_start, changed, idx) -> None:  # noqa: ANN001
    value = cue.start if edge == "start" else cue.end
    target = value + dt
    if edge == "start":
        target = min(target, cue.end - MIN_CUE_DURATION)
        target = max(target, prev_end)
    else:
        target = max(target, cue.start + MIN_CUE_DURATION)
        target = min(target, next_start)
    if set_edge(cue, edge, target, prev_end=prev_end, next_start=next_start):
        changed.emit(idx)
