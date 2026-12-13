"""界面冒烟：offscreen 起一次窗口，灌假数据，检查表格、词表下拉与取回逻辑。

不弹窗、不需要显卡、不跑模型；用临时目录当 GAMESUB_HOME，跑完删掉。
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox

from gamesub.gui_main import MainWindow  # noqa: E402
from gamesub.paths import Paths  # noqa: E402
from gamesub.subtitles import Cue  # noqa: E402


def _ffmpeg() -> str:
    from gamesub.media import find_ffmpeg

    return str(find_ffmpeg())


def _make_silent_video(path: Path) -> None:
    """1 秒纯画面、无音轨的 mp4（用来验 F1.3 的拦截）。"""
    import subprocess

    subprocess.run(
        [
            _ffmpeg(), "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=black:s=320x180:d=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
    )


def _make_tone_video(path: Path) -> None:
    """1 秒画面 + 音轨的 mp4（用来验正常文件能进流程）。"""
    import subprocess

    subprocess.run(
        [
            _ffmpeg(), "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=black:s=320x180:d=1",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
        ],
        check=True,
    )


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="gamesub-smoke-"))
    paths = Paths(tmp / "home").ensure()
    (paths.dicts_dir / "demo.json").write_text(
        json.dumps(
            {
                "game": "demo",
                "display_name": "示例游戏",
                "terms": [
                    {"name": "Dust II", "category": "map", "aliases": ["沙二"], "verified": True},
                    {"name": "没验证的", "category": "term", "verified": False},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(paths)

    assert window.table.columnCount() == 5, window.table.columnCount()
    assert window.export_btn.isEnabled() is False

    # 词表下拉：不使用 + 1 个词表
    assert window.dict_combo.count() == 2, window.dict_combo.count()
    assert window.dict_combo.itemText(0) == "（不使用词表）"
    assert "示例游戏" in window.dict_combo.itemText(1)
    assert "1/2" in window.dict_combo.itemText(1), window.dict_combo.itemText(1)
    pack, err = window._selected_pack()
    assert pack is None and err == ""  # 默认「不使用」
    window.dict_combo.setCurrentIndex(1)
    pack, err = window._selected_pack()
    assert pack is not None and err == "", err
    assert pack.title == "示例游戏" and len(pack.verified_terms()) == 1

    cues = [
        Cue(index=0, start=1.0, end=2.5, text="第一句", score=0.91, term_hit=True),
        Cue(index=1, start=3.0, end=4.2, text="第二句", score=0.55, flags=["too_short"]),
        Cue(index=2, start=5.0, end=6.0, text="像是幻听", score=0.30, flags=["no_speech"]),
    ]
    payload = {
        "cues": cues,
        "device": "cuda",
        "compute_type": "int8_float16",
        "elapsed": 13.5,
        "rtf": 22.4,
        "warmup": 33.9,
        "total_sec": 49.0,
        "moved": 1,
        "no_speech": 1,
        "duration": 301.6,
        "dict_name": "示例游戏",
        "dict_terms": 1,
        "dict_hits": 1,
        "hotwords": True,
    }
    window.on_finished(payload)

    assert window.table.rowCount() == 3, window.table.rowCount()
    assert window.export_btn.isEnabled() is True
    assert window.export_mode.count() == 4, window.export_mode.count()
    # F6.1：默认是硬字幕（burn 放第一项）
    assert window.export_mode.currentData() == "burn", window.export_mode.currentData()
    assert "cuda" in window.status_label.text()
    assert "示例游戏" in window.statusBar().currentMessage(), window.statusBar().currentMessage()

    # 改字后要能读回来
    window.table.item(0, window.COL_TEXT).setText("改过的第一句")
    back = window.collect_cues()
    assert back[0].text == "改过的第一句", back[0].text
    assert back[0].term_hit is True, back[0].term_hit
    assert back[2].flags == ["no_speech"], back[2].flags

    # 审核视图过滤：只看低分 / 只看幻听，且导出仍拿全部
    assert window.view_combo.count() == 5, window.view_combo.count()
    window.view_combo.setCurrentIndex(1)  # 低分 <0.7
    assert window.table.rowCount() == 2, window.table.rowCount()
    window.view_combo.setCurrentIndex(window.view_combo.findData("nospeech"))  # 疑似幻听
    assert window.table.rowCount() == 1, window.table.rowCount()
    after_filter = window.collect_cues()
    assert len(after_filter) == 3, len(after_filter)  # 过滤只影响显示
    window.view_combo.setCurrentIndex(0)
    assert window.table.rowCount() == 3, window.table.rowCount()
    assert "3 / 3" in window.view_count.text(), window.view_count.text()

    # 审核面板：时间微调 / 查找替换 / 下一处问题
    window.table.selectRow(1)  # 第二条（3.0–4.2）
    assert window._current_cue() is not None
    before = (window.cues[1].start, window.cues[1].end)
    window.nudge_edge("start", 0.1)
    assert window.cues[1].start > before[0], window.cues[1].start
    assert "time_edited" in window.cues[1].flags
    assert "改时" in window.table.item(1, 3).text()
    window.nudge_current(0.05)
    assert window.cues[1].start > before[0]

    # 越界：把第二条整条往右推 100 秒，应被下一条挡住并拒绝（或夹住不重叠）
    window.nudge_current(100.0)
    assert window.cues[1].end <= window.cues[2].start + 1e-6

    window.find_edit.setText("第二句")
    window.replace_edit.setText("第二句改过")
    window.do_replace(1)
    assert window.cues[1].text == "第二句改过", window.cues[1].text
    assert "search_replaced" in window.cues[1].flags

    window.find_edit.setText("改过")
    window.replace_edit.setText("已改")
    window.do_replace(None)  # 全部替换
    assert window.cues[1].text == "第二句已改", window.cues[1].text

    window.table.clearSelection()
    window.jump_next_problem()
    assert window.table.currentRow() >= 0
    rows_before = window.table.rowCount()
    status_before = window.status_label.text()

    # F1.3：无音轨文件必须挡住，不能进识别
    silent = tmp / "silent.mp4"
    _make_silent_video(silent)
    window.load_video(silent)
    assert window._media_ok is False, window._media_ok
    assert window.start_btn.isEnabled() is False
    assert "无音轨" in window.info_label.text(), window.info_label.text()

    # 有音轨的能通过（用 lavfi 现做的 1 秒小片，避免依赖真实素材）
    with_audio = tmp / "tone.mp4"
    _make_tone_video(with_audio)
    window.load_video(with_audio)
    assert window._media_ok is True, window._media_ok
    assert window.start_btn.isEnabled() is True

    # F1.1：拖入只认视频后缀，多文件只取第一个
    assert window.acceptDrops() is True

    # F1.1：拖入只认视频后缀，多文件只取第一个
    assert window.acceptDrops() is True
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent

    QMessageBox.information = staticmethod(lambda *a, **k: QMessageBox.Ok)  # type: ignore[method-assign]

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(with_audio))])
    drop = QDropEvent(
        QPointF(5, 5),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    window.dropEvent(drop)
    assert window.path_edit.text() == str(with_audio), window.path_edit.text()

    mime2 = QMimeData()
    mime2.setUrls(
        [QUrl.fromLocalFile(str(with_audio)), QUrl.fromLocalFile(str(with_audio))]
    )
    drop2 = QDropEvent(
        QPointF(5, 5),
        Qt.DropAction.CopyAction,
        mime2,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    window.dropEvent(drop2)  # 多个只取第一个，不该抛异常
    assert window.path_edit.text() == str(with_audio)

    print("GUI smoke OK:", rows_before, "rows;", status_before)
    print("status bar:", window.statusBar().currentMessage())
    window.close()
    app.quit()
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
