"""设置页冒烟：offscreen 构造对话框，改模型/质量/编码器并落盘，再验词表增删。

不弹窗（QMessageBox 打桩）、不需要显卡。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from gamesub.config import load_config  # noqa: E402
from gamesub.dictionary import load_pack  # noqa: E402
from gamesub.paths import Paths  # noqa: E402
from gamesub.settings_page import SettingsDialog, rows_to_terms  # noqa: E402


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="gamesub-settings-"))
    paths = Paths(tmp / "home").ensure()
    (paths.dicts_dir / "demo.json").write_text(
        json.dumps(
            {
                "game": "demo",
                "display_name": "示例游戏",
                "terms": [
                    {"name": "点示例技能", "category": "role", "aliases": ["刃"], "verified": True},
                    {"name": "星琼", "category": "term", "verified": False},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 模态框打桩，避免冒烟卡住
    QMessageBox.information = staticmethod(lambda *a, **k: QMessageBox.Ok)  # type: ignore[method-assign]
    QMessageBox.warning = staticmethod(lambda *a, **k: QMessageBox.Ok)  # type: ignore[method-assign]
    QMessageBox.critical = staticmethod(lambda *a, **k: QMessageBox.Ok)  # type: ignore[method-assign]

    app = QApplication.instance() or QApplication(sys.argv)
    cfg, _warnings = load_config(paths.config_file)
    dialog = SettingsDialog(paths, cfg)

    # 识别与导出页
    assert dialog.model_combo.currentData() == "medium"
    dialog.model_combo.setCurrentIndex(dialog.model_combo.findData("large-v3"))
    dialog.quality_spin.setValue(2)
    dialog.encoder_combo.setCurrentIndex(dialog.encoder_combo.findData("x265"))
    dialog.accept()  # 会写 config.toml

    cfg2, _ = load_config(paths.config_file)
    assert cfg2["asr"]["model"] == "large-v3", cfg2["asr"]
    assert cfg2["export"]["quality"] == 2, cfg2["export"]
    assert cfg2["export"]["encoder"] == "x265", cfg2["export"]

    # 词表页
    tab = dialog.dict_tab
    assert tab.pack_combo.count() == 1, tab.pack_combo.count()
    assert tab.table.rowCount() == 2, tab.table.rowCount()
    assert tab.table.item(0, 0).text() == "点示例技能"
    assert tab.table.item(0, 3).text() == ""  # 错形列
    assert tab.table.item(0, 4).checkState() == Qt.CheckState.Checked

    tab.add_row()
    tab.table.item(2, 0).setText("示例词")
    tab.table.item(2, 1).setText("role")
    tab.table.item(2, 2).setText("老张，老王")
    tab.table.item(2, 3).setText("老张")
    tab.table.item(2, 4).setCheckState(Qt.CheckState.Checked)
    assert tab.save_current() is True

    pack, _report = load_pack(paths.dicts_dir / "demo.json")
    assert pack is not None
    assert len(pack.terms) == 3, len(pack.terms)
    example = pack.find("示例词")
    assert example is not None and example.aliases == ["老张", "老王"], example
    assert example.misspellings == ["老张"], example

    # 纯函数：丢空行、非法分类回落 term
    terms = rows_to_terms(
        [
            {"name": "", "category": "map"},
            {"name": "甲", "category": "乱写"},
            {"name": "甲", "category": "map"},
        ]
    )
    assert len(terms) == 1 and terms[0].category == "term"

    # F7.5：缓存占用能算出来，清理只动 cache/ 与 logs/
    (paths.cache_dir / "a.bin").write_bytes(b"x" * 2048)
    (paths.logs_dir / "b.log").write_text("log", encoding="utf-8")
    (paths.dicts_dir / "keep.json").write_text("{}", encoding="utf-8")
    dialog2 = SettingsDialog(paths, cfg2)
    assert "cache/" in dialog2.cache_label.text(), dialog2.cache_label.text()
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)  # type: ignore[method-assign]
    dialog2._clear_cache()
    assert not (paths.cache_dir / "a.bin").exists()
    assert not (paths.logs_dir / "b.log").exists()
    assert (paths.dicts_dir / "keep.json").exists(), "清理缓存不能动词表"
    dialog2.close()

    # F8.3：首启引导写回模型档位 / Key / 已读标记
    from gamesub.config import default_config
    from gamesub.first_run import FirstRunDialog

    cfg3 = default_config()
    assert cfg3["general"]["first_run_done"] is False
    fr = FirstRunDialog(cfg3, paths.config_file, has_key=False)
    fr.model_combo.setCurrentIndex(fr.model_combo.findData("large-v3"))
    fr.key_edit.setText("sk-test-1234567890")
    fr.consent.setChecked(True)
    fr.apply()
    fr.close()
    cfg4, _ = load_config(paths.config_file)
    assert cfg4["general"]["first_run_done"] is True, cfg4["general"]
    assert cfg4["asr"]["model"] == "large-v3", cfg4["asr"]
    assert cfg4["ai"]["api_key_dpapi"], "Key 应已加密写入"
    assert "sk-test" not in json.dumps(cfg4, ensure_ascii=False), "明文 Key 不能落盘"

    print("settings smoke OK:", cfg2["asr"]["model"], cfg2["export"]["quality"], len(pack.terms), "terms")
    dialog.close()
    app.quit()
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
