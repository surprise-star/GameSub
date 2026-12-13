"""首次启动引导（F8.3）：选模型档位 → 填 Key（可跳过）→ 确认会发文本给 AI 接口。

只弹一次：关掉后把 `general.first_run_done` 写进 config.toml。
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from .config import save_config
from .secrets import store_api_key

log = logging.getLogger("gamesub.first_run")

MODELS = [
    ("medium", "medium（默认，1.4 GB，快）"),
    ("large-v3", "large-v3（2.9 GB，更准但慢一倍，需要单独下载模型包）"),
]


class FirstRunDialog(QDialog):
    def __init__(
        self,
        cfg: dict,
        cfg_path: Path,
        has_key: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.cfg_path = cfg_path
        self.setWindowTitle("GameSub 首次启动")
        self.resize(560, 320)

        box = QVBoxLayout(self)
        intro = QLabel(
            "欢迎使用 GameSub。它在本机把游戏视频转成字幕，下面两件事选一下就能开工："
        )
        intro.setWordWrap(True)
        box.addWidget(intro)

        form = QFormLayout()
        self.model_combo = QComboBox()
        for value, label in MODELS:
            self.model_combo.addItem(label, value)
        cur = str(cfg.get("asr", {}).get("model", "medium"))
        self.model_combo.setCurrentIndex(max(0, self.model_combo.findData(cur)))
        form.addRow("识别模型：", self.model_combo)

        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText(
            "已保存（可留空）" if has_key else "粘贴 API Key，或先跳过（之后在设置里填）"
        )
        form.addRow("AI Key（可选）：", self.key_edit)
        box.addLayout(form)

        self.consent = QCheckBox(
            "我知道：字幕文本会发送到我自己配置的 AI 接口（识别本身完全在本机）"
        )
        box.addWidget(self.consent)

        hint = QLabel("不勾选也能用，只是不会调用 AI 校对；之后可以在设置里改。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#666;")
        box.addWidget(hint)
        box.addStretch(1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("开始使用")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("稍后再说")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)

    def apply(self) -> None:
        """写回配置：模型档位、Key（如果填了）、已读标记。"""
        model = str(self.model_combo.currentData() or "medium")
        self.cfg.setdefault("asr", {})["model"] = model
        key = self.key_edit.text().strip()
        if key:
            try:
                self.cfg.setdefault("ai", {})["api_key_dpapi"] = store_api_key(self.cfg, key)
            except Exception:  # noqa: BLE001 - 存 Key 失败不该拦住首启
                log.exception("首启保存 Key 失败")
        if self.consent.isChecked():
            self.cfg.setdefault("ai", {})["enabled"] = True
        self.cfg.setdefault("general", {})["first_run_done"] = True
        save_config(self.cfg, self.cfg_path)


def maybe_first_run(
    cfg: dict,
    cfg_path: Path,
    has_key: bool,
    parent: QWidget | None = None,
) -> dict:
    """需要引导时弹一次；返回（可能被改过的）配置。"""
    if bool(cfg.get("general", {}).get("first_run_done", False)):
        return cfg
    dlg = FirstRunDialog(cfg, cfg_path, has_key, parent)
    accepted = dlg.exec() == QDialog.DialogCode.Accepted
    if accepted:
        dlg.apply()
        return cfg
    # 选了「稍后再说」也记一笔，免得每次开都弹
    cfg.setdefault("general", {})["first_run_done"] = True
    save_config(cfg, cfg_path)
    return cfg
