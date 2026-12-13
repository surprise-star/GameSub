"""设置页：识别模型 / 设备 / 导出质量 + 词表管理（F3.7）。

界面只负责取值与展示；把「界面行 → Term 列表」的转换写成纯函数 `rows_to_terms`，
便于单测（Qt 之外也能验）。
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .ai_client import client_from_config
from .config import save_config
from .dictionary import CATEGORIES, DictPack, Term, load_pack, save_pack
from .paths import Paths
from .secrets import SecretError, resolve_api_key, store_api_key

log = logging.getLogger("gamesub.settings")

# 任何 OpenAI 兼容接口；「套用」只填地址与模型名，不动已保存的 Key。
AI_PROVIDERS = [
    ("DeepSeek（默认）", "https://api.deepseek.com/v1", "deepseek-chat"),
    ("通义千问 DashScope 兼容", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
    ("月之暗面 Kimi", "https://api.moonshot.cn/v1", "moonshot-v1-8k"),
    ("智谱 GLM", "https://open.bigmodel.cn/api/paas/v4", "glm-4-flash"),
    ("OpenAI", "https://api.openai.com/v1", "gpt-4o-mini"),
    ("OpenRouter", "https://openrouter.ai/api/v1", "openai/gpt-4o-mini"),
    ("本地 Ollama", "http://127.0.0.1:11434/v1", "qwen2.5:7b"),
]

MODEL_CHOICES = [
    ("medium", "medium（快，默认）"),
    ("large-v3", "large-v3（准一些，慢 2~3 倍、体积 +1.5 GB）"),
]
DEVICE_CHOICES = [("auto", "自动（有显卡用显卡）"), ("cuda", "只用显卡"), ("cpu", "只用 CPU")]
ENCODER_CHOICES = [
    ("auto", "自动（有 NVENC 用 NVENC）"),
    ("nvenc", "强制 NVENC"),
    ("x265", "libx265（慢，体积小）"),
    ("x264", "libx264"),
]


def _split_list(value) -> list[str]:
    if isinstance(value, str):
        return [a.strip() for a in value.replace("，", ",").replace("、", ",").split(",") if a.strip()]
    return [str(a).strip() for a in (value or []) if str(a).strip()]


def rows_to_terms(rows: list[dict]) -> list[Term]:
    """把表格行转成 Term 列表：丢空行、纠正非法分类、去掉重名。"""
    out: list[Term] = []
    seen: set[str] = set()
    for row in rows:
        name = str(row.get("name", "")).strip()
        if not name or name in seen:
            continue
        category = str(row.get("category", "term")).strip() or "term"
        if category not in CATEGORIES:
            category = "term"
        seen.add(name)
        out.append(
            Term(
                name=name,
                category=category,
                aliases=_split_list(row.get("aliases")),
                verified=bool(row.get("verified")),
                misspellings=_split_list(row.get("misspellings")),
            )
        )
    return out


class DictionaryTab(QWidget):
    """词表管理：选一个包、改条目、保存回 json。"""

    def __init__(self, paths: Paths, parent=None) -> None:
        super().__init__(parent)
        self.paths = paths
        self.packs: list[tuple[Path, DictPack]] = []

        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("词表："))
        self.pack_combo = QComboBox()
        self.pack_combo.setMinimumWidth(240)
        self.pack_combo.currentIndexChanged.connect(self._load_selected)
        top.addWidget(self.pack_combo, 1)
        self.reload_btn = QPushButton("重新读取")
        self.reload_btn.clicked.connect(self.reload)
        top.addWidget(self.reload_btn)
        layout.addLayout(top)

        hint = QLabel(
            "verified 打勾的条目才会进识别提示词（最多 20 条、约 224 token）；"
            "别名用逗号分隔，只用于命中与提示词，不会替换字幕文字。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#666;")
        layout.addWidget(hint)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["名称", "分类", "别名（逗号分隔）", "错形（逗号分隔）", "verified"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        layout.addWidget(self.table, 1)

        buttons = QHBoxLayout()
        self.add_btn = QPushButton("新增")
        self.add_btn.clicked.connect(self.add_row)
        self.del_btn = QPushButton("删除")
        self.del_btn.clicked.connect(self.remove_rows)
        self.save_btn = QPushButton("保存这个词表")
        self.save_btn.clicked.connect(self.save_current)
        buttons.addWidget(self.add_btn)
        buttons.addWidget(self.del_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.save_btn)
        layout.addLayout(buttons)

        self.reload()

    # ---------- 读 ----------
    def reload(self) -> None:
        self.packs = []
        self.pack_combo.blockSignals(True)
        self.pack_combo.clear()
        try:
            files = sorted(self.paths.dicts_dir.glob("*.json"))
        except OSError:
            files = []
        for path in files:
            pack, report = load_pack(path)
            if pack is None:
                log.warning("词表读取失败：%s", report.summary())
                continue
            self.packs.append((path, pack))
            self.pack_combo.addItem(f"{pack.title}（{len(pack.terms)} 条）")
        self.pack_combo.blockSignals(False)
        if self.packs:
            self.pack_combo.setCurrentIndex(0)
            self._load_selected(0)

    def _load_selected(self, index: int = -1) -> None:
        if not (0 <= index < len(self.packs)):
            self.table.setRowCount(0)
            return
        _path, pack = self.packs[index]
        self.table.setRowCount(len(pack.terms))
        for row, term in enumerate(pack.terms):
            self.table.setItem(row, 0, QTableWidgetItem(term.name))
            self.table.setItem(row, 1, QTableWidgetItem(term.category))
            self.table.setItem(row, 2, QTableWidgetItem("，".join(term.aliases)))
            self.table.setItem(row, 3, QTableWidgetItem("，".join(term.misspellings)))
            check = QTableWidgetItem("")
            check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            check.setCheckState(Qt.Checked if term.verified else Qt.Unchecked)
            self.table.setItem(row, 4, check)

    # ---------- 改 ----------
    def add_row(self) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem("新术语"))
        self.table.setItem(row, 1, QTableWidgetItem("term"))
        self.table.setItem(row, 2, QTableWidgetItem(""))
        self.table.setItem(row, 3, QTableWidgetItem(""))
        check = QTableWidgetItem("")
        check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        check.setCheckState(Qt.Unchecked)
        self.table.setItem(row, 4, check)
        self.table.selectRow(row)

    def remove_rows(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        if not rows:
            QMessageBox.information(self, "删除", "先在表里选一行。")
            return
        for row in rows:
            self.table.removeRow(row)

    def current_rows(self) -> list[dict]:
        rows: list[dict] = []
        for row in range(self.table.rowCount()):
            name_item = self.table.item(row, 0)
            cat_item = self.table.item(row, 1)
            alias_item = self.table.item(row, 2)
            miss_item = self.table.item(row, 3)
            check = self.table.item(row, 4)
            rows.append(
                {
                    "name": name_item.text() if name_item else "",
                    "category": cat_item.text() if cat_item else "term",
                    "aliases": alias_item.text() if alias_item else "",
                    "misspellings": miss_item.text() if miss_item else "",
                    "verified": bool(check and check.checkState() == Qt.Checked),
                }
            )
        return rows

    def save_current(self) -> bool:
        index = self.pack_combo.currentIndex()
        if not (0 <= index < len(self.packs)):
            return False
        path, pack = self.packs[index]
        terms = rows_to_terms(self.current_rows())
        if not terms:
            QMessageBox.warning(self, "保存失败", "词表是空的，没有保存。")
            return False
        new_pack = DictPack(
            game=pack.game,
            terms=terms,
            display_name=pack.display_name,
            game_version=pack.game_version,
            generated_at=pack.generated_at,
            source=pack.source,
            path=path,
        )
        save_pack(new_pack, path)
        self.packs[index] = (path, new_pack)
        QMessageBox.information(self, "已保存", f"{path.name}：{len(terms)} 条")
        return True


class SettingsDialog(QDialog):
    """识别 / 导出 / AI 接口 / 词表四块设置；确定后写回 config.toml。"""

    def __init__(self, paths: Paths, cfg: dict, parent=None) -> None:
        super().__init__(parent)
        self.paths = paths
        self.cfg = cfg
        self._pending_key = ""
        self.setWindowTitle("设置")
        self.resize(820, 620)

        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        tabs.addTab(self._build_run_tab(), "识别与导出")
        tabs.addTab(self._build_ai_tab(), "AI 接口")
        self.dict_tab = DictionaryTab(paths)
        tabs.addTab(self.dict_tab, "词表")
        layout.addWidget(tabs, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    # ---------- AI 接口 ----------
    def _build_ai_tab(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)

        row = QHBoxLayout()
        row.addWidget(QLabel("服务商："))
        self.provider_combo = QComboBox()
        for label, base_url, model in AI_PROVIDERS:
            self.provider_combo.addItem(label, (base_url, model))
        row.addWidget(self.provider_combo, 1)
        apply_btn = QPushButton("套用")
        apply_btn.setToolTip("把该服务商的默认地址与模型名填进下面两栏（不会清掉已保存的 Key）")
        apply_btn.clicked.connect(self._apply_provider)
        row.addWidget(apply_btn)
        box.addLayout(row)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("接口地址："))
        self.base_url_edit = QLineEdit(str(self.cfg.get("ai", {}).get("base_url", "")))
        self.base_url_edit.setPlaceholderText("https://api.deepseek.com/v1")
        row2.addWidget(self.base_url_edit, 1)
        box.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("模型名：  "))
        self.model_edit = QLineEdit(str(self.cfg.get("ai", {}).get("model", "")))
        self.model_edit.setPlaceholderText("deepseek-chat")
        row3.addWidget(self.model_edit, 1)
        box.addLayout(row3)

        row4 = QHBoxLayout()
        row4.addWidget(QLabel("API Key："))
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText(
            "已保存（DPAPI 加密），留空表示不改" if self._has_saved_key() else "未配置：粘贴 Key 后点「保存 Key」"
        )
        row4.addWidget(self.key_edit, 1)
        save_key_btn = QPushButton("保存 Key")
        save_key_btn.clicked.connect(self._save_key)
        row4.addWidget(save_key_btn)
        box.addLayout(row4)

        test_row = QHBoxLayout()
        test_btn = QPushButton("测试连接")
        test_btn.clicked.connect(self._test_ai)
        test_row.addWidget(test_btn)
        self.ai_status = QLabel("")
        self.ai_status.setWordWrap(True)
        test_row.addWidget(self.ai_status, 1)
        box.addLayout(test_row)

        ocr_box = QCheckBox("画面文字辅助（OCR，默认关闭）")
        ocr_box.setChecked(bool(self.cfg.get("ocr", {}).get("enabled", False)))
        ocr_box.setToolTip(
            "从画面里读出现的文字，只当「候选提示」，不自动覆盖识别结果。\n"
            "只在视频里本来就印着台词/聊天记录时才有用；没有文字的视频开了也没效率损失。"
        )
        self.ocr_box = ocr_box
        box.addWidget(ocr_box)

        note = QLabel(
            "任何 OpenAI 兼容接口都能填：DeepSeek、通义千问、Kimi、智谱、OpenAI、OpenRouter、本地 Ollama 都可。\n"
            "Key 只存进配置文件的密文（DPAPI），不写明文；换服务商时记得同时改地址和模型名。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#666;")
        box.addWidget(note)
        box.addStretch(1)
        return page

    def _has_saved_key(self) -> bool:
        return bool(str(self.cfg.get("ai", {}).get("api_key_dpapi", "") or ""))

    def _apply_provider(self) -> None:
        data = self.provider_combo.currentData()
        if not data:
            return
        base_url, model = data
        self.base_url_edit.setText(base_url)
        self.model_edit.setText(model)

    def _save_key(self) -> None:
        key = self.key_edit.text().strip()
        if not key:
            QMessageBox.information(self, "没输入", "先在输入框里粘贴 API Key。")
            return
        try:
            blob = store_api_key(self.cfg, key)
        except SecretError as exc:
            QMessageBox.critical(self, "加密失败", str(exc))
            return
        self.cfg.setdefault("ai", {})["api_key_dpapi"] = blob
        self._pending_key = key
        self.key_edit.clear()
        self.key_edit.setPlaceholderText("已保存（DPAPI 加密），留空表示不改")
        self.ai_status.setText("Key 已加密保存，点「测试连接」验证。")

    def _test_ai(self) -> None:
        self.apply_to_config()
        key = self._pending_key
        if not key:
            key, _src = resolve_api_key(self.cfg)
        if not key:
            self.ai_status.setText("还没有 Key。")
            return
        self.ai_status.setText("正在连接…")
        QApplication.processEvents()
        client = client_from_config(self.cfg, key)
        ok, msg = client.test()
        self.ai_status.setText(("✅ " if ok else "❌ ") + msg)

    def _build_run_tab(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("识别模型："))
        self.model_combo = QComboBox()
        for value, label in MODEL_CHOICES:
            self.model_combo.addItem(label, value)
        current = str(self.cfg.get("asr", {}).get("model", "medium"))
        idx = max(0, self.model_combo.findData(current))
        self.model_combo.setCurrentIndex(idx)
        row1.addWidget(self.model_combo, 1)
        box.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("计算设备："))
        self.device_combo = QComboBox()
        for value, label in DEVICE_CHOICES:
            self.device_combo.addItem(label, value)
        cur_dev = str(self.cfg.get("asr", {}).get("device", "auto"))
        self.device_combo.setCurrentIndex(max(0, self.device_combo.findData(cur_dev)))
        row2.addWidget(self.device_combo, 1)
        box.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("硬字幕质量："))
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(1, 5)
        self.quality_spin.setValue(int(self.cfg.get("export", {}).get("quality", 3)))
        self.quality_spin.setToolTip("1 最好（文件最大）～ 5 最小；默认 3")
        row3.addWidget(self.quality_spin)
        row3.addSpacing(20)
        row3.addWidget(QLabel("编码器："))
        self.encoder_combo = QComboBox()
        for value, label in ENCODER_CHOICES:
            self.encoder_combo.addItem(label, value)
        cur_enc = str(self.cfg.get("export", {}).get("encoder", "auto"))
        self.encoder_combo.setCurrentIndex(max(0, self.encoder_combo.findData(cur_enc)))
        row3.addWidget(self.encoder_combo, 1)
        box.addLayout(row3)

        self.zh_convert_box = QCheckBox("识别结果繁体转简体（只转字形，zh-hans）")
        self.zh_convert_box.setChecked(bool(self.cfg.get("subtitles", {}).get("zh_convert", True)))
        box.addWidget(self.zh_convert_box)

        self.seek_box = QCheckBox("点击字幕行时，播放器提前多少秒起播")
        self.seek_box.setChecked(True)
        self.seek_box.setEnabled(False)
        self.seek_box.setToolTip("由 config.toml 的 [player] seek_before 控制（默认 0.3 秒）")
        box.addWidget(self.seek_box)

        note = QLabel(
            "提示：large-v3 需要先在 data/models/faster-whisper-large-v3 里放好模型文件；"
            "切过去后第一次识别会慢一点。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#666;")
        box.addWidget(note)

        # F7.5 清理缓存：显示占用，只清 cache/ 与 logs/，不动词表和字体
        box.addWidget(QLabel(""))
        cache_row = QHBoxLayout()
        self.cache_label = QLabel("")
        cache_row.addWidget(self.cache_label, 1)
        self.cache_btn = QPushButton("清理缓存…")
        self.cache_btn.setToolTip("只清空 cache/ 和 logs/ 的内容，词表、模型、字体都不动")
        self.cache_btn.clicked.connect(self._clear_cache)
        cache_row.addWidget(self.cache_btn)
        box.addLayout(cache_row)
        self._refresh_cache_label()

        box.addStretch(1)
        return page

    # ---------- 缓存（F7.5） ----------
    def _dir_size(self, path: Path) -> int:
        total = 0
        if not path.exists():
            return 0
        for item in path.rglob("*"):
            try:
                if item.is_file():
                    total += item.stat().st_size
            except OSError:
                continue
        return total

    def _cache_targets(self) -> list[Path]:
        return [self.paths.cache_dir, self.paths.logs_dir]

    def _refresh_cache_label(self) -> None:
        cache = self._dir_size(self.paths.cache_dir)
        logs = self._dir_size(self.paths.logs_dir)
        self.cache_label.setText(
            f"缓存占用：cache/ {cache / 1024 / 1024:.1f} MB · logs/ {logs / 1024 / 1024:.1f} MB"
        )

    def _clear_cache(self) -> None:
        cache = self._dir_size(self.paths.cache_dir)
        logs = self._dir_size(self.paths.logs_dir)
        ans = QMessageBox.question(
            self,
            "清理缓存",
            f"将删除 cache/（{cache / 1024 / 1024:.1f} MB）与 logs/（{logs / 1024 / 1024:.1f} MB）里的内容。\n"
            "词表、模型、字体、样式不会被删。继续吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        removed = 0
        for root in self._cache_targets():
            if not root.exists():
                continue
            for item in list(root.rglob("*")):
                try:
                    if item.is_file():
                        item.unlink()
                        removed += 1
                except OSError:
                    continue
        self._refresh_cache_label()
        QMessageBox.information(self, "清理完成", f"已删除 {removed} 个缓存/日志文件。")

    def values(self) -> dict:
        return {
            "asr": {
                "model": str(self.model_combo.currentData()),
                "device": str(self.device_combo.currentData()),
            },
            "export": {
                "quality": int(self.quality_spin.value()),
                "encoder": str(self.encoder_combo.currentData()),
            },
            "subtitles": {"zh_convert": bool(self.zh_convert_box.isChecked())},
            "ai": {
                "base_url": self.base_url_edit.text().strip(),
                "model": self.model_edit.text().strip(),
            },
            "ocr": {"enabled": bool(self.ocr_box.isChecked())},
        }

    def apply_to_config(self) -> None:
        values = self.values()
        for section, pairs in values.items():
            self.cfg.setdefault(section, {}).update(pairs)

    def accept(self) -> None:  # noqa: D401 - Qt 命名
        self.apply_to_config()
        try:
            save_config(self.cfg, self.paths.config_file)
        except OSError as exc:
            QMessageBox.critical(self, "保存失败", f"写不了配置文件：{exc}")
            return
        super().accept()
