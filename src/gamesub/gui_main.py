"""P6a-lite 最小界面：导入 → 识别 → 列表 → 改字 → 导出 SRT。

刻意只做一条能跑通的路径，播放器 / 时间轴微调 / 样式 / AI 校对都留给后面的 P6b/c。
P3 起接上词表：下拉选 dicts/ 下的 json，verified 术语走 initial_prompt
（hotwords 实测会让识别慢 10 倍且分句劣化，已停用，见 RecognizeWorker.run 注释）。
识别全程在后台线程，界面不卡；关窗会取消。

启动：
    .venv\\Scripts\\python.exe -m gamesub --gui
"""
from __future__ import annotations

import logging
import shutil
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .ai_client import AiClient, client_from_config
from .asr import AsrCancelled, AsrEngine, AsrError
from .config import load_config
from .dictionary import DictPack, load_pack, term_hits, terms_for_prompt
from .export import (
    AssStyle,
    ExportStats,
    ass_style_for,
    ass_text,
    unique_path,
    write_ass,
    write_srt,
)
from .media import decode_audio, format_duration, probe_media
from .paths import Paths
from .persona import Persona, persona_for_dict
from .preview import PreviewView
from .timeline_view import CueTimeline
from .proofread import apply_misspellings, proofread_cues, refine_cues
from .ocr import (
    apply_ocr_fixes,
    cache_path as ocr_cache_path,
    extract_tokens as extract_ocr_tokens,
    load_cache as load_ocr_cache,
    save_cache as save_ocr_cache,
)
from .review import neighbors, search_replace, set_edge, shift_cue, time_problems
from .secrets import resolve_api_key
from .styles import (
    PRESET_ORDER,
    PRESETS,
    SubtitleStyle,
    extract_style,
    load_style,
    preset_style,
    save_style,
)
from .subtitles import (
    Cue,
    build_cues,
    display_len,
    filter_noise_cues,
    trim_boundary_duplicates,
)
from .timeline import detect_speech_intervals_vad, flag_silent_cues, snap_cues
from .consensus import flag_disagreements

log = logging.getLogger("gamesub.gui")

# F1.1：拖入窗口支持的格式（与文件对话框保持一致）
VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".ts", ".webm"}

MODEL_NAME = "faster-whisper-medium"
LOW_SCORE = 0.7
#: 方向键按钮/拖动的位置步长（1080p 像素）
POS_STEP = 8

#: 标记列显示的中文短名（内部 flag 名不变，导出/日志里仍是英文）
FLAG_LABELS = {
    "snapped": "吸附",
    "ai_merge": "合并",
    "ai_split": "拆分",
    "ai_refined": "复核",
    "ai_uncertain": "存疑",
    "ai_suspect": "可疑",
    "ai_term_revert": "术语回退",
    "no_speech": "幻听",
    "noise": "噪声",
    "too_short": "过短",
    "too_long": "过长",
    "cps_high": "太快",
    "timing_trimmed": "截短",
    "boundary_trim": "去重",
    "time_edited": "改时",
    "pos_edited": "移位",
    "model_diff": "分歧",
    "model_seg": "断句",
    "model_missing": "缺条",
    "ocr_fix": "画面订正",
}


def _flag_text(cue) -> str:
    """标记列的显示文本；没有标记就留空。"""
    return "、".join(FLAG_LABELS.get(f, f) for f in cue.flags)


def _flag_tooltip(cue) -> str:
    """鼠标停上去看细节：原始 flag 名 + 另一个模型的写法（如果有）。"""
    parts = []
    if cue.flags:
        parts.append("标记：" + ", ".join(cue.flags))
    alt = getattr(cue, "alt_text", "")
    if alt:
        parts.append(f"另一模型：{alt}")
    return "\n".join(parts)


class RecognizeWorker(QObject):
    """后台线程里跑：解码 → VAD → 模型 → 识别 → 断句 → 吸附。"""

    stage = Signal(str)
    progress = Signal(float, float)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        src: Path,
        models_dir: Path,
        device: str = "auto",
        dict_pack: DictPack | None = None,
        ai_client: AiClient | None = None,
        filter_noise: bool = True,
        model: str = "medium",
        refine: str = "all",
        refine_limit: int = 200,
        duo: bool = False,
        duo_model: str = "large-v3",
        persona: Persona | None = None,
        ocr: bool = True,
        ocr_fps: float = 0.2,
        ocr_cache_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.src = src
        self.models_dir = models_dir
        self.device = device
        self.model = model if model in {"medium", "large-v3"} else "medium"
        self.dict_pack = dict_pack
        self.persona = persona
        self.ai_client = ai_client
        self.filter_noise = filter_noise
        self.refine = refine if refine in {"off", "low", "all"} else "all"
        self.refine_limit = refine_limit
        # 双模型交叉校验（F4.10）：用另一个模型再识别一遍，只用来标分歧行
        self.duo = duo
        self.duo_model = duo_model if duo_model in {"medium", "large-v3"} else "large-v3"
        # 画面文字辅助（F2.11）：读屏幕上的字，订正同音专名；不参与 prompt
        self.ocr = ocr
        self.ocr_fps = ocr_fps if ocr_fps > 0 else 0.5
        self.ocr_cache_dir = ocr_cache_dir
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def _on_progress(self, done: float, total: float) -> None:
        self.progress.emit(float(done), float(total))

    def run(self) -> None:
        try:
            t0 = time.perf_counter()
            self.stage.emit("读取音频…")
            audio = decode_audio(self.src, sample_rate=16000)
            if self._cancel.is_set():
                raise AsrCancelled()

            self.stage.emit("检测语音区间…")
            intervals = detect_speech_intervals_vad(audio)

            self.stage.emit("正在准备模型（每个进程第一次约 30 秒，之后就快了）…")
            model_dir = self.models_dir / f"faster-whisper-{self.model}"
            if not (model_dir / "model.bin").exists():
                raise AsrError(f"找不到模型目录：{model_dir}（重跑 tools/get_models.py --model {self.model}）")
            engine = AsrEngine(model_dir, device=self.device)
            warm = engine.warmup()
            if self._cancel.is_set():
                raise AsrCancelled()

            self.stage.emit(f"模型就绪（预热 {warm:.0f}s），开始识别…")
            prompt = terms_for_prompt(self.dict_pack) if self.dict_pack else ""
            if prompt:
                self.stage.emit(f"已加载词表「{self.dict_pack.title}」，注入 {len(self.dict_pack.verified_terms())} 条术语")
            # 实测（5 分钟样本）：只用 initial_prompt 时 21.5s / 103 条，和不用词表基本一致；
            # 再用 hotwords 时 232.5s / 59 条，慢 10 倍且分句被并成 30 秒长条。
            # faster-whisper 会把 hotwords 拼进每个窗口的 prompt（transcribe.py:1500-1506），
            # 中文术语一长就压过声学证据，所以这里只用 initial_prompt。
            result = engine.transcribe(
                audio,
                vad_filter=True,
                beam_size=1,
                word_timestamps=True,
                initial_prompt=prompt or None,
                progress=self._on_progress,
                cancel=self._cancel.is_set,
            )

            self.stage.emit("断句、打分、时间轴对齐…")
            if result.prompt_dropped:
                self.stage.emit("这次识别结果出现重复/乱码，已丢弃词表 prompt 重跑（词表仍用于命中与错形订正）")
            hit = (lambda text: bool(term_hits(text, self.dict_pack))) if self.dict_pack else None
            cues = build_cues(result.segments, term_hit=hit)
            normalized = apply_misspellings(cues, self.dict_pack)
            hallucinated = flag_silent_cues(cues, intervals)
            cues, snap_stats = snap_cues(cues, intervals)

            # 画面文字辅助（F2.11）：只做「同长度 + 同拼音 + 词表里有」的替换，
            # 绝不拼进 prompt（实测会让高噪段整段崩）。
            ocr_note = ""
            ocr_fixed = 0
            if self.ocr and self.dict_pack is not None:
                try:
                    tokens = None
                    cache = None
                    if self.ocr_cache_dir is not None:
                        cache = ocr_cache_path(self.ocr_cache_dir, self.src)
                        tokens = load_ocr_cache(cache)
                    if tokens is None:
                        self.stage.emit("画面文字辅助：读屏幕上的字（只作证据，不改写）…")
                        tokens = extract_ocr_tokens(
                            self.src,
                            fps=self.ocr_fps,
                            cancel=self._cancel.is_set,
                        )
                        if cache is not None:
                            save_ocr_cache(cache, tokens)
                    if tokens and not self._cancel.is_set():
                        ocr_fixed = apply_ocr_fixes(cues, tokens, self.dict_pack)
                        if ocr_fixed:
                            self.stage.emit(f"画面文字订正 {ocr_fixed} 条")
                        ocr_note = f"画面文字 {len(tokens)} 处，订正 {ocr_fixed} 条"
                except Exception as exc:  # noqa: BLE001 - OCR 失败不该影响主流程
                    log.warning("画面文字辅助失败：%s", exc)
                    ocr_note = f"画面文字辅助失败（{type(exc).__name__}）"

            duo_note = ""
            duo_diffs = 0
            if self.duo and self.duo_model != self.model:
                second_dir = self.models_dir / f"faster-whisper-{self.duo_model}"
                if (second_dir / "model.bin").exists():
                    self.stage.emit(
                        f"双模型交叉校验：再用 {self.duo_model} 识别一遍（约多花一倍时间）…"
                    )
                    engine2 = AsrEngine(second_dir, device=self.device)
                    try:
                        engine2.load()
                        engine2.warmup()
                        second = engine2.transcribe(
                            audio,
                            vad_filter=True,
                            beam_size=1,
                            word_timestamps=True,
                            cancel=self._cancel.is_set,
                        )
                        second_cues = build_cues(second.segments)
                        duo_stats = flag_disagreements(cues, second_cues)
                        duo_note = duo_stats.summary()
                        duo_diffs = duo_stats.differing
                        self.stage.emit(duo_note)
                    finally:
                        engine2.unload()
                else:
                    duo_note = f"跳过双模型校验：找不到 {self.duo_model} 模型"

            proof_note = ""
            token_in = 0
            token_out = 0
            if self.ai_client is not None and self.ai_client.configured:
                self.stage.emit("AI 校对：重切、改错字、给语义分…")
                cues, proof = proofread_cues(
                    cues,
                    self.ai_client,
                    self.dict_pack,
                    cancel=self._cancel.is_set,
                    persona=self.persona,
                )
                proof_note = proof.summary()
                token_in += proof.prompt_tokens
                token_out += proof.completion_tokens
                if self.refine != "off":
                    self.stage.emit("AI 逐行复核：专治同音字（如「管了→关了」）…")
                    cues, refine_stats = refine_cues(
                        cues,
                        self.ai_client,
                        self.dict_pack,
                        max_score=None if self.refine == "all" else 0.85,
                        limit=self.refine_limit,
                        cancel=self._cancel.is_set,
                        progress=lambda done, total: self.stage.emit(
                            f"AI 逐行复核 {done}/{total}"
                        ),
                        persona=self.persona,
                    )
                    refine_note = refine_stats.summary()
                    token_in += refine_stats.prompt_tokens
                    token_out += refine_stats.completion_tokens
                    if refine_note:
                        proof_note = f"{proof_note}；{refine_note}" if proof_note else refine_note

            boundary = trim_boundary_duplicates(cues)
            if boundary:
                self.stage.emit(f"去掉首尾重复字 {boundary} 处")

            noise_dropped = 0
            noise_reasons: dict[str, int] = {}
            if self.filter_noise:
                cues, dropped = filter_noise_cues(cues, audio=audio, stats=noise_reasons)
                noise_dropped = len(dropped)
                if noise_dropped:
                    self.stage.emit(f"已过滤含糊/乱叫 {noise_dropped} 条")

            self.finished.emit(
                {
                    "cues": cues,
                    "device": engine.device,
                    "compute_type": engine.compute_type,
                    "elapsed": result.elapsed,
                    "rtf": result.realtime_factor,
                    "warmup": warm,
                    "total_sec": round(time.perf_counter() - t0, 1),
                    "moved": snap_stats.moved,
                    "no_speech": len(hallucinated),
                    "uncertain": sum(1 for c in cues if "ai_uncertain" in c.flags),
                    "noise_dropped": noise_dropped,
                    "noise_reasons": noise_reasons,
                    "duration": result.duration,
                    "dict_name": self.dict_pack.title if self.dict_pack else "",
                    "dict_terms": len(self.dict_pack.verified_terms()) if self.dict_pack else 0,
                    "dict_hits": sum(1 for c in cues if c.term_hit),
                    "hotwords": False,
                    "prompt_dropped": result.prompt_dropped,
                    "normalized": normalized,
                    "proof": proof_note,
                    "tokens_in": token_in,
                    "tokens_out": token_out,
                    "duo": duo_note,
                    "duo_diffs": duo_diffs,
                    "ocr": ocr_note,
                    "ocr_fixed": ocr_fixed,
                }
            )
        except AsrCancelled:
            self.failed.emit("已取消")
        except Exception as exc:  # noqa: BLE001 - 界面要把所有异常都显示出来
            log.exception("识别失败")
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class ExportWorker(QObject):
    """后台导出：仅字幕文件 / 硬字幕烧录 / 无损封装（P5）。"""

    progress = Signal(int, str)  # 百分比、阶段文字
    finished = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        mode: str,
        src: Path,
        out: Path,
        cues: list[Cue],
        *,
        quality: int = 3,
        prefer: str = "auto",
        fonts_dir: Path | None = None,
        style: SubtitleStyle | None = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.src = src
        self.out = out
        self.cues = cues
        self.quality = quality
        self.prefer = prefer
        self.fonts_dir = fonts_dir
        self.style = style
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        import tempfile

        from .burn import burn_subtitles, remux_with_subs

        try:
            if self.mode in {"srt", "ass"}:
                st = ExportStats()
                if self.mode == "ass":
                    write_ass(
                        self.out,
                        self.cues,
                        skip_no_speech=False,
                        style=ass_style_for(self.style) if self.style else None,
                        stats=st,
                    )
                else:
                    write_srt(self.out, self.cues, skip_no_speech=False, stats=st)
                self.finished.emit(f"已导出 {self.out.name}（{st.summary()}）")
                return

            with tempfile.TemporaryDirectory(prefix="gamesub-exp-") as tmp:
                tmpdir = Path(tmp)
                if self.mode == "burn":
                    sub = tmpdir / "sub.ass"
                    sub.write_text(
                        ass_text(
                            self.cues,
                            ass_style_for(self.style) if self.style else AssStyle(),
                        ),
                        encoding="utf-8",
                    )
                    self.progress.emit(0, "正在烧录字幕…")
                    burn_subtitles(
                        self.src,
                        sub,
                        self.out,
                        quality=self.quality,
                        prefer=self.prefer,
                        fonts_dir=self.fonts_dir,
                        progress=lambda f: self.progress.emit(int(f * 100), "正在烧录字幕…"),
                        cancel=self._cancel.is_set,
                    )
                    self.finished.emit(f"已烧录到 {self.out.name}")
                else:  # remux
                    sub = tmpdir / "sub.srt"
                    write_srt(sub, self.cues, skip_no_speech=False)
                    self.progress.emit(30, "正在封装字幕轨…")
                    remux_with_subs(self.src, sub, self.out, container="mp4")
                    self.progress.emit(100, "封装完成")
                    self.finished.emit(f"已封装到 {self.out.name}")
        except Exception as exc:  # noqa: BLE001
            log.exception("导出失败")
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MainWindow(QMainWindow):
    COL_TEXT = 4

    def __init__(self, paths: Paths) -> None:
        super().__init__()
        self.paths = paths
        self.cues: list[Cue] = []
        self._view: list[Cue] = []
        self.payload: dict | None = None
        self.thread: QThread | None = None
        self.worker: RecognizeWorker | None = None
        self.export_thread: QThread | None = None
        self.export_worker: ExportWorker | None = None
        self._export_cancelled = False
        self.cfg, self.cfg_warnings = load_config(paths.config_file)
        key, self.key_source = resolve_api_key(self.cfg)
        self.ai_client = client_from_config(self.cfg, key)
        self.style_path = paths.home / "style.json"
        self.style: SubtitleStyle = load_style(self.style_path) or preset_style("default")

        self.setWindowTitle("GameSub — 字幕识别（预览版）")
        self.resize(1000, 620)
        self.setAcceptDrops(True)  # F1.1 拖入窗口
        self._media_ok = True
        self._media_error = ""
        self._first_run_checked = False

        central = QWidget()
        layout = QVBoxLayout(central)

        top = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("选一个视频文件…")
        self.path_edit.setReadOnly(True)
        self.pick_btn = QPushButton("选择视频")
        self.start_btn = QPushButton("开始识别")
        self.start_btn.setEnabled(False)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setEnabled(False)
        self.settings_btn = QPushButton("设置…")
        self.settings_btn.setToolTip("识别模型、计算设备、导出质量、词表管理")
        self.style_btn = QPushButton("样式…")
        self.style_btn.setToolTip("字幕样式预设、从素材画面提取样式、全局位置偏移")
        self.style_btn.setMenu(self._build_style_menu())
        top.addWidget(self.path_edit, 1)
        top.addWidget(self.pick_btn)
        top.addWidget(self.start_btn)
        top.addWidget(self.cancel_btn)
        top.addWidget(self.style_btn)
        top.addWidget(self.settings_btn)
        layout.addLayout(top)

        self.info_label = QLabel("还没有选视频。")
        layout.addWidget(self.info_label)

        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        layout.addWidget(self.bar)

        opts = QHBoxLayout()
        self.dict_combo = QComboBox()
        self.dict_combo.setMinimumWidth(220)
        self.dict_combo.setToolTip("识别前把词表里的术语喂给模型，能显著减少地名/枪名/技能名的误识别。")
        self.dict_combo.currentIndexChanged.connect(self._on_dict_changed)
        self.dict_refresh_btn = QPushButton("刷新")
        self.dict_refresh_btn.setMaximumWidth(56)
        self.dict_refresh_btn.setToolTip("把新的词表 json 放进 dicts/ 后，点这里重新扫描。")
        self.dict_import_btn = QPushButton("导入…")
        self.dict_import_btn.setMaximumWidth(72)
        self.dict_import_btn.setToolTip("从别处导入一个词表 json（校验通过后复制进 dicts/）。")
        self.dict_hint = QLabel("")
        self.dict_hint.setStyleSheet("color: #666;")
        opts.addWidget(QLabel("词表"))
        opts.addWidget(self.dict_combo)
        opts.addWidget(self.dict_refresh_btn)
        opts.addWidget(self.dict_import_btn)
        opts.addWidget(self.dict_hint)
        opts.addSpacing(16)
        self.snap_box = QCheckBox("时间轴自动对齐（L1）")
        self.snap_box.setChecked(True)
        self.snap_box.setToolTip("把每条字幕的起止吸附到真实语音边界；不确定的会自动跳过。")
        self.drop_hallu_box = QCheckBox("导出时跳过疑似幻听")
        self.drop_hallu_box.setChecked(True)
        self.drop_hallu_box.setToolTip("整条都落在静音里的字幕（音乐/环境音处 whisper 常会编），默认不导出。")
        self.noise_box = QCheckBox("过滤含糊/乱叫（不识别成文字）")
        self.noise_box.setChecked(True)
        self.noise_box.setToolTip(
            "节目效果的大吼、含糊的叫声、单字重复（门门门门）会被丢掉，不进入字幕列表。\n"
            "判定：没有有效文字、单字连跑、无语音概率高、低分且过短、音量突增的短句。"
        )
        opts.addWidget(self.snap_box)
        opts.addWidget(self.drop_hallu_box)
        opts.addWidget(self.noise_box)
        self.ai_box = QCheckBox("AI 校对（重切 / 改错字）")
        self.ai_box.setChecked(bool(self.ai_client.configured))
        self.ai_box.setEnabled(bool(self.ai_client.configured))
        self.ai_box.setToolTip(
            "只发文本、不发音频：让 AI 合并被切碎的句子、改同音错字、给语义分。"
            if self.ai_client.configured
            else "未配置 API Key：设环境变量 GAMESUB_API_KEY，或运行 tools/set_key.py。"
        )
        opts.addWidget(self.ai_box)
        self.refine_mode = QComboBox()
        self.refine_mode.addItem("AI 逐行复核：全部行", "all")
        self.refine_mode.addItem("AI 逐行复核：只查低分行", "low")
        self.refine_mode.addItem("AI 逐行复核：关闭", "off")
        self.refine_mode.setCurrentIndex(0 if self.ai_client.configured else 2)
        self.refine_mode.setEnabled(bool(self.ai_client.configured))
        self.refine_mode.setToolTip(
            "声学分数只代表「这些音听清了」，不代表「这些字讲得通」——\n"
            "「技能冷却管了」可以拿到 0.82 分，所以不能只查低分行。\n"
            "每行一次请求，约每 10 行 8~10 秒；全部行模式最多复核 200 行。"
        )
        opts.addWidget(self.refine_mode)
        self.duo_box = QCheckBox("双模型交叉校验（慢一倍）")
        self.duo_box.setToolTip(
            "用另一个模型把同一段音频再识别一遍，只把两边写法不同的行标出来（不问 AI）。\n"
            "实测 5 分钟样本：多花约 25 秒，一百多条里能挑出约一半字面分歧。"
        )
        duo_ok = (self.paths.models_dir / "faster-whisper-large-v3" / "model.bin").exists()
        self.duo_box.setEnabled(duo_ok)
        if not duo_ok:
            self.duo_box.setToolTip("没找到 large-v3 模型：只有 medium 时无法交叉校验。")
        opts.addWidget(self.duo_box)
        self.ocr_box = QCheckBox("画面文字辅助（OCR）")
        self.ocr_box.setChecked(bool(self.cfg.get("ocr", {}).get("enabled", False)))
        self.ocr_box.setToolTip(
            "读屏幕上确实出现过的字，只用来订正同音专名（画面上写「符玄」、识别成「服悬」就改回来）。\n"
            "只做「同长度 + 同拼音 + 词表里有」的替换，不拼进 prompt、不改写句子；找不到就跳过。\n"
            "需要先选一个词表；没选词表时自动跳过。"
        )
        opts.addWidget(self.ocr_box)
        opts.addStretch(1)
        layout.addLayout(opts)

        view_row = QHBoxLayout()
        view_row.addWidget(QLabel("显示："))
        self.view_combo = QComboBox()
        self.view_combo.addItem("全部", "all")
        self.view_combo.addItem("低分（<0.7）", "low")
        self.view_combo.addItem("AI 存疑", "uncertain")
        self.view_combo.addItem("双模型分歧", "duo")
        self.view_combo.addItem("疑似幻听", "nospeech")
        self.view_combo.setToolTip("审核时只看有问题的行；导出始终使用全部字幕。")
        self.view_combo.currentIndexChanged.connect(lambda _i: self.fill_table())
        view_row.addWidget(self.view_combo)
        self.view_count = QLabel("")
        view_row.addWidget(self.view_count)
        view_row.addSpacing(16)
        view_row.addWidget(QLabel("查找"))
        self.find_edit = QLineEdit()
        self.find_edit.setPlaceholderText("要查找的文字")
        self.find_edit.setMaximumWidth(160)
        self.find_edit.returnPressed.connect(lambda: self.do_find(1))
        view_row.addWidget(self.find_edit)
        self.replace_edit = QLineEdit()
        self.replace_edit.setPlaceholderText("替换为")
        self.replace_edit.setMaximumWidth(160)
        view_row.addWidget(self.replace_edit)
        self.replace_btn = QPushButton("替换")
        self.replace_btn.setMaximumWidth(64)
        self.replace_btn.clicked.connect(lambda: self.do_replace(1))
        self.replace_all_btn = QPushButton("全部替换")
        self.replace_all_btn.setMaximumWidth(84)
        self.replace_all_btn.clicked.connect(lambda: self.do_replace(None))
        view_row.addWidget(self.replace_btn)
        view_row.addWidget(self.replace_all_btn)
        view_row.addStretch(1)
        layout.addLayout(view_row)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["#", "时间", "分数", "标记", "文本"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.SelectedClicked)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.Stretch)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.table)
        split.addWidget(self._build_review_panel())
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([600, 380])
        layout.addWidget(split, 1)

        bottom = QHBoxLayout()
        self.export_mode = QComboBox()
        # F6.1：默认硬字幕（配置里 export.mode 默认就是 burn），所以放第一项
        self.export_mode.addItem("硬字幕视频（烧进画面，MP4）", "burn")
        self.export_mode.addItem("仅字幕文件（SRT，剪映/PR 可导入）", "srt")
        self.export_mode.addItem("仅字幕文件（ASS，带样式）", "ass")
        self.export_mode.addItem("无损封装（视频不重编码，MP4）", "remux")
        self.export_mode.setToolTip(
            "SRT 可直接再导入剪映 / PR；ASS 带样式但剪映/PR 不直接读；"
            "硬字幕要重编码（默认 NVENC，约 3 倍实时）；无损封装只加字幕轨、秒级完成"
        )
        self.export_btn = QPushButton("导出…")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.on_export_clicked)
        self.status_label = QLabel("")
        bottom.addWidget(self.export_mode)
        bottom.addWidget(self.export_btn)
        bottom.addWidget(self.status_label, 1)
        layout.addLayout(bottom)

        self.setCentralWidget(central)
        self.statusBar().showMessage("就绪")

        self.pick_btn.clicked.connect(self.pick_file)
        self.start_btn.clicked.connect(self.start)
        self.cancel_btn.clicked.connect(self.cancel)
        self.dict_refresh_btn.clicked.connect(self._reload_dicts)
        self.dict_import_btn.clicked.connect(self._import_dict)
        self.settings_btn.clicked.connect(self.open_settings)
        self.table.itemSelectionChanged.connect(self.on_row_selected)

        # 快捷键：空格播放/暂停，Ctrl+←/→ 整条 ±0.1s，Alt+←/→ 整条 ±0.5s，Ctrl+Enter 下一处问题
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.toggle_play)
        QShortcut(QKeySequence("Ctrl+Left"), self, activated=lambda: self.nudge_current(-0.1))
        QShortcut(QKeySequence("Ctrl+Right"), self, activated=lambda: self.nudge_current(0.1))
        QShortcut(QKeySequence("Alt+Left"), self, activated=lambda: self.nudge_current(-0.5))
        QShortcut(QKeySequence("Alt+Right"), self, activated=lambda: self.nudge_current(0.5))
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=lambda: self.jump_next_problem())
        QShortcut(QKeySequence("F3"), self, activated=lambda: self.do_find(1))
        QShortcut(QKeySequence(Qt.Key_Delete), self, activated=self.delete_current)
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.undo_delete)
        QShortcut(QKeySequence("Ctrl+Up"), self, activated=lambda: self.nudge_position(0, -POS_STEP))
        QShortcut(QKeySequence("Ctrl+Down"), self, activated=lambda: self.nudge_position(0, POS_STEP))
        QShortcut(QKeySequence("Ctrl+Shift+Left"), self, activated=lambda: self.nudge_position(-POS_STEP, 0))
        QShortcut(QKeySequence("Ctrl+Shift+Right"), self, activated=lambda: self.nudge_position(POS_STEP, 0))
        self.table.itemChanged.connect(self.on_item_changed)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.on_table_menu)
        self._deleted: list[tuple[int, Cue]] = []

        self._reload_dicts()

        # F8.3 首次启动引导（只弹一次）
        QTimer.singleShot(0, self._maybe_first_run)

    def _maybe_first_run(self) -> None:
        if getattr(self, "_first_run_checked", False):
            return
        self._first_run_checked = True
        try:
            from .first_run import maybe_first_run

            before = str(self.cfg.get("asr", {}).get("model", "medium"))
            self.cfg = maybe_first_run(
                self.cfg,
                self.paths.config_file,
                bool(self.ai_client and self.ai_client.configured),
                self,
            )
            after = str(self.cfg.get("asr", {}).get("model", "medium"))
            if after != before:
                self.statusBar().showMessage(f"识别模型已切到 {after}", 5000)
            key, self.key_source = resolve_api_key(self.cfg)
            self.ai_client = client_from_config(self.cfg, key)
            if getattr(self, "ai_box", None) is not None:
                ok = bool(self.ai_client and self.ai_client.configured)
                self.ai_box.setChecked(ok)
                self.ai_box.setEnabled(ok)
        except Exception:  # noqa: BLE001 - 引导失败不能拦着用
            log.exception("首次启动引导失败")

    # ---------- 审核面板：播放器 + 时间微调 + 查找 ----------
    def _build_review_panel(self) -> QWidget:
        """右侧：视频画面 + 时间微调按钮。没有多媒体后端时降级成提示，不影响字幕流程。"""
        panel = QWidget()
        box = QVBoxLayout(panel)
        box.setContentsMargins(6, 0, 0, 0)

        self.player = None
        self.audio = None
        self.preview = PreviewView(with_video=True)
        self.preview.set_style(self.style)
        self.preview.moved.connect(self.on_preview_moved)
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

            self.player = QMediaPlayer(self)
            self.audio = QAudioOutput(self)
            self.audio.setVolume(0.9)
            self.player.setAudioOutput(self.audio)
            if self.preview.video_item is not None:
                self.player.setVideoOutput(self.preview.video_item)
            self.player.positionChanged.connect(self._on_player_position)
            self.player.playbackStateChanged.connect(self._on_play_state)
            self.player.errorOccurred.connect(self._on_player_error)
        except Exception as exc:  # pragma: no cover - 取决于机器上的多媒体后端
            log.warning("播放器不可用：%s", exc)
            self.player = None
            hint = QLabel("这台机器没有可用的播放器后端；预览、时间微调、查找替换仍可用。")
            hint.setWordWrap(True)
            hint.setStyleSheet("color:#a33;")
            box.addWidget(hint)
        box.addWidget(self.preview, 1)

        # 时间轴：拖条＝平移，拖两端＝改起止（比一堆按钮直观）
        self.timeline = CueTimeline()
        self.timeline.changed.connect(self.on_timeline_changed)
        box.addWidget(self.timeline)

        row = QHBoxLayout()
        self.play_btn = QPushButton("播放")
        self.play_btn.setMaximumWidth(80)
        self.play_btn.setEnabled(self.player is not None)
        self.play_btn.clicked.connect(self.toggle_play)
        self.pos_label = QLabel("0.00s")
        self.pos_label.setStyleSheet("color:#666;")
        row.addWidget(self.play_btn)
        row.addWidget(self.pos_label)
        row.addStretch(1)
        box.addLayout(row)

        hint = QLabel("空格 播放/暂停 · Ctrl+←/→ 整条 ±0.1s · Alt+←/→ ±0.5s · Ctrl+Enter 下一处问题")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#666;")
        box.addWidget(hint)

        edge_row = QHBoxLayout()
        self.start_here_btn = QPushButton("起点=播放位")
        self.start_here_btn.setToolTip("把选中这条的开始时间设成播放头的位置（吸附不准时用）")
        self.start_here_btn.clicked.connect(lambda: self.set_edge_at("start"))
        self.end_here_btn = QPushButton("终点=播放位")
        self.end_here_btn.clicked.connect(lambda: self.set_edge_at("end"))
        edge_row.addWidget(self.start_here_btn)
        edge_row.addWidget(self.end_here_btn)
        box.addLayout(edge_row)

        start_row = QHBoxLayout()
        start_row.addWidget(QLabel("起点"))
        for delta in (-0.5, -0.1, 0.1, 0.5):
            btn = QPushButton(f"{delta:+.1f}")
            btn.setMaximumWidth(52)
            btn.clicked.connect(lambda _c=False, d=delta: self.nudge_edge("start", d))
            start_row.addWidget(btn)
        box.addLayout(start_row)

        end_row = QHBoxLayout()
        end_row.addWidget(QLabel("终点"))
        for delta in (-0.5, -0.1, 0.1, 0.5):
            btn = QPushButton(f"{delta:+.1f}")
            btn.setMaximumWidth(52)
            btn.clicked.connect(lambda _c=False, d=delta: self.nudge_edge("end", d))
            end_row.addWidget(btn)
        box.addLayout(end_row)

        shift_row = QHBoxLayout()
        shift_row.addWidget(QLabel("整条"))
        for delta in (-1.0, -0.5, 0.5, 1.0):
            btn = QPushButton(f"{delta:+.1f}")
            btn.setMaximumWidth(52)
            btn.clicked.connect(lambda _c=False, d=delta: self.nudge_current(d))
            shift_row.addWidget(btn)
        box.addLayout(shift_row)

        pos_row = QHBoxLayout()
        pos_row.addWidget(QLabel("位置"))
        for text, dx, dy in (("←", -POS_STEP, 0), ("↑", 0, -POS_STEP), ("↓", 0, POS_STEP), ("→", POS_STEP, 0)):
            btn = QPushButton(text)
            btn.setMaximumWidth(36)
            btn.setToolTip("移动字幕位置（也可以直接在画面上拖动）；勾选「全局锁定」时所有字幕一起动")
            btn.clicked.connect(lambda _c=False, a=dx, b=dy: self.nudge_position(a, b))
            pos_row.addWidget(btn)
        self.lock_box = QCheckBox("全局锁定")
        self.lock_box.setToolTip("勾上：移动量记在样式上，所有字幕一起动；不勾：只动选中的这条")
        pos_row.addWidget(self.lock_box)
        self.pos_reset_btn = QPushButton("归位")
        self.pos_reset_btn.setMaximumWidth(56)
        self.pos_reset_btn.clicked.connect(self.reset_position)
        pos_row.addWidget(self.pos_reset_btn)
        box.addLayout(pos_row)

        self.del_btn = QPushButton("删除本条（Del）")
        self.del_btn.setToolTip("把选中的这条字幕从列表里删掉；删错了用 Ctrl+Z 撤销")
        self.del_btn.clicked.connect(self.delete_current)
        box.addWidget(self.del_btn)

        self.time_problem_label = QLabel("")
        self.time_problem_label.setStyleSheet("color:#a60;")
        self.time_problem_label.setWordWrap(True)
        box.addWidget(self.time_problem_label)
        return panel

    def _current_cue(self) -> tuple[int, Cue] | None:
        """当前选中的行 → (在 self.cues 里的下标, cue)。"""
        model = self.table.selectionModel()
        rows = model.selectedRows() if model is not None else []
        if not rows:
            return None
        row = rows[0].row()
        view = getattr(self, "_view", []) or []
        if not (0 <= row < len(view)):
            return None
        cue = view[row]
        try:
            return self.cues.index(cue), cue
        except ValueError:
            return None

    def on_row_selected(self) -> None:
        cur = self._current_cue()
        if cur is None:
            return
        idx, cue = cur
        self.pos_label.setText(f"{cue.start:.2f}s")
        self._seek(cue.start)
        self._sync_preview(cue)
        if getattr(self, "timeline", None) is not None:
            self.timeline.set_index(idx)

    def on_timeline_changed(self, index: int) -> None:
        """时间轴上拖动之后：列表、预览、时间问题提示一起刷新。"""
        if not (0 <= index < len(self.cues)):
            return
        cue = self.cues[index]
        self._refresh_row(cue)
        self._sync_preview(cue)
        self._update_time_problems()
        if getattr(self, "timeline", None) is not None:
            self.timeline.set_cues(self.cues)
            self.timeline.set_index(index)
        self.statusBar().showMessage(f"第 {index + 1} 条：{cue.start:.2f}s → {cue.end:.2f}s")

    # ---------- 样式 / 位置 / 删除 ----------
    def _build_style_menu(self) -> QMenu:
        menu = QMenu(self)
        for key in PRESET_ORDER:
            style = PRESETS[key]
            action = menu.addAction(style.name)
            action.triggered.connect(lambda _c=False, k=key: self.apply_style(preset_style(k)))
        menu.addSeparator()
        extract = menu.addAction("从素材画面提取样式…")
        extract.setToolTip("抓当前播放位置的一帧，按原片字幕的大小/颜色/位置生成样式")
        extract.triggered.connect(self.extract_style_from_material)
        reset = menu.addAction("恢复默认样式")
        reset.triggered.connect(lambda: self.apply_style(preset_style("default")))
        return menu

    def apply_style(self, style: SubtitleStyle) -> None:
        self.style = style
        if getattr(self, "preview", None) is not None:
            self.preview.set_style(style)
            self.preview.set_cue(self._cue_at_playhead())
        try:
            save_style(style, self.style_path)
        except OSError as exc:
            log.warning("样式保存失败：%s", exc)
        self.statusBar().showMessage(f"样式：{style.name}（{style.font} {style.size}px）")

    def extract_style_from_material(self) -> None:
        path = self._media_path()
        if not path:
            QMessageBox.information(self, "先选视频", "先选一个视频，再提取样式。")
            return
        seconds = 0.0
        if self.player is not None:
            seconds = self.player.position() / 1000.0
        ffmpeg = str(self.paths.home / "..")  # 占位，下面用 find_ffmpeg
        try:
            from .media import find_ffmpeg

            ffmpeg = str(find_ffmpeg())
        except Exception:  # noqa: BLE001 - 找不到就用 PATH 里的
            ffmpeg = "ffmpeg"
        style = extract_style(path, seconds, ffmpeg=ffmpeg)
        if style is None:
            QMessageBox.information(
                self,
                "没找到字幕",
                "这一帧里没找到像字幕的亮色文字。\n"
                "把播放头拖到有字幕的位置再试一次，或者直接选一套预设。",
            )
            return
        self.apply_style(style)
        self.statusBar().showMessage(f"已从画面提取样式：{style.size}px · {style.fill} / 描边 {style.outline}")

    def _cue_at_playhead(self) -> Cue | None:
        """播放位置落在哪条字幕里；没有就返回选中的那条。"""
        if not self.cues:
            return None
        current = None
        if self.player is not None:
            t = self.player.position() / 1000.0
            for cue in self.cues:
                if cue.start <= t < cue.end:
                    current = cue
                    break
        if current is not None:
            return current
        cur = self._current_cue()
        return cur[1] if cur is not None else None

    def _sync_preview(self, cue: Cue | None = None) -> None:
        preview = getattr(self, "preview", None)
        if preview is None:
            return
        cue = cue if cue is not None else self._cue_at_playhead()
        preview.set_style(self.style)
        preview.set_cue(cue)
        if cue is not None:
            preview.set_text(cue.text)

    def on_preview_moved(self, dx: int, dy: int) -> None:
        self.nudge_position(dx, dy)

    def nudge_position(self, dx: int, dy: int) -> None:
        """移动字幕：全局锁定时改样式的全局偏移，否则改选中这条的 pos_x/pos_y。"""
        if self.lock_box.isChecked():
            self.style = self.style.copy(
                offset_x=self.style.offset_x + int(dx),
                offset_y=self.style.offset_y + int(dy),
            )
            try:
                save_style(self.style, self.style_path)
            except OSError:
                pass
            self.preview.set_style(self.style)
            self.preview.set_cue(self._cue_at_playhead())
            self.statusBar().showMessage(
                f"全局位置：{self.style.offset_x:+d}, {self.style.offset_y:+d}（1080p 像素）"
            )
            return

        cur = self._current_cue()
        if cur is None:
            return
        _idx, cue = cur
        cue.pos_x = max(-4000, min(4000, int(cue.pos_x) + int(dx)))
        cue.pos_y = max(-4000, min(4000, int(cue.pos_y) + int(dy)))
        if "pos_edited" not in cue.flags:
            cue.flags.append("pos_edited")
        self.preview.set_cue(cue)
        self.statusBar().showMessage(f"本条位置：{cue.pos_x:+d}, {cue.pos_y:+d}（1080p 像素）")

    def reset_position(self) -> None:
        if self.lock_box.isChecked():
            self.apply_style(self.style.copy(offset_x=0, offset_y=0))
            return
        cur = self._current_cue()
        if cur is None:
            return
        cue = cur[1]
        cue.pos_x = cue.pos_y = 0
        if "pos_edited" in cue.flags:
            cue.flags.remove("pos_edited")
        self.preview.set_cue(cue)

    def delete_current(self) -> None:
        cur = self._current_cue()
        if cur is None:
            return
        idx, cue = cur
        if 0 <= idx < len(self.cues):
            self.cues.pop(idx)
            self._deleted.append((idx, cue))
            self.fill_table()
            self.preview.clear()
            self.statusBar().showMessage(f"已删除一条（还剩 {len(self.cues)} 条），Ctrl+Z 可撤销")

    def undo_delete(self) -> None:
        if not self._deleted:
            self.statusBar().showMessage("没有可撤销的删除")
            return
        idx, cue = self._deleted.pop()
        self.cues.insert(max(0, min(idx, len(self.cues))), cue)
        self.fill_table()
        self.preview.set_cue(cue)
        self.statusBar().showMessage(f"已撤销删除（{len(self.cues)} 条）")

    def on_table_menu(self, pos) -> None:  # noqa: ANN001
        menu = QMenu(self)
        menu.addAction("删除本条", self.delete_current)
        menu.addAction("撤销删除（Ctrl+Z）", self.undo_delete)
        menu.addSeparator()
        menu.addAction("起点=播放位", lambda: self.set_edge_at("start"))
        menu.addAction("终点=播放位", lambda: self.set_edge_at("end"))
        menu.addAction("重置位置", self.reset_position)
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def on_item_changed(self, item: QTableWidgetItem) -> None:
        """表格里改完文字 → 同步回 cue，并立刻反映到右侧预览。"""
        if item is None or item.column() != self.COL_TEXT:
            return
        view = getattr(self, "_view", []) or []
        row = item.row()
        if not (0 <= row < len(view)):
            return
        cue = view[row]
        text = item.text().strip()
        if text == cue.text:
            return
        cue.text = text
        preview = getattr(self, "preview", None)
        if preview is not None and preview.isVisible():
            self._sync_preview(cue)

    def _media_path(self) -> str:
        return self.path_edit.text().strip()

    def _seek(self, seconds: float) -> None:
        if self.player is None:
            return
        path = self._media_path()
        if not path:
            return
        if self.player.source().isEmpty():
            self.player.setSource(QUrl.fromLocalFile(path))
        try:
            before = float(self.cfg.get("player", {}).get("seek_before", 0.3))
        except (TypeError, ValueError):
            before = 0.3
        self.player.setPosition(int(max(0.0, seconds - max(0.0, before)) * 1000))

    def toggle_play(self) -> None:
        if self.player is None:
            return
        path = self._media_path()
        if not path:
            return
        from PySide6.QtMultimedia import QMediaPlayer

        if self.player.source().isEmpty():
            self.player.setSource(QUrl.fromLocalFile(path))
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _on_play_state(self, state) -> None:
        from PySide6.QtMultimedia import QMediaPlayer

        self.play_btn.setText("暂停" if state == QMediaPlayer.PlayingState else "播放")

    def _on_player_position(self, ms: int) -> None:
        self.pos_label.setText(f"{ms / 1000:.2f}s")
        # 播放到哪条就把哪条画到画面上（没在播放时拖动播放头也一样）。
        preview = getattr(self, "preview", None)
        if preview is None or not self.cues:
            return
        t = ms / 1000.0
        active = None
        for cue in self.cues:
            if cue.start <= t < cue.end:
                active = cue
                break
        if active is not preview.current_cue:
            preview.set_cue(active)
        if getattr(self, "timeline", None) is not None:
            self.timeline.set_position(t)

    def _on_player_error(self, *_args) -> None:
        msg = self.player.errorString() if self.player is not None else ""
        log.warning("播放失败：%s", msg)
        self.pos_label.setText("播放失败")

    def _refresh_row(self, cue: Cue) -> None:
        """时间改过之后只刷新那一行，别丢选中状态。"""
        view = getattr(self, "_view", []) or []
        if cue not in view:
            return
        row = view.index(cue)
        item = self.table.item(row, 1)
        if item is not None:
            item.setText(f"{cue.start:7.2f}–{cue.end:6.2f}")
        flags_item = self.table.item(row, 3)
        if flags_item is not None:
            flags_item.setText(_flag_text(cue))
            flags_item.setToolTip(_flag_tooltip(cue))
        self._update_time_problems()
        self._sync_preview(cue)
        if getattr(self, "timeline", None) is not None:
            self.timeline.set_cues(self.cues)

    def _update_time_problems(self) -> None:
        bad = time_problems(self.cues)
        self.time_problem_label.setText(f"时间有问题：{len(bad)} 条" if bad else "")
        self.table.setToolTip("")

    def nudge_current(self, delta: float) -> None:
        cur = self._current_cue()
        if cur is None:
            self.statusBar().showMessage("先选一行再调时间", 3000)
            return
        idx, cue = cur
        prev_end, next_start = neighbors(self.cues, idx)
        if shift_cue(cue, delta, prev_end=prev_end, next_start=next_start):
            self._refresh_row(cue)
            self.statusBar().showMessage(f"整条平移 {delta:+.1f}s → {cue.start:.2f}–{cue.end:.2f}", 3000)
        else:
            self.statusBar().showMessage("挪不动：会和相邻条重叠或太短", 3000)

    def nudge_edge(self, edge: str, delta: float) -> None:
        cur = self._current_cue()
        if cur is None:
            return
        idx, cue = cur
        prev_end, next_start = neighbors(self.cues, idx)
        value = (cue.start if edge == "start" else cue.end) + delta
        if set_edge(cue, edge, value, prev_end=prev_end, next_start=next_start):
            self._refresh_row(cue)
            self.statusBar().showMessage(f"{'起点' if edge == 'start' else '终点'} {delta:+.1f}s → {cue.start:.2f}–{cue.end:.2f}", 3000)
        else:
            self.statusBar().showMessage("改不动：会和相邻条重叠或太短", 3000)

    def set_edge_at(self, edge: str) -> None:
        cur = self._current_cue()
        if cur is None:
            self.statusBar().showMessage("先选一行", 3000)
            return
        idx, cue = cur
        if self.player is not None and not self.player.source().isEmpty():
            value = self.player.position() / 1000.0
        else:
            value = cue.start if edge == "start" else cue.end
        prev_end, next_start = neighbors(self.cues, idx)
        if set_edge(cue, edge, value, prev_end=prev_end, next_start=next_start):
            self._refresh_row(cue)
            self.statusBar().showMessage(f"已设为 {value:.2f}s", 3000)
        else:
            self.statusBar().showMessage("设不了：会和相邻条重叠或太短", 3000)

    def do_find(self, direction: int = 1) -> None:
        query = self.find_edit.text().strip()
        if not query:
            return
        view = getattr(self, "_view", []) or []
        start = self.table.currentRow() + 1 if self.table.currentRow() >= 0 else 0
        for offset in range(len(view)):
            row = (start + offset * direction) % max(1, len(view))
            if query in view[row].text:
                self.table.selectRow(row)
                self.table.scrollToItem(self.table.item(row, self.COL_TEXT))
                return
        self.statusBar().showMessage(f"没找到「{query}」", 3000)

    def do_replace(self, limit: int | None) -> None:
        query = self.find_edit.text().strip()
        if not query:
            return
        view = getattr(self, "_view", []) or []
        repl = self.replace_edit.text()
        if limit is None:
            changed = search_replace(view, query, repl)
            self.fill_table()
            self.statusBar().showMessage(f"替换了 {changed} 条", 5000)
            return
        cur = self._current_cue()
        if cur is None:
            return
        idx, cue = cur
        if query in cue.text:
            cue.text = cue.text.replace(query, repl)
            if "search_replaced" not in cue.flags:
                cue.flags.append("search_replaced")
            item = self.table.item(self.table.currentRow(), self.COL_TEXT)
            if item is not None:
                item.setText(cue.text)
            self.statusBar().showMessage("已替换 1 条", 3000)
        else:
            self.do_find(1)
            self.statusBar().showMessage("这一行没有该文字，已跳到下一处", 3000)

    def jump_next_problem(self) -> None:
        """Ctrl+Enter：跳到下一处低分 / 存疑 / 幻听 / 时间有问题的行。"""
        view = getattr(self, "_view", []) or []
        bad_time = {i for i in time_problems(self.cues)}
        rows = [
            row
            for row, cue in enumerate(view)
            if cue.review_score < LOW_SCORE
            or "ai_uncertain" in cue.flags
            or "no_speech" in cue.flags
            or self.cues.index(cue) in bad_time
        ]
        if not rows:
            self.statusBar().showMessage("没有需要处理的行", 3000)
            return
        cur = self.table.currentRow()
        nxt = next((r for r in rows if r > cur), rows[0])
        self.table.selectRow(nxt)
        self.table.scrollToItem(self.table.item(nxt, self.COL_TEXT))

    def _build_export_menu(self) -> QMenu:
        menu = QMenu(self)
        act_srt = menu.addAction("SRT（剪映 / PR 可直接导入）")
        act_srt.triggered.connect(lambda: self.export_subtitles("srt"))
        act_ass = menu.addAction("ASS（带样式，烧录 / 播放器）")
        act_ass.triggered.connect(lambda: self.export_subtitles("ass"))
        return menu

    # ---------- 导出 ----------
    def on_export_clicked(self) -> None:
        self.export_subtitles(str(self.export_mode.currentData() or "srt"))

    # ---------- 设置 ----------
    def open_settings(self) -> None:
        from .settings_page import SettingsDialog

        dialog = SettingsDialog(self.paths, self.cfg, self)
        if dialog.exec() != QDialog.Accepted:
            return
        self.cfg, warnings = load_config(self.paths.config_file)
        for warn in warnings:
            log.warning("配置：%s", warn)
        self._reload_dicts()
        self.statusBar().showMessage(
            f"设置已保存：模型 {self.cfg.get('asr', {}).get('model', 'medium')}、"
            f"质量档 {self.cfg.get('export', {}).get('quality', 3)}",
            5000,
        )

    # ---------- 词表 ----------
    def _reload_dicts(self) -> None:
        """扫描 dicts/ 目录，重建下拉框（一个游戏一个 json）。"""
        self.dict_combo.blockSignals(True)
        self.dict_combo.clear()
        self.dict_combo.addItem("（不使用词表）", None)
        try:
            files = sorted(self.paths.dicts_dir.glob("*.json"))
        except OSError:
            files = []
        for path in files:
            pack, report = load_pack(path)
            if pack is None:
                log.warning("词表 %s 载入失败：%s", path.name, report.error)
                self.dict_combo.addItem(f"⚠ {path.stem}（载入失败）", None)
                continue
            label = f"{pack.title}（{len(pack.verified_terms())}/{len(pack.terms)}）"
            self.dict_combo.addItem(label, str(path))
            # 下拉框窄，标题会被截断；完整信息放 tooltip。
            self.dict_combo.setItemData(
                self.dict_combo.count() - 1,
                f"{pack.title}\n{path.name}\n已验证 {len(pack.verified_terms())} / 共 {len(pack.terms)} 条\n"
                f"只有已验证的前 20 条会进 initial_prompt",
                Qt.ItemDataRole.ToolTipRole,
            )
        self.dict_combo.blockSignals(False)
        self._on_dict_changed(self.dict_combo.currentIndex())

    def _on_dict_changed(self, index: int) -> None:
        data = self.dict_combo.itemData(index)
        if not data:
            self.dict_hint.setText("不注入术语")
            return
        # 有配套主播档案时给个提示，免得「明明放了档案却没生效」这种误会
        persona = persona_for_dict(self.paths.home / "personas", data)
        self.dict_hint.setText(f"主播档案：{persona.name}" if persona and persona.name else "")

    def _import_dict(self) -> None:
        """导入一个词表 json：先校验，再复制进 dicts/（同名先问）。"""
        path, _ = QFileDialog.getOpenFileName(
            self, "导入词表", str(Path.home()), "词表 (*.json);;所有文件 (*.*)"
        )
        if not path:
            return
        pack, report = load_pack(Path(path))
        if pack is None:
            QMessageBox.warning(self, "词表格式不对", report.error)
            return
        target = self.paths.dicts_dir / f"{pack.game}.json"
        if target.exists():
            answer = QMessageBox.question(
                self, "已存在同名词表", f"{target.name} 已存在，要覆盖吗？"
            )
            if answer != QMessageBox.Yes:
                return
        shutil.copyfile(path, target)
        self._reload_dicts()
        for i in range(self.dict_combo.count()):
            if self.dict_combo.itemData(i) == str(target):
                self.dict_combo.setCurrentIndex(i)
                break
        self.statusBar().showMessage(
            f"已导入 {pack.title}（{report.loaded} 条"
            + (f"，跳过 {len(report.skipped)} 条" if report.skipped else "")
            + "）"
        )

    def _selected_pack(self) -> tuple[DictPack | None, str]:
        data = self.dict_combo.itemData(self.dict_combo.currentIndex())
        if not data:
            return None, ""
        pack, report = load_pack(Path(data))
        if pack is None:
            return None, f"{Path(data).name}：{report.error}"
        if report.skipped:
            log.warning(
                "词表 %s 跳过 %d 条：%s",
                Path(data).name,
                len(report.skipped),
                "；".join(report.skipped[:5]),
            )
        return pack, ""

    # ---------- 选文件 ----------
    def pick_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频",
            str(Path.home()),
            "视频 (*.mp4 *.mkv *.mov *.avi *.flv *.ts *.webm);;所有文件 (*.*)",
        )
        if not path:
            return
        self.load_video(Path(path))

    # ---------- 拖入 / 载入 ----------
    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        paths = [
            Path(u.toLocalFile())
            for u in event.mimeData().urls()
            if u.isLocalFile() and u.toLocalFile()
        ]
        videos = [p for p in paths if p.suffix.lower() in VIDEO_SUFFIXES]
        if not videos:
            QMessageBox.information(
                self, "不支持的文件", "只认这些格式：" + "、".join(sorted(VIDEO_SUFFIXES))
            )
            return
        if len(videos) > 1:
            QMessageBox.information(
                self, "一次一个", "v1 一次只处理一个视频，先用第一个（其余请单独再拖）。"
            )
        self.load_video(videos[0])

    def load_video(self, path: Path) -> None:
        """选完/拖完之后的统一入口：读元信息、拦无音轨、重置界面。"""
        self.path_edit.setText(str(path))
        self.export_btn.setEnabled(False)
        self.table.setRowCount(0)
        self.cues = []
        if self.preview is not None:
            self.preview.clear()
        if self.player is not None:
            self.player.setSource(QUrl())
        try:
            info = probe_media(path)
        except Exception as exc:  # noqa: BLE001
            self.info_label.setText(f"读取元信息失败：{exc}")
            self._set_media_ok(False, "读不出媒体信息，换个文件试试。")
            return

        v = info.video
        parts = [f"{format_duration(info.duration)}", f"{info.size / 1024 / 1024:.0f} MB"]
        if v:
            parts.append(f"{v.width}×{v.height}")
            parts.append(f"{v.fps:.2f} fps" if v.fps else v.codec)
            # 预览场景固定 1920×1080，视频项会被缩放到该矩形；
            # 这里不能再把字幕画布改成真实分辨率，否则字幕会跑偏。
        parts.append("有音轨" if info.audio else "⚠ 无音轨")
        self.info_label.setText(" · ".join(parts))
        if info.audio is None:
            self._set_media_ok(False, "该文件没有音轨，无法识别。")
        else:
            self._set_media_ok(True, "")

    def _set_media_ok(self, ok: bool, reason: str) -> None:
        self._media_ok = ok
        self._media_error = reason
        self.start_btn.setEnabled(bool(self.path_edit.text()) and ok)
        if not ok and reason:
            self.status_label.setText(reason)

    # ---------- 识别 ----------
    def start(self) -> None:
        path = Path(self.path_edit.text())
        if not path.exists():
            QMessageBox.warning(self, "文件不存在", "选中的文件找不到了，重新选一次。")
            return
        if not getattr(self, "_media_ok", True):
            QMessageBox.critical(
                self, "无法识别", getattr(self, "_media_error", "") or "这个视频不能识别。"
            )
            return

        self.bar.setValue(0)
        self.table.setRowCount(0)
        self.cues = []
        self.export_btn.setEnabled(False)
        self.start_btn.setEnabled(False)
        self.pick_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.status_label.setText("准备中…")

        pack, err = self._selected_pack()
        if err:
            QMessageBox.warning(self, "词表载入失败", err)
            self.start_btn.setEnabled(True)
            self.pick_btn.setEnabled(True)
            self.cancel_btn.setEnabled(False)
            return

        # 主播档案默认关闭（实测会掉点）：config 里 ai.persona = "" 关闭，
        # "auto" 跟着词表找 personas/<词表名>.json，其他值当路径读。
        from .persona import load_persona as _load_persona

        dict_path = self.dict_combo.itemData(self.dict_combo.currentIndex())
        persona_sel = str(self.cfg.get("ai", {}).get("persona", "") or "").strip()
        if persona_sel == "auto":
            persona = persona_for_dict(self.paths.home / "personas", dict_path)
        elif persona_sel:
            persona = _load_persona(Path(persona_sel))
        else:
            persona = None

        self.thread = QThread(self)
        self.worker = RecognizeWorker(
            path,
            self.paths.models_dir,
            device=str(self.cfg.get("asr", {}).get("device", "auto")),
            persona=persona,
            dict_pack=pack,
            ai_client=self.ai_client if self.ai_box.isChecked() else None,
            filter_noise=self.noise_box.isChecked(),
            model=str(self.cfg.get("asr", {}).get("model", "medium")),
            refine=str(self.refine_mode.currentData() or "all"),
            duo=self.duo_box.isChecked(),
            duo_model=("medium" if str(self.cfg.get("asr", {}).get("model", "medium")) == "large-v3" else "large-v3"),
            ocr=self.ocr_box.isChecked(),
            ocr_fps=float(self.cfg.get("ocr", {}).get("sample_fps", 0.2) or 0.2),
            ocr_cache_dir=self.paths.cache_dir,
        )
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.stage.connect(self.on_stage)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        for sig in (self.worker.finished, self.worker.failed):
            sig.connect(self.thread.quit)
        self.thread.finished.connect(self.on_thread_done)
        self.thread.start()

    def cancel(self) -> None:
        if self.export_worker:
            self._export_cancelled = True
            self.status_label.setText("正在取消…")
            self.export_worker.cancel()
            return
        if self.worker:
            self.status_label.setText("正在取消…")
            self.worker.cancel()

    def on_stage(self, text: str) -> None:
        self.statusBar().showMessage(text)

    def on_progress(self, done: float, total: float) -> None:
        if total > 0:
            self.bar.setValue(int(done / total * 1000))
        self.status_label.setText(f"识别中 {done:.0f}/{total:.0f} 秒")

    def on_finished(self, payload: dict) -> None:
        self.payload = payload
        self.cues = payload["cues"]
        self.fill_table()
        if getattr(self, "timeline", None) is not None:
            self.timeline.set_cues(self.cues)
            self.timeline.set_duration(float(payload.get("duration") or 0.0))
            self.timeline.set_index(0 if self.cues else -1)
        if self.cues and self.preview is not None:
            self.preview.set_cue(self.cues[0])
        self.bar.setValue(1000)
        self.export_btn.setEnabled(bool(self.cues))
        self.status_label.setText(
            f"{len(self.cues)} 条 · {payload['device']}/{payload['compute_type']} · "
            f"识别 {payload['elapsed']:.1f}s（{payload['rtf']:.1f}x 实时）· "
            f"预热 {payload['warmup']:.0f}s · 总 {payload['total_sec']:.0f}s"
        )
        dict_part = (
            f" · 词表 {payload['dict_name']}（{payload['dict_terms']} 条，命中 {payload['dict_hits']} 行）"
            if payload.get("dict_name")
            else ""
        )
        self.statusBar().showMessage(
            f"完成：吸附 {payload['moved']} 条，疑似幻听 {payload['no_speech']} 条"
            + (f"，AI 存疑 {payload['uncertain']} 条" if payload.get("uncertain") else "")
            + (f"，已过滤含糊/乱叫 {payload['noise_dropped']} 条" if payload.get("noise_dropped") else "")
            + dict_part
            + (" · 词表 prompt 已自动停用" if payload.get("prompt_dropped") else "")
            + (f" · 术语订正 {payload['normalized']} 条" if payload.get("normalized") else "")
            + (f" · {payload['ocr']}" if payload.get("ocr") else "")
            + (f" · {payload['proof']}" if payload.get("proof") else "")
            + (
                f" · AI 消耗 {payload['tokens_in']:,} + {payload['tokens_out']:,} token"
                if payload.get("tokens_in") or payload.get("tokens_out")
                else ""
            )
        )

    def on_failed(self, message: str) -> None:
        self.status_label.setText(message)
        self.statusBar().showMessage(message)
        if message != "已取消":
            self._show_error("识别失败", message)

    def _show_error(self, title: str, message: str) -> None:
        """错误弹窗，带「复制错误信息」按钮（F8.4）。"""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle(title)
        box.setText(message.splitlines()[0][:300] if message else title)
        box.setDetailedText(message)
        copy_btn = box.addButton("复制错误信息", QMessageBox.ButtonRole.ActionRole)
        box.addButton("关闭", QMessageBox.ButtonRole.AcceptRole)
        box.exec()
        if box.clickedButton() is copy_btn:
            from PySide6.QtWidgets import QApplication

            QApplication.clipboard().setText(f"{title}\n{message}")
            self.statusBar().showMessage("错误信息已复制到剪贴板", 4000)

    def on_thread_done(self) -> None:
        self.start_btn.setEnabled(bool(self.path_edit.text()))
        self.pick_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        if self.thread:
            self.thread.deleteLater()
        self.thread = None
        self.worker = None

    def _view_cues(self) -> list[Cue]:
        """按上方「显示」下拉挑出要显示的行（导出不受影响）。"""
        combo = getattr(self, "view_combo", None)
        mode = str(combo.currentData() or "all") if combo is not None else "all"
        if mode == "low":
            return [c for c in self.cues if c.review_score < LOW_SCORE]
        if mode == "uncertain":
            return [
                c for c in self.cues
                if "ai_uncertain" in c.flags or (c.ai_suspect is not None and c.ai_suspect >= 0.5)
            ]
        if mode == "duo":
            return [
                c for c in self.cues
                if "model_diff" in c.flags or "model_seg" in c.flags or "model_missing" in c.flags
            ]
        if mode == "nospeech":
            return [c for c in self.cues if "no_speech" in c.flags]
        return list(self.cues)

    # ---------- 列表 ----------
    def fill_table(self) -> None:
        view = self._view_cues()
        self._view = view
        self.table.setRowCount(len(view))
        for row, cue in enumerate(view):
            idx = QTableWidgetItem(str(row + 1))
            idx.setFlags(idx.flags() & ~Qt.ItemIsEditable)
            span = QTableWidgetItem(f"{cue.start:7.2f}–{cue.end:6.2f}")
            span.setFlags(span.flags() & ~Qt.ItemIsEditable)
            shown = cue.display_score
            score = QTableWidgetItem(f"{shown:.2f}")
            if cue.ai_suspect is not None:
                score.setToolTip(
                    f"AI 判可疑度 {cue.ai_suspect:.2f}（0 = 没毛病，1 = 基本确定有错）\n"
                    f"声学 {cue.score:.2f} / 整窗 AI 语义 {cue.ai_score:.2f}"
                )
            else:
                score.setToolTip(f"声学 {cue.score:.2f}（未送 AI 复核）")
            score.setFlags(score.flags() & ~Qt.ItemIsEditable)
            flags_text = _flag_text(cue)
            flags = QTableWidgetItem(flags_text)
            flags.setToolTip(_flag_tooltip(cue))
            flags.setFlags(flags.flags() & ~Qt.ItemIsEditable)
            text = QTableWidgetItem(cue.text)

            if cue.ai_suspect is not None and cue.ai_suspect >= 0.5:
                for item in (idx, span, score, flags, text):
                    item.setBackground(QColor(255, 226, 196))
            elif cue.review_score < LOW_SCORE:
                for item in (idx, span, score, flags, text):
                    item.setBackground(QColor(255, 244, 200))
            if "ai_uncertain" in cue.flags:
                for item in (idx, span, score, flags, text):
                    item.setBackground(QColor(255, 232, 214))
            if "no_speech" in cue.flags:
                for item in (idx, span, score, flags, text):
                    item.setBackground(QColor(255, 214, 214))

            self.table.setItem(row, 0, idx)
            self.table.setItem(row, 1, span)
            self.table.setItem(row, 2, score)
            self.table.setItem(row, 3, flags)
            self.table.setItem(row, self.COL_TEXT, text)

        count = getattr(self, "view_count", None)
        if count is not None:
            count.setText(f"{len(view)} / {len(self.cues)} 条")
        self._update_time_problems()

    def collect_cues(self) -> list[Cue]:
        """把表里改过的文字读回来（只覆盖可见行，其余保持原样）。"""
        view = getattr(self, "_view", None) or self.cues
        for row, cue in enumerate(view):
            item = self.table.item(row, self.COL_TEXT)
            if item is not None:
                cue.text = item.text().strip()

        out: list[Cue] = []
        for cue in self.cues:
            out.append(
                Cue(
                    index=len(out),
                    start=cue.start,
                    end=cue.end,
                    text=cue.text,
                    source_index=cue.source_index,
                    avg_logprob=cue.avg_logprob,
                    no_speech_prob=cue.no_speech_prob,
                    score=cue.score,
                    term_hit=cue.term_hit,
                    ai_score=cue.ai_score,
                    ai_suspect=cue.ai_suspect,
                    words=list(cue.words),
                    flags=list(cue.flags),
                    pos_x=cue.pos_x,
                    pos_y=cue.pos_y,
                    alt_text=cue.alt_text,
                )
            )
        return out

    def _has_positions(self, cues) -> bool:  # noqa: ANN001
        """有没有位置偏移（样式全局或逐条）——SRT 存不下时要提示。"""
        if getattr(self, "style", None) is not None and (self.style.offset_x or self.style.offset_y):
            return True
        return any(getattr(c, "pos_x", 0) or getattr(c, "pos_y", 0) for c in cues)

    def export_subtitles(self, fmt: str = "") -> None:
        """导出：SRT/ASS 文件，或硬字幕 / 无损封装视频（P5）。"""

        mode = fmt or str(self.export_mode.currentData() or "srt")
        cues = [c for c in self.collect_cues() if c.text]
        if self.drop_hallu_box.isChecked():
            cues = [c for c in cues if "no_speech" not in c.flags]
        if not cues:
            QMessageBox.information(self, "没有可导出的字幕", "列表是空的，或者全被过滤了。")
            return

        src = Path(self.path_edit.text())
        stem = src.stem or "subtitle"
        if mode in {"srt", "ass"}:
            if mode == "ass":
                default = src.with_name(stem + "_sub.ass")
                filt = "ASS 字幕 (*.ass)"
            else:
                default = src.with_name(stem + "_sub.srt")
                filt = "SRT 字幕 (*.srt)"
            path, _ = QFileDialog.getSaveFileName(self, "导出字幕", str(default), filt)
            if not path:
                return
            try:
                stats = ExportStats()
                if mode == "ass":
                    write_ass(
                        path,
                        cues,
                        skip_no_speech=False,
                        style=ass_style_for(self.style),
                        stats=stats,
                    )
                else:
                    write_srt(path, cues, skip_no_speech=False, stats=stats)
            except Exception as exc:  # noqa: BLE001
                self._show_error("导出失败", str(exc))
                return
            note = f"已导出 {path}（{stats.summary()}）"
            if mode == "srt" and self._has_positions(cues):
                note += "；SRT 不含位置信息，位置已忽略（要位置请导出 ASS 或烧录）"
            self.statusBar().showMessage(note)
            return

        # 视频导出：后台线程 + 进度条 + 可取消
        suffix = "_burned.mp4" if mode == "burn" else "_soft.mp4"
        if mode == "remux" and self._has_positions(cues):
            QMessageBox.information(
                self,
                "位置会丢",
                "无损封装用的是 SRT 字幕轨，SRT 没有坐标，逐条位置会被忽略。\n"
                "要保留位置请选「硬字幕视频」。",
            )
        default = src.with_name(stem + suffix)
        path, _ = QFileDialog.getSaveFileName(self, "导出视频", str(default), "MP4 视频 (*.mp4)")
        if not path:
            return
        out = unique_path(path)
        self._export_path = str(out)
        self._export_note = ""
        self.bar.setValue(0)
        self.export_btn.setEnabled(False)
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self._export_cancelled = False
        self.export_thread = QThread(self)
        self.export_worker = ExportWorker(
            mode,
            src,
            out,
            cues,
            quality=int(self.cfg.get("export", {}).get("quality", 3)),
            prefer=str(self.cfg.get("export", {}).get("encoder", "auto")),
            fonts_dir=self.paths.fonts_dir,
            style=self.style,
        )
        self.export_worker.moveToThread(self.export_thread)
        self.export_thread.started.connect(self.export_worker.run)
        self.export_worker.progress.connect(self._on_export_progress)
        self.export_worker.finished.connect(self._on_export_finished)
        self.export_worker.failed.connect(self._on_export_failed)
        for sig in (self.export_worker.finished, self.export_worker.failed):
            sig.connect(self.export_thread.quit)
        self.export_thread.finished.connect(self._on_export_done)
        self.export_thread.start()

    def _on_export_progress(self, pct: int, text: str) -> None:
        self.bar.setValue(max(0, min(100, pct)))
        self.status_label.setText(f"{text} {pct}%")

    def _on_export_finished(self, msg: str) -> None:
        self._export_note = msg
        self.bar.setValue(100)
        self.status_label.setText(msg)

    def _on_export_failed(self, msg: str) -> None:
        self._export_note = ""
        self.status_label.setText(msg)
        if not self._export_cancelled:
            self._show_error("导出失败", msg)

    def _on_export_done(self) -> None:
        self.export_btn.setEnabled(bool(self.cues))
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.export_worker = None
        note = getattr(self, "_export_note", "")
        path = getattr(self, "_export_path", "")
        if note:
            self.statusBar().showMessage(f"{note} → {path}")
            QMessageBox.information(self, "导出完成", f"{note}\n\n文件：{path}")

    # ---------- 关窗 ----------
    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if self.worker:
            self.worker.cancel()
        if self.export_worker:
            self._export_cancelled = True
            self.export_worker.cancel()
        if self.thread:
            self.thread.quit()
            self.thread.wait(5000)
        if self.export_thread:
            self.export_thread.quit()
            self.export_thread.wait(8000)
        super().closeEvent(event)


def run_gui(paths: Paths) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("GameSub")
    window = MainWindow(paths)
    window.show()
    return app.exec()


def main(argv: list[str] | None = None) -> int:
    return run_gui(Paths(None).ensure())


if __name__ == "__main__":
    sys.exit(main())
