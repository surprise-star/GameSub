# GameSub

本地运行的游戏视频字幕工具：把已经剪好、配好音的视频丢进去，自动识别、断句、纠错，人工过一遍，导出可直接导入剪映/PR 的字幕，或者直接烧成硬字幕。

**定位很窄**：只做字幕这一件事。不剪辑、不调色、不做说话人分离、不做翻译。Windows only。

## 功能一览

- **识别**：faster-whisper（medium / large-v3），有显卡走 CUDA，没有自动回退 CPU
- **断句**：按词级时间戳切，20 字上限、9 字/秒上限、静音 >1.5 秒强制断开
- **时间校准**：用 VAD 把字幕端点吸附到真实语音边界，可整体撤销
- **词表**：每个游戏一份 JSON（角色/地图/黑话 + 别名 + 同音错形），错形做确定性替换
- **AI 校对**：接任何 OpenAI 兼容接口，整窗重切 + 逐行复核，每行给 0~1 的可疑度
- **审核界面**：播放器、时间轴拖动、逐条改字/删除/撤销、查找替换、双模型分歧
- **样式与位置**：六套预设、可从画面提取原字幕样式、单条或全局移动
- **导出**：SRT（剪映/PR 可直接导入）/ ASS / 硬字幕（NVENC 或 x265）/ 无损封装

详细能力与边界见 **[docs/功能说明.md](docs/功能说明.md)**。

## 现状（诚实版）

- 功能完整，能跑通「选视频 → 识别 → 审核 → 导出」。
- 准确率（约 4 分钟中文游戏实况，对照画面原字幕）：整句完全一致约 **52%**，字符级准确率约 **54%**，逐句平均相似度约 **75%**。参考字幕由 OCR 重建、带噪声，所以这是下限。
- 错得最多的是**专有名词的同音字**，靠词表错形改善；其次是**断句与原片节奏不一致**。
- 识别**不是确定性的**：同一段音频跑两次文本相似度约 89%，内置退化重试护栏但只能缓解。

## 环境要求

- Windows 10/11
- Python 3.12
- ffmpeg（**必须带 libass / libx264 / libx265**，推荐 [BtbN gpl-shared](https://github.com/BtbN/FFmpeg-Builds/releases)）
- 可选：NVIDIA 显卡（CUDA 12 运行时 + cuDNN 9）
- 可选：OpenAI 兼容的 AI 接口，不配也能用，只是没有 AI 校对

## 安装

```powershell
python -m venv .venv
.venv\Scripts\pip install -e .
```

模型（faster-whisper / CTranslate2 格式）放到 `data\models\faster-whisper-medium\`，目录里要有 `model.bin`、`config.json`、`tokenizer.json`、`vocabulary.txt`。

ffmpeg 放到 `tools\ffmpeg\bin\`，或设置环境变量 `GAMESUB_FFMPEG_DIR`。

## 运行

```powershell
.venv\Scripts\python -m gamesub --gui
```

或双击 `启动GameSub.bat`。首次启动会引导选模型、填 API Key；Key 用 Windows DPAPI 加密存进 `data\config.toml`，不落明文。

## 目录

```
src/gamesub/    程序本体（26 个模块：识别、断句、词表、校对、导出、界面）
tests/          单元测试
tools/          开发与评测脚本（不参与打包）
packaging/      PyInstaller 打包脚本
docs/           功能说明
```

## 测试

```powershell
.venv\Scripts\python -m pytest -q
```

## 已知限制

- 只支持 Windows。
- 硬字幕会重新编码，画质有损（默认 NVENC cq=20，SSIM 约 0.98）。
- 不要中途退出：不做断点续传，关掉要从头跑。
- 不内置任何游戏词表，词表需要自己整理。
- 可疑度是 AI 判断，不是真值：黑话可能被判可疑，也可能判漏。

## 许可证

MIT，见 [LICENSE](LICENSE)。
