"""ASR 冒烟测试：在给定音频上比 CUDA 与 CPU 两条路，打印耗时与首段结果。

用法：python tools/bench_asr.py <模型目录> <音视频文件>
"""
from __future__ import annotations

import sys
import time
import traceback

from faster_whisper import WhisperModel

from gamesub.cuda_env import prepare_cuda_dlls
from gamesub.media import decode_audio


def run(model_dir: str, audio, device: str, compute_type: str) -> None:
    print(f"--- {device}/{compute_type} ---", flush=True)
    try:
        t0 = time.perf_counter()
        model = WhisperModel(model_dir, device=device, compute_type=compute_type)
        load_s = time.perf_counter() - t0
        print(f"加载模型 {load_s:.1f}s", flush=True)

        t0 = time.perf_counter()
        segments, info = model.transcribe(audio, language="zh", vad_filter=False, beam_size=1)
        segments = list(segments)
        asr_s = time.perf_counter() - t0
        speed = info.duration / asr_s if asr_s > 0 else 0.0
        print(f"识别 {asr_s:.1f}s / 音频 {info.duration:.1f}s → {speed:.2f}x 实时", flush=True)
        print(f"语言 {info.language} p={info.language_probability:.2f}，段数 {len(segments)}", flush=True)
        for seg in segments[:8]:
            print(f"  [{seg.start:6.2f}-{seg.end:6.2f}] {seg.text.strip()}", flush=True)
    except Exception as exc:  # 显卡不可用时要把原因留下来
        print(f"失败：{type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc(limit=4)


if __name__ == "__main__":
    model_dir, media_path = sys.argv[1], sys.argv[2]
    print("CUDA DLL 目录：", [str(p) for p in prepare_cuda_dlls()] or "无", flush=True)
    audio = decode_audio(media_path)
    print(f"音频 {len(audio)/16000:.1f}s（16 kHz 单声道）", flush=True)
    run(model_dir, audio, "cuda", "float16")
    run(model_dir, audio, "cpu", "int8")
