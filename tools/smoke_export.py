"""P5 导出冒烟：ExportWorker 的三条链路（SRT / 无损封装 / 硬字幕）。

硬字幕默认跳过（要重编码，慢）；加 --burn 才跑。
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from gamesub.burn import probe_subtitle_streams
from gamesub.export import parse_srt, validate_srt
from gamesub.gui_main import ExportWorker
from gamesub.subtitles import Cue

SRC = Path(__file__).resolve().parents[1] / "data" / "sample.mp4"


def make_cues() -> list[Cue]:
    return [
        Cue(index=0, start=0.5, end=2.0, text="第一句测试"),
        Cue(index=1, start=2.4, end=4.0, text="第二句测试"),
    ]


class Catcher:
    def __init__(self) -> None:
        self.msgs: list[str] = []
        self.errors: list[str] = []
        self.pcts: list[int] = []

    def on_progress(self, pct: int, _text: str) -> None:
        self.pcts.append(pct)

    def on_finished(self, msg: str) -> None:
        self.msgs.append(msg)

    def on_failed(self, msg: str) -> None:
        self.errors.append(msg)


def run(kind: str, out: Path, src: Path) -> Catcher:
    w = ExportWorker(kind, src, out, make_cues())
    c = Catcher()
    w.progress.connect(c.on_progress)
    w.finished.connect(c.on_finished)
    w.failed.connect(c.on_failed)
    w.run()
    return c


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--burn", action="store_true", help="也跑硬字幕烧录（会重编码）")
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="gamesub-exp-smoke-") as tmp:
        tmpdir = Path(tmp)
        c = run("srt", tmpdir / "a.srt", SRC)
        assert not c.errors, c.errors
        data = (tmpdir / "a.srt").read_bytes()
        assert data.startswith(b"\xef\xbb\xbf"), "SRT 缺 BOM"
        text = data.decode("utf-8")
        assert validate_srt(text) == []
        assert len(parse_srt(text)) == 2
        print("SRT OK:", c.msgs[-1])

        c = run("remux", tmpdir / "soft.mp4", SRC)
        assert not c.errors, c.errors
        streams = probe_subtitle_streams(tmpdir / "soft.mp4")
        assert streams, "封装后没有字幕轨"
        print("封装 OK:", c.msgs[-1], streams[0].get("codec_name"))

        if args.burn:
            c = run("burn", tmpdir / "burned.mp4", SRC)
            assert not c.errors, c.errors
            assert (tmpdir / "burned.mp4").stat().st_size > 100_000
            print("硬字幕 OK:", c.msgs[-1], f"进度点 {len(c.pcts)} 个")

    print("RESULT OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
