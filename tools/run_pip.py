"""在 DSH 沙箱下运行 pip 的包装器。

背景：本机沙箱会让 os.mkdir(path, 0o700) 创建出的目录对当前令牌不可访问
（pip / tempfile.mkdtemp 正好用 0o700），导致 "Permission denied"。
这里把 0o700 改成 0o777 再创建，其余行为不变。
"""
import os
import sys

_orig_mkdir = os.mkdir


def _mkdir(path, mode=0o777, *, dir_fd=None):
    if mode == 0o700:
        mode = 0o777
    if dir_fd is not None:
        return _orig_mkdir(path, mode, dir_fd=dir_fd)
    return _orig_mkdir(path, mode)


os.mkdir = _mkdir

from pip._internal.cli.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
