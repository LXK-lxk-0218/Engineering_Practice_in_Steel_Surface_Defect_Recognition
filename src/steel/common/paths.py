# -*- coding: utf-8 -*-
# 文件：src/steel/common/paths.py
# 作用：所有路径的唯一来源。项目根目录在哪、数据放哪、日志放哪、运行产物放哪，
#       全项目要用路径都从这里拿；改一处，全项目生效。
#
# 为什么不用相对路径？
#   课上写 "NEU-CLS"、"best.pt" 是相对于“你在哪个目录运行命令”。换个目录运行、
#   在 PyCharm 里右键运行，文件就找不到了；而且路径散落在十几个文件里，
#   想挪一下数据位置得全局搜索替换。
#
# 怎么找到项目根目录？
#   根目录放一个专用标记文件 steel-defect.workspace，从本文件所在文件夹开始往上找，
#   哪一层有它，哪一层就是根——和“在哪运行”“paths.py 在第几层”都无关。

import os
from pathlib import Path

PROJECT_NAME = 'steel-defect'
# 项目根目录的标记文件
ROOT_MARKER = f'{PROJECT_NAME}.workspace'
# 想手动指定根目录时设置的环境变量
ROOT_ENV = "STEEL_ROOT"


def _search_up(start: Path) -> Path | None:
    """从 start 开始（包括它自己）往上找含标记文件的文件夹；找不到返回 None。"""
    start = start.resolve()
    folder = start if start.is_dir() else start.parent
    # parents：从近到远的所有上级文件夹
    for candidate in (folder, *folder.parents):
        if (candidate / ROOT_MARKER).is_file():
            return candidate
    return None


def find_root() -> Path:
    """找项目根目录：环境变量 → 从本文件往上 → 从当前目录往上。"""
    env = os.environ.get(ROOT_ENV)
    if env:
        root = Path(env).expanduser().resolve()
        if not (root / ROOT_MARKER).is_file():
            raise FileNotFoundError(f"环境变量 {ROOT_ENV}={env}，但那里没有 {ROOT_MARKER}")
        return root
    for start in (Path(__file__), Path.cwd()):
        root = _search_up(start)
        if root is not None:
            return root
    raise FileNotFoundError(
        f"找不到项目根目录：从 {Path(__file__).resolve().parent} 和当前目录 {Path.cwd()} "
        f"一直往上都没有 {ROOT_MARKER}。\n"
        f"请确认项目根目录里有这个文件（第 2 章建的），"
        f"或者设置环境变量 {ROOT_ENV} 指向项目根目录。"
    )


ROOT: Path = find_root()

# ---- 数据 ----
DATA_DIR: Path = ROOT / 'data'
# 原始数据：只读，永远不改、不删、不往里写
RAW_DIR: Path = DATA_DIR / 'raw'
# NEU-CLS.rar 解压到这里
NEU_RAW_DIR: Path = RAW_DIR / 'NEU-CLS'
# 划分结果、统计量：随时可以删掉重新生成
PROCESSED_DIR: Path = DATA_DIR / 'processed'

# ---- 运行产物 ----
# 每次训练 / 评估 / 预测各占一个子目录
RUNS_DIR: Path = ROOT / 'runs'
# 日志文件
LOGGING_DIR: Path = ROOT / 'logs'


def ensure_dirs() -> None:
    """把运行时要写入的目录都建好；已经存在就什么也不做。"""
    for d in (RAW_DIR, PROCESSED_DIR, RUNS_DIR, LOGGING_DIR):
        # parents=True：上级目录不存在就一起建；exist_ok=True：已存在不报错
        d.mkdir(parents=True, exist_ok=True)


def rel(path: Path) -> str:
    """把绝对路径变成“相对项目根”的写法，打印和写进 csv 时更短、换电脑也能用。"""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        # 不在项目里面的路径（比如 D:/videos/a.mp4），原样返回
        return str(path)


if __name__ == '__main__':
    # 自检：在项目根目录执行  .\scripts\py.cmd -m steel.common.paths
    ensure_dirs()
    print("项目根目录 :", ROOT, f"（找到了 {ROOT_MARKER}）")
    print("原始数据   :", NEU_RAW_DIR, "（存在）" if NEU_RAW_DIR.is_dir() else "（还不存在）")
    print("划分结果   :", PROCESSED_DIR)
    print("运行产物   :", RUNS_DIR)
    print("日志       :", LOGGING_DIR)