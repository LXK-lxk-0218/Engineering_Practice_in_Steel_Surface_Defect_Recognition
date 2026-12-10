# -*- coding: utf-8 -*-
# 文件：src/steel/common/run_dir.py
# 作用：开始一次“运行”（训练 / 评估 / 预测……）时要做的三件事，打包成一个函数 start_run：
#       ① 起名字（run_id + run_stem）
#       ② 建产物目录 runs/<阶段>/<名字>/
#       ③ 装日志 logs/<阶段>/<名字>.log
#
# 以后每个入口脚本开头都是这一句：
#       run, logger = start_run("train", model="steelnet")
# 然后所有产物都往 run.file("xxx") 里写，绝不会和上一次运行的文件混在一起、互相覆盖。

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# 三个零件
from steel.common.logger import get_logger
from steel.common.naming import new_run_id, run_stem
from steel.common.paths import LOGGING_DIR, RUNS_DIR, ensure_dirs, rel

# 写进名字里的数据集名
DATASET_NAME = "neu-cls"


@dataclass
class Run:
    # 阶段：train / eval / predict ...
    stage: str
    # 时间编号：20261206-153012
    run_id: str
    # 完整名字：train_20261206-153012_neu-cls_steelnet
    stem: str
    # 产物目录：runs/train/train_20261206-153012_neu-cls_steelnet/
    dir: Path

    def file(self, name: str) -> Path:
        """产物目录里某个文件的完整路径，例如 run.file("best.pt")。"""
        path = self.dir / name
        # name 里带子目录时也能用
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


def start_run(stage: str, model: Optional[str] = None,
              log_level: int = logging.INFO) -> tuple[Run, logging.Logger]:
    """开始一次运行：返回 (run, logger)。只在入口脚本里调用一次。"""
    # data/、runs/、logs/ 不存在就先建好
    ensure_dirs()
    # 当前时间，如 20261206-153012
    run_id = new_run_id()
    # 完整名字，如 train_20261206-153012_neu-cls_vgg16
    stem = run_stem(stage, run_id, DATASET_NAME, model)
    # 产物目录：runs/train/<名字>/
    run_dir = RUNS_DIR / stage / stem
    # 极少数情况：同一秒内启动了两次，名字撞了 → 在编号后面加 -2、-3……
    n = 1
    while run_dir.exists():
        n += 1
        run_id_n = f"{run_id}-{n}"
        stem = run_stem(stage, run_id_n, DATASET_NAME, model)
        run_dir = RUNS_DIR / stage / stem
    if n > 1:
        # 改过名的话，日志文件名也要用同一个 run_id
        run_id = f"{run_id}-{n}"
    # 不写 exist_ok：万一已存在就报错，绝不写进别人的目录
    run_dir.mkdir(parents=True)
    # 日志文件名和产物目录名用同一个 run_id → 完全同名，方便对照
    logger = get_logger(LOGGING_DIR, log_type=stage, model_name=model, run_id=run_id,
                        dataset_name=DATASET_NAME, log_level=log_level)
    logger.info(f"本次运行：{stem}")
    logger.info(f"产物目录：{rel(run_dir)}")
    return Run(stage, run_id, stem, run_dir), logger


if __name__ == '__main__':
    # 自检：在项目根目录执行  .\scripts\py.cmd -m steel.common.run_dir
    # 跑完把 logs/selftest/ 和 runs/selftest/ 并排打开对照：名字应该完全一样。
    run, logger = start_run("selftest", model="demo")
    path = run.file("hello.txt")
    path.write_text("产物就写在这里", encoding="utf-8")
    logger.info(f"写了一个文件：{rel(path)}")