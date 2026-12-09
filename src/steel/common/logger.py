# -*- coding: utf-8 -*-
# 文件：src/steel/common/logger.py
# 作用：日志系统。一条日志同时去两个地方：
#       ① 控制台：彩色、紧凑，给人边跑边看；
#       ② 日志文件：完整格式（含模块名、文件名、行号），跑完以后查问题用。
#
# 为什么不用 print？
#   print 只在屏幕上闪一下，关掉窗口就没了；也看不出是哪个文件、哪一行打印的；
#   想“只看警告和错误”也做不到。logging 这三件事都能做。
#
# 用法只有两条规矩（记住它们就够了）：
#   1. 程序入口（直接运行的脚本，比如后面会写的 prepare_data.py、train.py）调用一次 get_logger(...)，
#      它负责“装 handler”——决定日志往哪儿写、长什么样；
#   2. 项目里其他模块一律写  logger = logging.getLogger(__name__)  然后直接 logger.info(...)，
#      只管“发声”，不装 handler。
#
#   为什么第 2 条能生效？因为 logger 的名字是分层的：
#   比如后面的 src/steel/common/perf.py，它的 __name__ == "steel.common.perf"，
#   是 "steel" 的子孙；子孙发出的日志会一层层往上传，
#   最后由 "steel" 身上装的 handler 统一输出。

import logging
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from colorlog import ColoredFormatter          # 第三方库：让控制台日志带颜色

from steel.common.naming import run_stem, safe_part

# 整个项目的“根 logger”名字 = 包名。所有 getLogger(__name__) 都是它的子孙。
ROOT_LOGGER_NAME: str = "steel"


def get_logger(
        base_path: Path,
        log_type: str = "general",
        model_name: Optional[str] = None,
        temp_log: bool = False,
        encoding: str = "utf-8",
        log_level: int = logging.INFO,
        logger_name: str = ROOT_LOGGER_NAME,
        run_id: Optional[str] = None,
        dataset_name: Optional[str] = None,
) -> logging.Logger:
    """在根 logger 上装好“文件 + 控制台”两个 handler，并返回它。

    参数：
        base_path    : 日志根目录，一般传 paths.LOGGING_DIR
        log_type     : 阶段名，同时是子目录名：train / eval / predict / prepare ...
        model_name   : 模型名，写进文件名，方便区分
        temp_log     : True 表示临时调试，文件名以 temp 开头，方便以后批量删
        encoding     : 日志文件编码，固定 utf-8，中文不乱码
        log_level    : 记录的最低级别，默认 INFO（DEBUG 不显示）
        logger_name  : 要装 handler 的 logger 名，默认就是项目根 logger
        run_id       : 运行编号；给了就用 run_stem 命名，和 runs/ 下的产物目录同名
        dataset_name : 数据集名，写进文件名
    """
    logger = logging.getLogger(logger_name)
    # 已经装过 handler（同一个进程里第二次调用，比如一个脚本里连续训练几个模型）：
    # 先把旧的拆掉、关掉，再按这次的参数重新装。
    #   - 不拆直接装：每条日志会打印两遍；
    #   - 拆了不装、直接返回旧的：第二次运行的日志会写进第一次运行的文件里。
    for old_handler in list(logger.handlers):
        logger.removeHandler(old_handler)
        old_handler.close()
    logger.setLevel(log_level)
    # 不再往 Python 最顶层的 root logger 传，避免某些库也装了 handler 时重复打印
    logger.propagate = False

    # ============================================================
    # 1. 日志目录：logs/<log_type>/
    # ============================================================
    log_dir: Path = base_path / log_type
    log_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # 2. 日志文件名
    # ============================================================
    if run_id:
        # 有运行编号：train_20261206-153012_neu-cls_steelnet.log
        stem = run_stem(
            stage=("temp" if temp_log else log_type),
            run_id=run_id,
            dataset=dataset_name,
            model=model_name,
        )
        log_file = log_dir / f"{stem}.log"
    else:
        # 没有运行编号（比如模块自测）：用“到毫秒”的时间戳，保证不重名
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:19]   # 20261206-153012-123
        prefix = "temp" if temp_log else log_type.replace("_", "-")
        filename_parts = [prefix, timestamp]
        if model_name:
            safe_model = safe_part(model_name)      # 和 run_stem 用同一套“消毒”规则
            filename_parts.append(safe_model)
        # 注意：这里只加一次 .log
        log_file = log_dir / f"{'_'.join(filename_parts)}.log"

    # ============================================================
    # 3. 文件 Handler：完整格式，含 logger 名、文件名、行号、函数名
    # ============================================================
    # %(name)s 输出 logger 名，比如 "steel.data.prepare"，一眼看出是哪个模块说的话
    file_formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)-8s - "
            "%(filename)s:%(lineno)d - %(funcName)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_file, encoding=encoding)
    file_handler.setLevel(log_level)
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # ============================================================
    # 4. 控制台 Handler：彩色 + 紧凑格式
    # ============================================================
    console_formatter = ColoredFormatter(
        "%(log_color)s%(asctime)s%(reset)s "
        "%(log_color)s[%(levelname)-8s]%(reset)s "
        "%(cyan)s%(filename)-18s%(reset)s:"
        "%(blue)s%(lineno)-4d%(reset)s "
        "%(log_color)s│ %(message)s%(reset)s",
        datefmt="%H:%M:%S",
        log_colors={
            "DEBUG": "white",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red,bg_white",
        },
        style="%",
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # ============================================================
    # 5. 开场白：把这次运行的环境写进日志，以后翻日志知道是在什么条件下跑的
    # ============================================================
    logger.info("=" * 60)
    logger.info("日志系统初始化完成")
    logger.info(f"运行环境: {platform.system()} {platform.release()} | Python {platform.python_version()}")
    logger.info(f"阶段类型: {log_type}")
    logger.info(f"日志文件: {log_file}")
    logger.info(f"日志级别: {logging.getLevelName(log_level)}")
    logger.info(f"模型名称: {model_name or '无'}")
    logger.info("=" * 60)
    return logger


if __name__ == "__main__":
    # 自检：在项目根目录执行  .\scripts\py.cmd -m steel.common.logger
    from steel.common.paths import LOGGING_DIR
    # 第一步：入口装 handler（这里是自测，平时由入口脚本来做）
    logger = get_logger(base_path=LOGGING_DIR, log_type="log_test")
    # 第二步：模块里的标准写法——拿一个以 steel. 开头的子 logger，直接发声
    child = logging.getLogger("steel.demo.module")
    child.debug("这是 DEBUG（默认 INFO 级别，看不到）")
    child.info("这是 INFO")
    child.warning("这是 WARNING")
    child.error("这是 ERROR")
    # 第三步：再调用一次 get_logger（模拟“同一个脚本里开始第二次运行”）：
    # 旧 handler 被换掉，开一个新的日志文件；下面这句只打印一次，不会重复。
    get_logger(base_path=LOGGING_DIR, log_type="log_test").info("第二次调用 get_logger：换了新文件，这句也只打印一次")