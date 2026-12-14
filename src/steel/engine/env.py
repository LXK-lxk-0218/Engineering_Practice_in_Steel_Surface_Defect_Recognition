# -*- coding: utf-8 -*-
# 文件：src/steel/engine/env.py
# 作用：两件每次训练都要做、又容易写漏的小事：选设备（显卡 / 苹果芯片 / CPU）、固定随机种子。
#
# 课上写在训练脚本开头的两三行，每个入口都要抄一遍；抄漏了种子，结果就不可复现。
# 放在这里，所有入口调用同一个函数即可。

import logging
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


# 选择设备
def pick_device(name: str = "auto") -> str:
    """auto：有 NVIDIA 显卡用 cuda，苹果 M 系列芯片用 mps，否则 cpu。也可以直接指定。"""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    # getattr(…, None)：老版本 torch 没有 backends.mps，取不到就当没有，不报错
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def describe_device(device: str) -> str:
    """把设备说清楚写进日志：用的是哪块显卡。"""
    if device == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return device


def set_seed(seed: int = 42) -> None:
    """固定 Python / NumPy / PyTorch（含 CUDA）的随机种子，保证结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    logger.info(f"随机种子：{seed}")