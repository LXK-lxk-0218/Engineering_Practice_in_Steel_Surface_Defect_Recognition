# -*- coding: utf-8 -*-
# 文件：src/steel/models/_torchvision.py
# 作用：几个“用 torchvision 现成网络”的模型文件都要用的小工具。
#       文件名以下划线开头：自动注册时会跳过它（它不是模型，只是工具）。
#
#   load_torchvision(名字, pretrained)  取 torchvision 的网络；要预训练权重时自动下载，
#                                       下载失败不崩溃，降级为随机初始化并写警告
#   freeze_all(model)                   冻结全部参数（只训练之后新换上的输出层）
#   check_freeze(名字, pretrained, freeze)  冻结随机初始化的主干时给一条警告

import logging

import torch.nn as nn
import torchvision.models as tvm

logger = logging.getLogger(__name__)


def load_torchvision(arch: str, pretrained: bool, **random_init_kwargs) -> nn.Module:
    """取 torchvision 里名叫 arch 的网络（如 "vgg16"）。

    pretrained=True ：加载官方推荐的 ImageNet 预训练权重（weights="DEFAULT"）。
                      第一次会下载，之后从本机缓存读（缓存目录：用户目录/.cache/torch/hub/checkpoints）。
    random_init_kwargs：只在“随机初始化”时传给 torchvision 的额外参数（GoogLeNet 需要）。
    """
    # getattr(tvm, "vgg16") 等价于 tvm.vgg16：按名字取出 torchvision 里的建模函数
    build = getattr(tvm, arch)
    if pretrained:
        try:
            model = build(weights="DEFAULT")
            logger.info(f"{arch}:已加载 ImageNet 预训练权重")
            return model
        except Exception as e:
            # 断网、下载中断、磁盘满……都不让训练崩掉
            logger.warning(f"{arch}:预训练权重加载失败，改为随机初始化：{e}")
    return build(weights=None, **random_init_kwargs)


def freeze_all(model: nn.Module) -> None:
    """冻结全部参数：之后新换上的输出层默认 requires_grad=True，所以只有它会被训练。

    注意：BatchNorm 层的“运行均值 / 方差”在 model.train() 时仍会更新，这是常见的简化做法。
    """
    # 遍历网络里的每一组参数（权重、偏置……）
    for p in model.parameters():
        # 不需要梯度 = 反向传播不会更新它
        p.requires_grad = False


def check_freeze(name: str, pretrained: bool, freeze: bool) -> None:
    """冻结一个随机初始化的主干没有意义：写一条警告提醒，但不阻止（用户也许是想做对比实验）。"""
    if freeze and not pretrained:
        logger.warning(f"{name}：冻结了一个随机初始化的主干——它没学过任何东西，"
                       f"只训练输出层效果会很差")