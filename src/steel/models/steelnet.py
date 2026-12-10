# -*- coding: utf-8 -*-
# 文件：src/steel/models/steelnet.py
# 作用：四块卷积 + BatchNorm + Dropout 的版本。结构课上讲过，这里只看注册。
#       一个模型一个文件：这个文件里的辅助函数 conv_block 只给本模型用，不会和别的模型打架。

import torch.nn as nn

from steel.models.registry import register_model


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """一个卷积块：卷积 → BN → ReLU → 池化（尺寸减半）。

    四个块的结构一样，只是通道数不同，所以写成函数。
    """
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


# 报名通：1 道灰度、200×200 原图、用本数据集的均值方差；推荐 lr 1e-3、batch 32
@register_model("steelnet", in_channels=1, input_size=200, norm='dataset',
                lr=1e-3, batch_size=32)
def build_steelnet(num_classes: int = 6) -> nn.Module:
    """四块卷积 + BN + Dropout，从零训练"""
    return nn.Sequential(
        # 连续 4 个卷积块，尺寸变化：200→100→50→25→12
        # 卷积网络常规做法：越往深层，通道越多。
        # 浅层抓边缘、线条、纹理，少量通道够用；深层要组合复杂特征（缺陷形态、局部模式），需要更多通道
        # 注意：通道太大要考虑显卡
        conv_block(1, 16),
        conv_block(16, 32),
        conv_block(32, 64),
        conv_block(64, 128),
        # 每个通道取平均，变成 128×1×1
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        # 训练时随机丢掉 30%，防过拟合
        nn.Dropout(0.3),
        nn.Linear(128, num_classes),
    )