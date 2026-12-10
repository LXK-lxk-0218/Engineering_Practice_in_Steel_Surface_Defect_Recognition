# -*- coding: utf-8 -*-
# 文件：src/steel/models/simple_cnn.py
# 作用：课上第一次写的小网络（new_model.py），原样搬过来，只多了一行 @register_model。
#       网络结构课上讲过，这里只看“怎么注册”。

import torch.nn as nn

from steel.models.registry import register_model


# 报名：名字 simple_cnn；1 通道、200×200（NEU 原图大小）、用本数据集的均值方差
@register_model("simple_cnn", in_channels=1, input_size=200, norm='dataset',
                lr=1e-3, batch_size=32)
def build_simple_cnn(num_classes: int = 6) -> nn.Module:
    """三层卷积的小网络（课上第一版），从零训练"""
    return nn.Sequential(
        # 1→16 通道，200→100
        nn.Conv2d(1, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # 16→32 通道，100→50
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # 32→64 通道，50→25
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # 每个通道取平均 → 64×1×1
        nn.AdaptiveAvgPool2d(1),
        # → 长度 64 的向量
        nn.Flatten(),
        # → 6 个类别的分数
        nn.Linear(64, num_classes),
    )