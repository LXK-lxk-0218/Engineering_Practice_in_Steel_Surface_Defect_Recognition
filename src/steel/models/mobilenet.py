# -*- coding: utf-8 -*-
# 文件：src/steel/models/mobilenet.py
# 作用：MobileNetV3-Small（2019）。深度可分离卷积 + 倒残差 + SE 注意力，专为移动端设计：
#       换成 6 类后约 1.5M 参数、CPU 上很快，是“没显卡也能跑预训练模型”的首选。
#
# 分类头是 model.classifier（一个 Sequential），最后一层是 Linear，换掉它。

import torch.nn as nn

from steel.models._torchvision import check_freeze, freeze_all, load_torchvision
from steel.models.registry import register_model


@register_model("mobilenet_v3_small", in_channels=3, input_size=224, norm="imagenet",
                lr=1e-4, batch_size=32)
def build_mobilenet_v3_small(num_classes: int = 6, pretrained: bool = True,
                             freeze: bool = False) -> nn.Module:
    """MobileNetV3-Small（2019，轻量），权重约 10 MB"""
    # 冻结了随机初始化的主干？写警告提醒
    check_freeze("mobilenet_v3_small", pretrained, freeze)
    model = load_torchvision("mobilenet_v3_small", pretrained)
    if freeze:
        # 先冻结，再换输出层：新层默认要训练
        freeze_all(model)
    # classifier[-1]：分类头的最后一层；in_features 从旧层读出来（1024），不要写死
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model