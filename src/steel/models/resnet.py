# -*- coding: utf-8 -*-
# 文件：src/steel/models/resnet.py
# 作用：ResNet（2015）家族。残差连接让网络能训得很深；这里注册三个常用深度。
#
#   resnet18  18 层，最轻，CPU 上也训得动
#   resnet34  34 层
#   resnet50  50 层，用瓶颈结构（Bottleneck），计算量约 resnet18 的 3 倍
#
# ResNet 的分类头是 model.fc（一个 Linear），换掉它就能输出本数据集的类别数。

import torch.nn as nn

from steel.models._torchvision import check_freeze, freeze_all, load_torchvision
from steel.models.registry import register_model


def _build(arch: str, num_classes: int, pretrained: bool, freeze: bool) -> nn.Module:
    """三个深度共用的步骤：取网络 → （可选）冻结 → 换最后一层 Linear(512/2048 → 类别数)。"""
    check_freeze(arch, pretrained, freeze)
    model = load_torchvision(arch, pretrained)
    if freeze:
        freeze_all(model)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@register_model("resnet18", in_channels=3, input_size=224, norm="imagenet",
                lr=1e-4, batch_size=32)
def build_resnet18(num_classes: int = 6, pretrained: bool = True,
                   freeze: bool = False) -> nn.Module:
    """ResNet-18（2015，残差连接），权重约 45 MB"""
    return _build("resnet18", num_classes, pretrained, freeze)


@register_model("resnet34", in_channels=3, input_size=224, norm="imagenet",
                lr=1e-4, batch_size=32)
def build_resnet34(num_classes: int = 6, pretrained: bool = True,
                   freeze: bool = False) -> nn.Module:
    """ResNet-34（2015），权重约 83 MB"""
    return _build("resnet34", num_classes, pretrained, freeze)


@register_model("resnet50", in_channels=3, input_size=224, norm="imagenet",
                lr=1e-4, batch_size=16)
def build_resnet50(num_classes: int = 6, pretrained: bool = True,
                   freeze: bool = False) -> nn.Module:
    """ResNet-50（2015，瓶颈结构），权重约 98 MB"""
    return _build("resnet50", num_classes, pretrained, freeze)