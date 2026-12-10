# -*- coding: utf-8 -*-
# 文件：src/steel/models/vgg.py
# 作用：VGG（2014）家族。一个文件 = 一种网络结构；同一结构的几个变体（11 层、16 层、带不带 BN）
#       在同一个文件里分别注册，各自一个名字。
#
#   vgg11_bn  11 层 + BatchNorm
#   vgg16     16 层，原版（没有 BN）
#   vgg16_bn  16 层 + BatchNorm
#
# VGG 很“重”：参数一亿三千万，权重文件 500 多 MB，计算量是 AlexNet 的 20 倍。
# 所以推荐 batch_size=16；CPU 上建议加 --freeze 只训练输出层。

import torch.nn as nn

from steel.models._torchvision import check_freeze, freeze_all, load_torchvision
from steel.models.registry import register_model


def _build(arch: str, num_classes: int, pretrained: bool, freeze: bool) -> nn.Module:
    """三个变体共用的步骤：取网络 → （可选）冻结 → 换最后一层 Linear(4096 → 类别数)。"""
    check_freeze(arch, pretrained, freeze)
    model = load_torchvision(arch, pretrained)
    if freeze:
        freeze_all(model)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


@register_model("vgg11_bn", in_channels=3, input_size=224, norm="imagenet",
                lr=1e-4, batch_size=16)
def build_vgg11_bn(num_classes: int = 6, pretrained: bool = True,
                   freeze: bool = False) -> nn.Module:
    """VGG11 + BatchNorm：11 层"""
    return _build("vgg11_bn", num_classes, pretrained, freeze)


@register_model("vgg16", in_channels=3, input_size=224, norm="imagenet",
                lr=1e-4, batch_size=16)
def build_vgg16(num_classes: int = 6, pretrained: bool = True,
                freeze: bool = False) -> nn.Module:
    """VGG16：16 层，原版（没有 BN）"""
    return _build("vgg16", num_classes, pretrained, freeze)


@register_model("vgg16_bn", in_channels=3, input_size=224, norm="imagenet",
                lr=1e-4, batch_size=16)
def build_vgg16_bn(num_classes: int = 6, pretrained: bool = True,
                   freeze: bool = False) -> nn.Module:
    """VGG16 + BatchNorm：16 层"""
    return _build("vgg16_bn", num_classes, pretrained, freeze)