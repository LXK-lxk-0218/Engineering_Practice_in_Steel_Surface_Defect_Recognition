# -*- coding: utf-8 -*-
# 文件：src/steel/models/densenet.py
# 作用：DenseNet（2017）。每一层都直接连到后面所有层，特征复用充分、参数少。
#       torchvision 里 densenet121 最常用：换成 6 类后约 7.0M 参数，比 resnet18 还轻。
#
# DenseNet 的分类头是 model.classifier（一个 Linear），换掉它就能输出本数据集的类别数。

import torch.nn as nn

from steel.models._torchvision import check_freeze, freeze_all, load_torchvision
from steel.models.registry import register_model


@register_model("densenet121", in_channels=3, input_size=224, norm="imagenet",
                lr=1e-4, batch_size=16)
def build_densenet121(num_classes: int = 6, pretrained: bool = True,
                      freeze: bool = False) -> nn.Module:
    """DenseNet-121（2017，密集连接），权重约 31 MB"""
    # 冻结了随机初始化的主干？写警告提醒
    check_freeze("densenet121", pretrained, freeze)
    model = load_torchvision("densenet121", pretrained)
    if freeze:
        # 先冻结，再换输出层：新层默认要训练
        freeze_all(model)
    # 分类头是 model.classifier；in_features 从旧层读出来（1024），不要写死
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model