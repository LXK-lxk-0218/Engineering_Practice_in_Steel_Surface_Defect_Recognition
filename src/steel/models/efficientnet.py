# -*- coding: utf-8 -*-
# 文件：src/steel/models/efficientnet.py
# 作用：EfficientNet-B0（2019）。用“复合缩放”同时放大深度/宽度/分辨率，精度高、参数少：
#       换成 6 类后约 4.0M 参数，是同等精度里最省的一个。
#
# 分类头是 model.classifier（一个 Sequential），最后一层是 Linear，换掉它。

import torch.nn as nn

from steel.models._torchvision import check_freeze, freeze_all, load_torchvision
from steel.models.registry import register_model


@register_model("efficientnet_b0", in_channels=3, input_size=224, norm="imagenet",
                lr=1e-4, batch_size=32)
def build_efficientnet_b0(num_classes: int = 6, pretrained: bool = True,
                         freeze: bool = False) -> nn.Module:
    """EfficientNet-B0：5.3M 参数，精度与参数量的性价比最高"""
    # 冻结了随机初始化的主干？写警告提醒
    check_freeze("efficientnet_b0", pretrained, freeze)
    model = load_torchvision("efficientnet_b0", pretrained)
    if freeze:
        # 先冻结，再换输出层：新层默认要训练
        freeze_all(model)
    # classifier[-1]：分类头的最后一层；in_features 从旧层读出来（1280），不要写死
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model