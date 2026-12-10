# -*- coding: utf-8 -*-
# 文件: src/steel/models/alexnet.py
# 作用: AlexNet (2012)。直接用 torchvision 的实现，换掉最后一层输出。
#
# 所有 ImageNet 预训练网络的注册都长这样:
#   in_channels=3, input_size=224, norm="imagenet" — 预训练时就是这样的输入，照着给才能用好权重
#   lr=1e-4                                        — 在预训练权重上微调，学习率要小
#   可选参数 pretrained (要不要预训练权重)、freeze (是否冻结主干，只训练输出层)
#
# 换输出层：AlexNet 的分类头是 model.classifier (一串层)，最后一个是 Linear(4096 -> 1000)。

import torch.nn as nn
from steel.models._torchvision import check_freeze, freeze_all, load_torchvision
from steel.models.registry import register_model

@register_model(
    "alexnet", 
    in_channels=3, 
    input_size=224, 
    norm="imagenet", 
    lr=1e-4, 
    batch_size=32
)
def build_alexnet(num_classes: int = 6, pretrained: bool = True, freeze: bool = False):
    """AlexNet：57M 参数，torchvision 实现，换掉 4096→1000 的分类头"""
    # 冻结了随机初始化的主干？写警告提醒（修正：名称统一为 alexnet）
    check_freeze("alexnet", pretrained, freeze)
    
    # 取网络（可选加载 ImageNet 权重，失败会降级）
    model = load_torchvision("alexnet", pretrained)

    if freeze:
        # 先冻结，再换输出层：新层默认要训练
        freeze_all(model)

    # classifier[-1]: 分类头的最后一层；in_features 从旧层读出来 (4096)，不要写死
    # 这是一句非常漂亮且健壮的写法
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    
    return model