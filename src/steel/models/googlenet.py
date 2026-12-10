# -*- coding: utf-8 -*-
# 文件：src/steel/models/googlenet.py
# 作用：GoogLeNet（2014，Inception v1）。直接用 torchvision 的实现，换掉最后的全连接层。
#
# 注意 aux_logits（辅助分类器）：
#   预训练权重是在 aux_logits=True 下训出来的，所以加载权重时必须保持默认 True，否则权重对不上；
#   随机初始化时把它关掉（aux_logits=False），结构更干净，也不会多出两个用不上的分支。
#   这正是 load_torchvision 的 random_init_kwargs 参数的用途：那些参数只在随机初始化时才生效。

import torch.nn as nn

from steel.models._torchvision import check_freeze, freeze_all, load_torchvision
from steel.models.registry import register_model


@register_model("googlenet", in_channels=3, input_size=224, norm="imagenet",
                lr=1e-4, batch_size=32)
def build_googlenet(num_classes: int = 6, pretrained: bool = True,
                    freeze: bool = False) -> nn.Module:
    """GoogLeNet（Inception v1）：22 层深，参数量只有 VGG 的十分之一"""
    # 冻结了随机初始化的主干？写警告提醒
    check_freeze("googlenet", pretrained, freeze)
    # aux_logits=False、init_weights=False 只在“随机初始化”那条路径上生效
    # （见 _torchvision.load_torchvision）；init_weights=False 是显式选用 torchvision 的快速初始化，
    # 不加这句会收到一条 FutureWarning。真正下载预训练权重时，torchvision 自己仍可能提示一次，无害。
    model = load_torchvision("googlenet", pretrained, aux_logits=False, init_weights=False)
    if freeze:
        # 先冻结，再换输出层：新层默认要训练
        freeze_all(model)
    # GoogLeNet 的分类头是 model.fc；in_features 从旧层读出来（1024），不要写死
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model