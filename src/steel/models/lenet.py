# -*- coding: utf-8 -*-
# 文件: src/steel/models/lenet.py
# 作用: LeNet-5 (1998) — 最早的经典卷积网络。结构课上讲过（这里用 ReLU + 最大池化的现代写法）。
#       它原本为 32x32 的小图设计，所以注册时声明 input_size=64；数据会把 200x200 缩到 64x64。
#       这就是“模型声明需求，数据照办”。

# 导入 torch 的神经网络模块，用来搭建卷积、池化、全连接层
import torch.nn as nn

# 导入我们自己写的注册装饰器，用来把这个模型登记进 MODEL_REGISTRY
from steel.models.registry import register_model


# 使用装饰器注册模型：名字 lenet5，灰度图 1 通道，输入尺寸 64，归一化用数据集均值方差，
# 推荐学习率 1e-3，推荐批次大小 64
@register_model("lenet5", in_channels=1, input_size=64, norm="dataset", lr=1e-3, batch_size=64)
def build_lenet5(num_classes: int = 6) -> nn.Module:
    """LeNet-5（现代写法）：两层 5×5 卷积 + 2×2 最大池化，自适应池化到 5×5 后接三层全连接。"""
    # 卷积层：输入通道 1，输出 6 个卷积核，卷积核大小 5×5；接着激活 ReLU，然后 2×2 最大池化
    # 5×5 卷积核会把 64x64 的输入图像变成 60x60（因为没有 padding），
    # 然后 2x2 最大池化会把 60x60 变成 30x30
    return nn.Sequential(
        nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # 第二层卷积：输入通道 6，输出 16 个卷积核，5×5 卷积；ReLU 激活，2×2 池化
        nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # 自适应平均池化：不管前面特征图尺寸是多少，强制输出到 5×5，适配原版结构
        nn.AdaptiveAvgPool2d((5, 5)),

        # 展平：把多维特征拉成一维向量，送入全连接
        nn.Flatten(),

        # 第一个全连接：16*5*5=400 个特征 -> 映射到 120，ReLU 激活
        nn.Linear(in_features=16 * 5 * 5, out_features=120),
        nn.ReLU(),

        # 第二个全连接：120 -> 84，ReLU 激活
        nn.Linear(in_features=120, out_features=84),
        nn.ReLU(),

        # 最后一层全连接：输出到分类数量
        nn.Linear(in_features=84, out_features=num_classes),
    )


if __name__ == "__main__":
    # 自检：.\scripts\py.cmd src\steel\models\lenet.py
    # （直接给文件路径；用 -m steel.models.lenet 也能跑，但会因为包已被 import 过而多一条 runpy 警告）
    # 用 1 张 1×64×64 的假图走一遍前向，确认输出是 [1, 6]，并打印参数量。
    import torch

    from steel.models.registry import build_model, get_model_info

    model = build_model("lenet5", 6).eval()
    x = torch.zeros(1, 1, 64, 64)
    with torch.no_grad():
        y = model(x)
    n_params = sum(p.numel() for p in model.parameters())
    info = get_model_info("lenet5")
    print(f"模型     : {info.name} —— {info.description}")
    print(f"声明需求 : in_channels={info.in_channels} input_size={info.input_size} "
          f"mean_std={info.mean_std} lr={info.lr} batch_size={info.batch_size}")
    print(f"输入     : {tuple(x.shape)}")
    print(f"输出     : {tuple(y.shape)}")
    print(f"参数量   : {n_params:,}")