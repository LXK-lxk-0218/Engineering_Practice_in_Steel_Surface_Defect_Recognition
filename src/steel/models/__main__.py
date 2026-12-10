# -*- coding: utf-8 -*-
# 文件：src/steel/models/__main__.py
# 作用：执行  .\scripts\py.cmd -m steel.models  时运行这里——列出花名册里的全部模型：
#       输入要求、参数量、模型大小、推荐的学习率和批大小，并且每个都真的造一次、喂一批假图，确认能用。
#
#   .\scripts\py.cmd -m steel.models              列表
#   .\scripts\py.cmd -m steel.models --bench      再测一下每个模型在本机 CPU 上推理一张图要多久
#   只看自己写的模型可以加名字：.\scripts\py.cmd -m steel.models lenet5 simple_cnn
import sys
import time
# 处理中文宽度，解决汉字排版对齐问题
import unicodedata

import torch

# 从我们的包导入：构建模型、获取模型信息、获取全部模型名称
from steel.models import build_model, get_model_info, list_models

# sys.argv：命令行参数列表，sys.argv[0] 是程序名，后面是用户写的参数
# 判断是否带 --bench 参数，带了就开启推理测速
bench = '--bench' in sys.argv
# 过滤参数：不以 -- 开头的是指定模型名；没有指定就取全部已注册模型
names = [a for a in sys.argv[1:] if not a.startswith("--")] or list_models()


def cell(text: str, width: int, right: bool = False) -> str:
    """按屏幕宽度补空格（汉字占 2 格），中文表头才能和下面的数字对齐。"""
    # 计算文本占用宽度，中文字符按 2 个位置计算
    text_len = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    # 计算需要补的空格数量
    pad = " " * max(width - text_len, 0)
    # 右对齐就空格放前面，左对齐空格放后面
    return pad + text if right else text + pad


# 打印总数量提示，说明不会下载预训练权重
print(f"已注册 {len(list_models())} 个模型（为了快，这里不下载预训练权重）：\n")
# 拼接表头：名字、输入规格、归一化方式、参数量、模型大小、推荐 lr、batch
header = ("  " + cell("名字", 20) + cell("输入", 12) + cell("归一化", 10)
          + cell("参数量", 14, True) + cell("大小", 10, True)
          + cell("推荐 lr", 10, True) + cell("batch", 7, True))
# 如果开启 bench 测速，表头追加一列 CPU 单张耗时
if bench:
    header += cell("CPU 每张", 12, True)
# 输出表头 + 说明列标题
print(header + "   说明")

# 循环遍历每一个要检查的模型
for name in names:
    # 从注册表取出该模型的登记信息
    info = get_model_info(name)
    # for_inference=True：不加载预训练权重；eval() 切换到评估模式
    model = build_model(name, num_classes=6, for_inference=True).eval()
    # 统计所有参数总数量
    n_params = sum(p.numel() for p in model.parameters())
    # 估算模型大小：float32 每个参数占 4 字节，换算成 MB
    size_mb = n_params * 4 / 1024 ** 2
    # 根据模型登记的通道、尺寸，构造 2 张全黑测试图片：shape [batch, channel, H, W]
    x = torch.zeros(2, info.in_channels, info.input_size, info.input_size)
    # 关闭梯度计算，只做前向推理，节省资源
    with torch.no_grad():
        out = model(x)
    # 断言校验输出形状，保证模型输出是 [2, 6]，不对直接报错
    assert tuple(out.shape) == (2, 6), f"{name} 输出形状不对: {tuple(out.shape)}"
    # 拼接输入规格字符串，例如 "1×64²"
    spec = f"{info.in_channels}×{info.input_size}²"
    # 组装一行基础信息
    line = (f"  {name:<20}{spec:<12}{info.norm:<10}{n_params:>14,}{size_mb:>8.1f}MB"
            f"{info.lr:>10.0e}{info.batch_size:>7}")
    # 如果开启测速
    if bench:
        one = x[:1]                                    # 只取一张图片测试推理速度
        with torch.no_grad():
            model(one)                                 # 先跑一次预热，消除第一次加载慢的影响
            t0 = time.perf_counter()
            for _ in range(5):                         # 连续跑 5 次，取平均，结果更稳定
                model(one)
        # 计算平均耗时，转为毫秒
        avg_ms = (time.perf_counter() - t0) / 5 * 1000
        line += f"{avg_ms:>10.1f}ms"
    # 打印该行，追加模型描述
    print(line + f"   {info.description}")
    del model                                          # 主动释放模型对象，释放内存，防止大模型占内存