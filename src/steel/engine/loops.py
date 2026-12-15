# -*- coding: utf-8 -*-
# 文件：src/steel/engine/loops.py
# 作用：课上的 engine.py（训练一轮、评估、预测），逻辑没变，多了两样东西：
#
#   1. 分段计时：一轮训练的时间都花在哪了？
#        取数据      等 DataLoader 交出下一批（读图 + 数据增强）
#        搬到设备    .to(device)
#        前向        model(x) + 算损失
#        反向+更新   backward + step
#      “取数据”占比高 → 加大 --workers；“前向”“反向”占大头 → 计算是瓶颈。
#
#   2. 混合精度（AMP，只在 NVIDIA 显卡上开）：前向用 float16 算，速度快、显存省，
#      VGG 这种大网络在显卡上能快将近一倍。GradScaler 负责防止 float16 的梯度太小变成 0。
#      amp=False 时 autocast 和 GradScaler 什么都不做，所以 CPU 上走的是同一份代码。

import time

import numpy as np
import torch

from steel.common.perf import StageTimer          # 第 4 章的分段计时器


def train_one_epoch(model, loader, loss_fn, optimizer, device, perf: StageTimer,
                    scaler=None, amp: bool = False):
    """训练一轮，返回 (平均损失, 准确率)。各段耗时累加进 perf。"""
    model.train()                                              # 训练模式：Dropout 生效、BN 更新统计量
    if scaler is None:                                         # 没传就造一个“什么都不做”的
        scaler = torch.amp.GradScaler("cuda", enabled=False)
    # autocast 要知道设备类型；"cuda:0" 这种写法也算 cuda
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    total_loss, correct, n = 0.0, 0, 0                         # 累计：损失总和、答对张数、总张数
    batches = iter(loader)                                     # 手动拿迭代器，下面用 next() 一批一批取
    while True:
        # “等下一批”没法用 with 包住 for 循环头，所以手动掐表
        t0 = time.perf_counter()
        batch = next(batches, None)                            # 取完了返回 None
        if batch is None:
            break
        perf.add("取数据", time.perf_counter() - t0)

        x, y = batch                                           # x：一批图片张量；y：这一批的标签
        with perf.stage("搬到设备"):
            # non_blocking=True：配合 pin_memory，数据拷到显卡时 CPU 不用干等（CPU 上无影响）
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with perf.stage("前向"):
            # autocast：在这个 with 里，能用 float16 算的运算自动用 float16
            # （amp=False 时什么都不做）
            with torch.autocast(device_type=device_type, enabled=amp):
                logits = model(x)
                loss = loss_fn(logits, y)
        with perf.stage("反向+更新"):
            optimizer.zero_grad(set_to_none=True)              # 清掉上一批的梯度；set_to_none 比填 0 更快
            scaler.scale(loss).backward()                      # amp 关闭时 scale() 原样返回 loss
            scaler.step(optimizer)                             # 等价于 optimizer.step()
            scaler.update()
        # loss 是这一批的“平均”损失，乘以张数变回总和，最后再除以总张数，得到整轮的平均
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()        # argmax(1)：每行最大值的位置 = 预测的类别
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()          # 装饰器：整个函数里不记录梯度，省内存、更快（评估不需要反向传播）
def evaluate(model, loader, loss_fn, device):
    """在验证集 / 测试集上算 (平均损失, 准确率)，不更新参数。"""
    model.eval()                                           # 评估模式：Dropout 关闭、BN 用训练时攒下的统计量
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += loss_fn(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def predict_all(model, loader, device):
    """跑一遍数据，返回 numpy 数组：(真实标签, 预测标签, 每类概率)。"""
    model.eval()
    ys, probs = [], []                                    # 先按批收集，最后拼起来
    for x, y in loader:
        logits = model(x.to(device))
        # softmax：把输出变成“每类的概率”（每行加起来等于 1）；.float() 保证是 float32；.cpu() 搬回内存
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
        ys.append(y)
    probs = torch.cat(probs).numpy()                      # 所有批拼成一个 (张数, 类别数) 的数组
    y_true = torch.cat(ys).numpy()
    y_pred = np.argmax(probs, axis=1)                     # 每行概率最大的那一类就是预测
    return y_true, y_pred, probs