# -*- coding: utf-8 -*-
# 文件：src/steel/engine/plots.py
# 作用：读 metrics.csv 画训练曲线、画混淆矩阵，存成 png。
#       图上的字一律用英文：matplotlib 默认字体不带中文，写中文会变成方框。

import matplotlib
matplotlib.use("Agg")       # 只存图不弹窗，服务器、没有屏幕的环境也能用；必须在 import pyplot 之前设置
import matplotlib.pyplot as plt  # noqa: E402   （noqa：告诉代码检查工具“这行 import 不在文件开头是故意的”）
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def plot_curves(metrics_csv, out_png) -> None:
    """两张小图并排：左边损失、右边准确率；训练集和验证集各一条线。"""
    df = pd.read_csv(metrics_csv, encoding="utf-8-sig")   # metrics.csv 是 CSVRecorder 用 utf-8-sig 写的
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))       # 1 行 2 列，整张图 10×4 英寸
    axes[0].plot(df["epoch"], df["train_loss"], label="train")
    axes[0].plot(df["epoch"], df["val_loss"], label="val")
    axes[0].set_title("loss")
    axes[1].plot(df["epoch"], df["train_acc"], label="train")
    axes[1].plot(df["epoch"], df["val_acc"], label="val")
    axes[1].set_title("accuracy")
    for ax in axes:                         # 两张小图共用的设置
        ax.set_xlabel("epoch")
        ax.legend()                         # 显示图例（train / val）
        ax.grid(alpha=0.3)                  # 浅色网格线，方便读数
    fig.tight_layout()                      # 自动调整间距，标题和坐标轴不互相遮挡
    fig.savefig(out_png, dpi=120)
    plt.close(fig)          # 关掉，不然画多了会占内存


def plot_confusion(cm: np.ndarray, classes: list[str], out_png) -> None:
    """混淆矩阵热力图：行是真实类别，列是预测类别，格子里写数量。"""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues")                       # 数量越大颜色越深
    ax.set_xticks(range(len(classes)), classes)       # 横轴刻度写类别名
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(len(classes)):                     # 在每个格子中间写上数字
        for j in range(len(classes)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    # 深色格子写白字，浅色格子写黑字，保证看得清
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)