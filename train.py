# -*- coding: utf-8 -*-
# 文件：train.py（项目根目录，入口脚本）
# 作用：训练一个已注册的模型。训练循环课上写过，这里多的是“工程化”的部分：
#       每次运行一个目录、日志、每轮指标落盘、分段计时、带说明书的模型包、Ctrl+C 不丢成果，
#       以及为经典大网络准备的几个开关（预训练 / 冻结 / 混合精度 / 提前停止）。
#
# 用法：
#   .\scripts\py.cmd train.py --model simple_cnn                  # 学习率、批大小用模型注册时的推荐值
#   .\scripts\py.cmd train.py --model resnet18 --epochs 10        # 默认加载 ImageNet 预训练权重
#   .\scripts\py.cmd train.py --model vgg16 --freeze --lr 1e-3    # 冻结主干，只训练输出层（CPU 上推荐）
#   .\scripts\py.cmd train.py --model alexnet --no-pretrained      # 从零训练
#   .\scripts\py.cmd train.py --model resnet50 --patience 5        # 验证集连续 5 轮没提升就停
#   .\scripts\py.cmd train.py --help
#
# 产物（runs/train/<本次名字>/）：
#   args.json  metrics.csv  perf.csv  best.pt  curves.png  summary.json

# 依赖库
import argparse
import time

import torch
import torch.nn as nn

from steel.common.paths import rel
from steel.common.perf import StageTimer, Timer, format_seconds, gpu_memory_mb
from steel.common.recorder import CSVRecorder, save_json
from steel.common.run_dir import start_run
from steel.data.dataset import build_loaders, load_stats, make_preprocess
from steel.data.neu import CLASSES, NUM_CLASSES
from steel.engine.checkpoint import save_checkpoint
from steel.engine.env import describe_device, pick_device, set_seed
from steel.engine.loops import evaluate, train_one_epoch
from steel.engine.plots import plot_curves
from steel.models import build_model, get_model_info, list_models


# 解析命令行
def parse_args() -> argparse.Namespace:
    """读命令行参数。返回的 args 用点号取值：args.model、args.epochs……（参数名里的 - 变成 _）"""
    parser = argparse.ArgumentParser(description="训练一个已注册的模型")
    # choices=list_models()：只能填花名册里有的名字，填错了 argparse 直接列出可选项
    parser.add_argument("--model", required=True, choices=list_models(), help="模型注册名")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=None,
                        help="不写就用模型注册时的推荐值")
    parser.add_argument("--lr", type=float, default=None,
                        help="学习率；不写就用模型注册时的推荐值")
    # BooleanOptionalAction：同时生成 --pretrained 和 --no-pretrained；不写 = 用建模函数的默认值
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=None,
                        help="是否加载 ImageNet 预训练权重（只对 torchvision 的网络有效）")
    # store_true：写了 --freeze 就是 True，不写就是 False
    parser.add_argument("--freeze", action="store_true", help="冻结主干，只训练输出层")
    parser.add_argument("--patience", type=int, default=0,
                        help="验证准确率连续多少轮没提升就提前停止；0 = 不提前停")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                        help="混合精度；不写 = 有 NVIDIA 显卡就开")
    parser.add_argument("--workers", type=int, default=0,
                        help="DataLoader 子进程数，Windows 上先用 0")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda / mps")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# 训练主流程，整体分为参数初始化、准备资源、训练循环、收尾归档四大部分
def main() -> None:
    # 入口三段式 ① 读参数
    args = parse_args()
    # 入口三段式 ② 开始一次运行
    run, logger = start_run("train", model=args.model)
    # vars(args)：把参数变成字典，整个写进日志
    logger.info(f"参数：{vars(args)}")
    # 入口三段式 ③ 调用零件
    try:
        # 固定随机种子，结果可复现
        set_seed(args.seed)
        device = pick_device(args.device)
        logger.info(f"设备：{describe_device(device)}")

        # 1. ==== 查注册表：模型要什么输入、推荐什么超参数 ====
        # ModelInfo：输入声明 + 推荐超参数
        info = get_model_info(args.model)
        # 命令行没写（None）就用推荐值
        lr = args.lr or info.lr
        batch_size = args.batch_size or info.batch_size
        # 混合精度只在 NVIDIA 显卡上开：没写 --amp/--no-amp 时有显卡就开；写了 --amp 也要有显卡才开
        amp = (device == "cuda") if args.amp is None else (args.amp and device == "cuda")
        # 建模函数的可选参数：只把命令行里“明确写了的”传进去，没写的用建模函数自己的默认值
        options = {}
        if args.pretrained is not None:
            options["pretrained"] = args.pretrained
        if args.freeze:
            options["freeze"] = True
        logger.info(f"模型: {info.name} —— {info.description}（定义在 {info.module}）")
        logger.info(f"输入 {info.in_channels}×{info.input_size}² | 归一化 {info.norm} | "
                    f"lr {lr:g} | batch {batch_size} | 混合精度 {'开' if amp else '关'} | "
                    f"建模参数 {options or '默认'}")

        # 数据集的均值方差、划分指纹
        stats = load_stats()
        # 按模型的声明生成预处理参数：通道、尺寸、归一化方式——数据听模型的
        pre = make_preprocess(info.in_channels, info.input_size, info.norm, stats)
        loaders = build_loaders(pre, batch_size, args.workers, device)
        # **options：把字典展开成关键字参数，例如 build_model("vgg16", 6, freeze=True)
        model = build_model(args.model, NUM_CLASSES, **options).to(device)
        # 参数总数
        n_params = sum(p.numel() for p in model.parameters())
        # 要训练的参数（冻结的不算）
        trainable = [p for p in model.parameters() if p.requires_grad]
        n_trainable = sum(p.numel() for p in trainable)
        logger.info(f"参数量: {n_params:,}（要训练的 {n_trainable:,}）")

        loss_fn = nn.CrossEntropyLoss()
        # AdamW：Adam + 正确的权重衰减；只把“要训练的”参数交给优化器（冻结的不交）
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)

        # 参数存档：命令行原样的参数 + 实际用的 lr、batch、预处理（三个月后想复现，看这个文件）
        save_json(run.file("args.json"),
                  {**vars(args), "lr_used": lr, "batch_size_used": batch_size,
                   "amp_used": amp, "preprocess": pre})

        # 2. ==== 记录工具 ====
        metrics = CSVRecorder(run.file("metrics.csv"))
        perf_log = CSVRecorder(run.file("perf.csv"))
        # 用 GPU 时传入同步函数，计时才准（见 perf.py 里 StageTimer 的说明）
        perf = StageTimer(sync=torch.cuda.synchronize if device == "cuda" else None)
        best_acc, best_epoch, stale = -1.0, 0, 0   # 最好的验证准确率、第几轮、已经连续几轮没超过它
        n_train = len(loaders["train"].dataset)    # 训练集张数，算“每秒处理多少张”用
        epoch_times, stopped_early = [], False     # 每轮秒数；是否提前停止

        # 3. ==== 训练环境 ====
        # 整个训练过程计时，结束时自动写一条日志
        with Timer("全部训练", logger) as total:
            try:
                # 轮数从 1 数起，日志里更直观
                for epoch in range(1, args.epochs + 1):
                    # 每轮单独统计
                    perf.reset()
                    t0 = time.perf_counter()
                    cur_lr = optimizer.param_groups[0]["lr"]

                    train_loss, train_acc = train_one_epoch(
                        model, loaders['train'], loss_fn, optimizer, device, perf, scaler, amp)
                    with perf.stage("验证"):
                        val_loss, val_acc = evaluate(model, loaders['val'], loss_fn, device)
                    # 每轮结束，学习率按余弦曲线往下走一步
                    scheduler.step()

                    epoch_s = time.perf_counter() - t0
                    epoch_times.append(epoch_s)
                    # 每轮一行，立刻写盘
                    metrics.append({
                        "epoch": epoch, "lr": round(cur_lr, 8),
                        "train_loss": round(train_loss, 5), "train_acc": round(train_acc, 5),
                        "val_loss": round(val_loss, 5), "val_acc": round(val_acc, 5),
                        "epoch_s": round(epoch_s, 2),
                        "samples_per_s": round(n_train / epoch_s, 1),   # 训练速度：每秒处理多少张
                        "gpu_mem_mb": gpu_memory_mb(reset=True),
                    })
                    perf_log.extend([{"epoch": epoch, **row} for row in perf.summary()])

                    # 这一轮存了 best.pt 就在日志末尾加个星号
                    mark = ""
                    if val_acc > best_acc:
                        best_acc, best_epoch, stale = val_acc, epoch, 0
                        save_checkpoint(
                            run.file("best.pt"), model, model_name=args.model, model_options=options,
                            classes=CLASSES, preprocess=pre,
                            meta={"epoch": epoch, "val_acc": val_acc, "val_loss": val_loss,
                                  "train_run": run.stem, "n_params": n_params, "lr": lr,
                                  "split_id": stats.get("split_id")},
                        )
                        mark = "  ★ 保存 best.pt"
                    else:
                        stale += 1

                    logger.info(f"epoch {epoch:3d}/{args.epochs} | lr {cur_lr:.2e} | "
                                f"train {train_loss:.4f} / {train_acc:.4f} | "
                                f"val {val_loss:.4f} / {val_acc:.4f} | "
                                f"{epoch_s:.1f}s{mark}")
                    # 第 1 轮和最后一轮打印分段耗时表
                    if epoch in (1, args.epochs):
                        perf.log_table(logger, f"第{epoch}轮分段耗时")

                    # 提前停止：设了 --patience（不是 0），并且已经连续 patience 轮没进步
                    if args.patience and stale >= args.patience:
                        logger.info(
                            f"提前停止：验证准确率已连续 {stale} 轮没有超过第 "
                            f"{best_epoch} 轮的 {best_acc:.4f}")
                        stopped_early = True
                        # 跳出 for 循环，直接去收尾
                        break
            except KeyboardInterrupt:
                logger.warning(f"手动中断：已完成 {len(epoch_times)} 轮，best.pt 仍可用")

        # 4. 收尾：曲线 + 总结
        if epoch_times:  # 至少跑完了一轮才有曲线可画
            plot_curves(run.file("metrics.csv"), run.file("curves.png"))
        summary = {
            "model": args.model, "model_options": options,
            "n_params": n_params, "n_trainable": n_trainable,
            "device": device, "amp": amp, "lr": lr, "batch_size": batch_size,
            "epochs_done": len(epoch_times), "stopped_early": stopped_early,
            "best_epoch": best_epoch, "best_val_acc": round(best_acc, 5),
            "total_time_s": round(total.seconds, 1),
            # max(…, 1)：一轮都没跑完时避免除以 0
            "mean_epoch_s": round(sum(epoch_times) / max(len(epoch_times), 1), 2),
            "checkpoint": rel(run.file("best.pt")),
        }
        save_json(run.file("summary.json"), summary)
        logger.info(f"最好验证准确率 {best_acc:.4f}（第 {best_epoch} 轮），"
                    f"总耗时 {format_seconds(total.seconds)}")
        logger.info(f"模型包: {rel(run.file('best.pt'))}")
    except Exception:
        logger.exception("训练失败")
        raise


if __name__ == "__main__":
    # Windows 上 workers>0 时，这一行必不可少：子进程会重新导入本文件，
    # 没有这个判断，子进程又会开始训练，无限套娃。
    main()