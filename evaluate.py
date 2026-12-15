# -*- coding: utf-8 -*-
# 文件：evaluate.py（项目根目录，入口脚本）
# 作用：拿一个模型包 best.pt，在“测试集”上评估。指标怎么算课上讲过，这里的重点是：
#       只认 best.pt —— 模型名、通道数、均值方差全从里面读，不需要告诉它“这是哪个模型”。
#
# 用法：
#   .\scripts\py.cmd evaluate.py                                     # 默认评估最近一次训练的 best.pt
#   .\scripts\py.cmd evaluate.py --ckpt runs/train/<名字>/best.pt    # 指定某一个
#
# 产物（runs/eval/<本次名字>/）：
#   report.txt           sklearn 的分类报告（每类精确率、召回率、F1）
#   per_class.csv        同上，表格版
#   confusion_matrix.png 混淆矩阵
#   predictions.csv      每张测试图：路径、真实类别、预测类别、概率、对没对
#   summary.json         总结：测试准确率、macro-F1、推理速度……（以后做多模型对比时读的就是它）

# 导入相关的依赖库
import argparse
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from steel.common.paths import rel
from steel.common.perf import format_seconds
from steel.common.recorder import save_json
from steel.common.run_dir import start_run
from steel.data.dataset import NEUDataset, build_transforms, load_split, load_stats
from steel.data.neu import CLASS_ZH
from steel.engine.checkpoint import find_latest_checkpoint, model_from_checkpoint, read_checkpoint
from steel.engine.env import describe_device, pick_device
from steel.engine.loops import predict_all
from steel.engine.plots import plot_confusion


def main() -> None:
    # ---------------- 1. 读参数 ----------------
    parser = argparse.ArgumentParser(description="在测试集上评估一个模型包")
    parser.add_argument("--ckpt", default=None, help="best.pt 的路径；不写就用最近一次训练的")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    # ---------------- 2. 开始一次运行 ----------------
    # 先读模型包，拿到模型名，才能给这次运行起名字
    ckpt_path = Path(args.ckpt) if args.ckpt else find_latest_checkpoint()
    ckpt = read_checkpoint(ckpt_path)
    run, logger = start_run("eval", model=ckpt["model_name"])

    # ---------------- 3. 调用零件 ----------------
    try:
        device = pick_device(args.device)
        logger.info(f"设备: {describe_device(device)}")

        # 按模型名查注册表建网络、装权重
        model = model_from_checkpoint(ckpt, device)
        # 类别表也从模型包里来，保证顺序和训练时一样
        classes = ckpt["classes"]

        # 防呆：训练之后重新 prepare 过（换了种子），测试集可能混进了训练用过的图。
        # 比较“划分指纹”：模型包里记着训练时那份划分的指纹，和现在的对一下。
        split_now = load_stats().get("split_id")
        split_then = ckpt.get("meta", {}).get("split_id")
        if split_now != split_then:
            logger.warning(f"划分指纹不一致（训练时 {split_then}，现在 {split_now}）："
                           "训练后重新划分过数据？这时的测试结果不可信，请用同一份划分重新训练。")

        # 测试集：处理步骤用模型包里存的参数，保证和训练时一致
        pre = ckpt["preprocess"]
        test_ds = NEUDataset(load_split("test"), build_transforms(pre, train=False),
                             pre["in_channels"])
        loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

        # 推理并计时：顺便得到“每秒能处理多少张”
        t0 = time.perf_counter()
        y_true, y_pred, probs = predict_all(model, loader, device)
        seconds = time.perf_counter() - t0
        n = len(y_true)
        logger.info(f"测试集 {n} 张，推理耗时 {format_seconds(seconds)}，"
                    f"{n / seconds:.1f} 张/秒（含读图和预处理）")

        # --- 指标 ---
        # 预测对的比例
        acc = float((y_true == y_pred).mean())
        macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
        # labels=range(…)：即使某一类一张都没预测出来，报告里也保留这一行
        # zero_division=0：某类一张都没预测时，精确率记 0，而不是弹出警告
        report = classification_report(y_true, y_pred, labels=range(len(classes)),
                                       target_names=classes, digits=4, zero_division=0)
        run.file("report.txt").write_text(report, encoding="utf-8")
        logger.info(f"分类报告：\n{report}")

        # 同一份报告再要一次“字典版”（output_dict=True），方便存成表格
        per_class = classification_report(y_true, y_pred, labels=range(len(classes)),
                                          target_names=classes, output_dict=True,
                                          zero_division=0)
        # **per_class[c]：把这一类的 precision、recall、f1-score、support 展开放进这一行
        rows = [{"class": c, "zh": CLASS_ZH.get(c, c), **per_class[c]} for c in classes]
        pd.DataFrame(rows).to_csv(run.file("per_class.csv"), index=False, encoding="utf-8-sig")

        cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
        plot_confusion(cm, classes, run.file("confusion_matrix.png"))

        # ---------- 每张图的结果：方便回头看错在哪 ----------
        pred_df = pd.DataFrame({
            "path": test_ds.paths,               # 和 y_true 一一对应（DataLoader 没打乱）
            "true": [classes[i] for i in y_true],  # 编号 → 类别代码
            "pred": [classes[i] for i in y_pred],
            "prob": probs.max(axis=1).round(4),  # 预测类别的概率（每行最大的那个）
            "correct": y_true == y_pred,
        })
        pred_df.to_csv(run.file("predictions.csv"), index=False, encoding="utf-8-sig")
        wrong = pred_df[~pred_df["correct"]]     # ~ 是“取反”：挑出预测错的行
        logger.info(f"错了 {len(wrong)} 张，明细见 predictions.csv（correct=False 的行）")

        # ---------- 总结：以后 compare.py 读的就是它 ----------
        meta = ckpt.get("meta", {})  # 训练时记下的来历
        summary = {
            "model": ckpt["model_name"],
            "checkpoint": rel(ckpt_path),
            "train_run": meta.get("train_run"),
            "n_params": meta.get("n_params"),
            "best_epoch": meta.get("epoch"),
            "val_acc": round(meta.get("val_acc", 0.0), 5),
            "test_acc": round(acc, 5),
            "test_macro_f1": round(macro_f1, 5),
            "images_per_s": round(n / seconds, 1),
            "device": device,
        }
        save_json(run.file("summary.json"), summary)
        logger.info(f"测试准确率 {acc:.4f} | macro-F1 {macro_f1:.4f}")
    except Exception:
        logger.exception("评估失败")   # 完整的报错堆栈写进日志文件
        raise                          # 再照常往外抛，终端里也能看到


if __name__ == "__main__":
    main()