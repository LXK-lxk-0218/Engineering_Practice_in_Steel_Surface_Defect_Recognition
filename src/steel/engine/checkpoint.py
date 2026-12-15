# -*- coding: utf-8 -*-
# 文件：src/steel/engine/checkpoint.py
# 作用：模型包 best.pt —— 训练和推理之间唯一的约定。
#
# 课上的 best.pt 只存了 state_dict（权重）。拿给别人用时，对方还得问你：
#   “这是哪个模型？几个类？类别顺序？输入多大、几通道？用哪套均值方差？”
# 少一样都没法正确推理。所以现在把这些全部一起存进去：
#
#   {
#     "format": 2,                          # 格式版本号：以后改格式时用来区分新旧文件
#     "model_name": "vgg16",                # 注册名 → 推理时去花名册里重建同一个网络
#     "model_options": {"freeze": true},    # 建模时用的可选参数（pretrained 推理时会自动关掉）
#     "classes": ["Cr", …],                 # 类别表，顺序就是编号
#     "preprocess": {"in_channels": 3, "image_size": 224, "mean": […], "std": […], …},
#     "meta": {"epoch", "val_acc", "train_run", "split_id", …},   # 来历：哪次训练、用的哪份划分
#     "state_dict": {...}                   # 权重
#   }

import logging
import re
from pathlib import Path

import torch

from steel.common.paths import RUNS_DIR, rel
from steel.models import build_model

logger = logging.getLogger(__name__)

CKPT_FORMAT = 2
CKPT_NAME = "best.pt"

# 运行名里的时间编号，例如 train-20261214-175120-neu-cls-simple_cnn 中的 20261214-175120
# （本项目 naming.run_stem 用中划线连接，所以不能像讲义注释那样用 split("_")）
_RUN_ID_RE = re.compile(r"(\d{8}-\d{6}(?:-\d+)?)")


# 保存检查点
# 把所有需要的信息打包成字典，用 torch.save 写入文件
def save_checkpoint(path: Path, model, *, model_name: str, model_options: dict,
                    classes: list[str], preprocess: dict, meta: dict) -> Path:
    """保存一个自描述的模型包（权重 + 说明书）。"""
    # torch.save 可以存任意的“字典套列表套张量”，读回来还是同样的结构
    torch.save({
        "format": CKPT_FORMAT,
        "model_name": model_name,
        "model_options": dict(model_options),        # dict(…)：复制一份，免得以后调用方改了原字典影响这里
        "classes": list(classes),
        "preprocess": dict(preprocess),
        "meta": meta,
        # 存成 CPU 张量：在显卡上训练的模型，没有显卡的电脑也能直接读
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }, path)
    return path


# 读取检查点原始字典
def read_checkpoint(path: Path) -> dict:
    """只读文件内容（还不建网络）。先读出模型名，入口脚本才能给日志和产物目录起名。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"模型文件不存在: {path}")
    # weights_only=True：只读数据，不执行文件里的任何代码（来路不明的 .pt 也安全）
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != CKPT_FORMAT:
        raise ValueError(f"{path} 不是本项目当前格式的模型包（format={ckpt.get('format')!r}），"
                         f"请用现在的 train.py 重新训练")
    ckpt["path"] = str(path)                        # 顺手记下它是从哪个文件读的，写日志用
    return ckpt


# 从检查点重建完整模型
def model_from_checkpoint(ckpt: dict, device: str):
    """按模型名去注册表重建网络 → 装上权重 → 切到评估模式。"""
    model = build_model(ckpt['model_name'], len(ckpt['classes']), for_inference=True,
                        **ckpt.get('model_options', {}))
    # 装上训练好的权重；结构对不上会直接报错
    model.load_state_dict(ckpt['state_dict'])
    model.to(device).eval()
    # .get(…, {})：老文件没有 meta 也不报错
    meta = ckpt.get("meta", {})
    logger.info(f"已加载模型 {ckpt['model_name']}（来自 {rel(Path(ckpt['path']))}，"
                f"训练第 {meta.get('epoch')} 轮，验证准确率 {meta.get('val_acc', 0):.4f}）")
    return model


# 自动找到最新的 best.pt
# 在训练产出目录 runs/train 下搜索所有 best.pt
def find_latest_checkpoint() -> Path:
    """runs/train/ 下最近一次训练的 best.pt。

    按运行目录名里的时间编号排序，而不是按文件修改时间——拷贝项目后修改时间会变。
    """
    # 运行目录名形如 train-20261214-175120-neu-cls-simple_cnn，提取中间的 20261214-175120
    candidates = sorted(
        (RUNS_DIR / "train").glob(f"*/{CKPT_NAME}"),
        key=lambda p: (_RUN_ID_RE.search(p.parent.name).group(1)
                       if _RUN_ID_RE.search(p.parent.name) else p.parent.name),
    )
    if not candidates:
        raise FileNotFoundError("runs/train/ 下还没有训练好的模型，请先运行 py.cmd train.py")
    # 排在最后的就是最新的
    return candidates[-1]