# -*- coding: utf-8 -*-
# 文件：src/steel/common/naming.py
# 作用：给“每一次运行”起名字。日志文件、产物目录用同一个名字，一眼就能对上。
#
#   run_id   = 20261206-153012                     （启动的时间，精确到秒）
#   run_stem = train_20261206-153012_neu-cls_steelnet
#              阶段   时间            数据集    模型
#
#   日志：logs/train/train_20261206-153012_neu-cls_steelnet.log
#   产物：runs/train/train_20261206-153012_neu-cls_steelnet/
#   ——名字完全一样，出了问题按名字就能找到这次运行的全部东西。

from datetime import datetime
from typing import Optional


def new_run_id() -> str:
    """用当前时间生成运行编号，例如 '20261206-153012'。"""
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def safe_part(text: str) -> str:
    """文件名里只留字母、数字、下划线、中划线；空格、斜杠、冒号等换成中划线。

    例：'resnet18 v2' → 'resnet18-v2'；'a/b' → 'a-b'；'vgg16_bn' 不变（下划线原样保留）。
    这样拼出来的名字在 Windows、Linux 上都是合法文件名。
    （isalnum() 也把汉字算作“字母”，所以中文会原样保留，同样是合法文件名。）
    """
    # c in "_-"：c 是下划线或中划线之一。别写成 c == "_-"——那是在和两个字符的字符串比，永远不成立
    return "".join(c if (c.isalnum() or c in '_-') else "-" for c in text)


def run_stem(stage: str,
             run_id: str,
             dataset: Optional[str] = None,
             model: Optional[str] = None) -> str:
    """拼出一次运行的“名字主干”，日志和产物目录共用。

    参数：
        stage   : 阶段，如 'train'、'eval'、'predict'
        run_id  : new_run_id() 生成的时间编号
        dataset : 数据集名，可省略
        model   : 模型名，可省略
    """
    parts = [stage, run_id]
    if dataset:
        parts.append(dataset)
    if model:
        parts.append(model)
    # 各部分之间用中划线连接；每一部分先“消毒”
    return "-".join(safe_part(p) for p in parts)


if __name__ == '__main__':
    # 自检：.\scripts\py.cmd -m steel.common.naming
    rid = new_run_id()
    print(run_stem("train", rid, "neu-cls", "steelnet"))
    print(run_stem("predict", rid, model="resnet18 v2"))
    print(run_stem("train", rid, "neu-cls", "vgg16_bn"))