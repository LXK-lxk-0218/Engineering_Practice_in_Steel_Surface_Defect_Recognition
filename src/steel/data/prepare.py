# -*- coding: utf-8 -*-
# 文件：src/steel/data/prepare.py
# 作用：把“解压出来的一堆图片”变成“训练能直接用的清单”。只需要跑一次。
#
#   data/raw/NEU-CLS/*.bmp   ──扫描、校验──▶  一张总表（路径, 类别）
#                            ──分层划分──▶  data/processed/train.csv / val.csv / test.csv
#                            ──只用训练集算均值方差──▶  data/processed/stats.json
#
# 划分的做法课上讲过（70/15/15，分层，固定随机种子），这里的重点是工程上的三件事：
#   1. 划分结果“存成文件”：以后所有模型都读同一份划分，对比才公平；
#   2. 先校验再划分：数量不对、坏图、混进来的 Thumbs.db，都在这一步发现并写进日志；
#   3. 每一步都计时、都打日志，出了问题看日志就知道停在哪一步。
#
# 用法：
#   .\scripts\py.cmd -m steel.data.prepare        # 自检：只扫描、不写文件
#   然后在代码里调用 prepare() 生成划分与统计     # 真正落盘

# 哈希库，用来生成数据集划分指纹
import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
# PIL 图像处理库，打开图片、校验图片
from PIL import Image
from sklearn.model_selection import train_test_split

# 导入项目内定义的路径常量
from steel.common.paths import NEU_RAW_DIR, PROCESSED_DIR, ROOT, rel
# 导入计时工具
from steel.common.perf import Timer
# 导入保存 json 文件的工具函数
from steel.common.recorder import save_json
# 导入 NEU 数据集类别定义、图片标准尺寸
from steel.data.neu import CLASS_ZH, CLASSES, IMAGE_SIZE

logger = logging.getLogger(__name__)

# 三个数据集子集名称
SPLIT_NAMES = ("train", "val", "test")
# 统计信息保存路径
STATS_FILE = PROCESSED_DIR / "stats.json"


def split_file(name: str) -> Path:
    """某个划分的 csv 路径：split_file("train") → data/processed/train.csv"""
    return PROCESSED_DIR / f"{name}.csv"


def scan_images(raw_dir: Path) -> pd.DataFrame:
    """在 raw_dir 里（包括它的子文件夹）找所有 .bmp，按文件名前缀认出类别。

    用 rglob 而不是 glob：有的压缩包解压后会多套一层文件夹，rglob 也能找到。
    """
    # 判断原始数据目录是否存在，不存在抛出提示
    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"找不到数据目录 {raw_dir}\n"
            f"请把 NEU-CLS.rar 解压到这里，使得 {rel(raw_dir)}/ 下面能看到 Cr_1.bmp 这样的文件。"
        )
    # rows：存放有效图片信息；skipped：存放被跳过的无关文件名称
    rows, skipped = [], []
    # 遍历目录以及全部子目录下所有内容，sorted 保证顺序稳定
    for path in sorted(raw_dir.rglob("*")):
        # 如果是文件夹，跳过
        if not path.is_file():
            continue
        # 后缀统一转小写，只保留 bmp 图片
        if path.suffix.lower() != ".bmp":
            skipped.append(path.name)
            continue
        # 从文件名中取出类别编码，例如 PS_1 → PS
        code = path.name.split("_")[0]
        # 如果取出的编码不在预定义类别列表里，跳过
        if code not in CLASSES:
            skipped.append(path.name)
            continue
        # CLASSES 列表的索引就是类别数字标签
        rows.append({"path": rel(path), "label": CLASSES.index(code), "code": code})
    # 如果有跳过的文件，输出警告日志
    if skipped:
        logger.warning(f"跳过 {len(skipped)} 个不是 NEU 图片的文件，例如: {skipped[:5]}")
    # 一张有效图片都没有，抛出异常
    if not rows:
        raise FileNotFoundError(f"{raw_dir} 里没有找到 Cr_1.bmp 这类图片，请检查解压位置")
    # 字典列表转为 DataFrame 表格返回
    return pd.DataFrame(rows)


def check_images(df: pd.DataFrame) -> pd.DataFrame:
    """逐张打开检查：读不出来的坏图剔除；尺寸不是 200×200 的记一条警告。"""
    # good：有效图片行索引；bad：坏图路径；odd_size：尺寸异常图片计数
    good, bad, odd_size = [], [], 0
    # itertuples 遍历表格每一行
    for row in df.itertuples():
        try:
            # 打开图片
            with Image.open(ROOT / row.path) as img:
                # 加载像素，真正校验文件是否完好
                img.load()
                # 判断图片尺寸是否等于标准尺寸
                if img.size != (IMAGE_SIZE, IMAGE_SIZE):
                    odd_size += 1
                # 正常图片记录行索引
                good.append(row.Index)
        except Exception as e:
            # 读取异常，标记为坏图
            bad.append(row.path)
            logger.warning(f"坏图，已剔除: {row.path}（{e}）")
    # 存在尺寸不匹配图片，输出警告
    if odd_size:
        logger.warning(f"{odd_size} 张图尺寸不是 {IMAGE_SIZE}×{IMAGE_SIZE}，训练时会被缩放")
    logger.info(f"读图检查：正常 {len(good)} 张，坏图 {len(bad)} 张")
    # 只保留好图，重置行索引
    return df.loc[good].reset_index(drop=True)


def log_class_counts(df: pd.DataFrame, title: str) -> None:
    """按类别数一数，写进日志。NEU-CLS 正常情况每类 300 张。"""
    # 统计每个类别数量，按类别固定顺序排列，缺失类别补 0
    counts = df["code"].value_counts().reindex(CLASSES, fill_value=0)
    # 拼接日志文本，展示每个类别中文名称和数量
    text = " ".join(f"{c}({CLASS_ZH[c]})={n}" for c, n in counts.items())
    logger.info(f"{title}:共 {len(df)}张 | {text}")


def split_dataset(df: pd.DataFrame, seed: int = 42,
                  val_ratio: float = 0.15, test_ratio: float = 0.15):
    """分层划分：先切出 训练 / 其余，再把其余按比例切成 验证 / 测试。"""
    # 验证集+测试集合计占比
    rest_ratio = val_ratio + test_ratio
    # 第一步划分：训练集 和 剩余部分，stratify 分层保证类别比例不变，固定随机种子
    train_df, rest_df = train_test_split(df, test_size=rest_ratio,
                                        stratify=df["label"], random_state=seed)
    # 在剩余部分里面再分出验证、测试
    val_df, test_df = train_test_split(rest_df, test_size=test_ratio / rest_ratio,
                                       stratify=rest_df["label"], random_state=seed)
    # 按路径排序，保证固定种子下结果稳定可对比，重置索引
    return [d.sort_values("path").reset_index(drop=True) for d in (train_df, val_df, test_df)]


def fingerprint(df: pd.DataFrame) -> str:
    """一份划分的“指纹”：把每行的 路径+标签 拼起来算哈希，取前 12 位。

    划分里哪怕只换了一张图，指纹就完全不同。训练时把指纹存进模型包，
    评估时拿来和当前的划分比——不一样就说明训练后重新划分过，测试集可能混进了训练用过的图。
    """
    # 拼接全部图片路径和标签
    text = "\n".join(f"{p}{y}" for p, y in zip(df["path"], df["label"]))
    # sha256 哈希，取前 12 位作为指纹标识
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def compute_mean_std(paths: list[str]) -> tuple[float, float]:
    """只用训练集算像素均值和标准差。"""
    # 保存每张图均值、每张图像素平方均值
    means, squares = [], []
    for p in paths:
        # 打开灰度图，转为浮点数组，像素缩放到 0~1
        a = np.asarray(Image.open(ROOT / p).convert("L"), dtype=np.float64) / 255.0
        means.append(a.mean())
        squares.append((a ** 2).mean())
    # 求全部图片整体均值
    mean = float(np.mean(means))
    # 方差公式：E(X²) - [E(X)]²，开根号得到标准差
    std = float(np.sqrt(np.mean(squares) - mean ** 2))
    return mean, std


def prepare(raw_dir: Path = NEU_RAW_DIR, seed: int = 42) -> dict:
    """一条龙：扫描 → 检查 → 划分 → 统计 → 写文件。返回一份摘要。"""
    with Timer("扫描图片", logger):
        df = scan_images(raw_dir)
    log_class_counts(df, "扫描结果")

    with Timer("逐张读图检查", logger):
        df = check_images(df)
    counts = df["code"].value_counts()
    # 最少的类和最多的类张数不同 → 不均衡
    if counts.min() != counts.max():
        logger.warning("各类张数不相等，请确认压缩包是否完整（标准 NEU-CLS 每类 300 张）")

    with Timer("分层划分", logger):
        parts = split_dataset(df, seed=seed)

    # 创建每个分层生成的产物的目录
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    # zip：把 ("train","val","test") 和三份表格一一配对
    for name, part in zip(SPLIT_NAMES, parts):
        # index=False：不把行号写进 csv
        part.to_csv(split_file(name), index=False)
        log_class_counts(part, f"{name:5s}集")

    with Timer("计算训练集均值与标准差", logger):
        mean, std = compute_mean_std(parts[0]["path"].tolist())

    # 三份划分各自的指纹
    fingerprints = {name: fingerprint(part) for name, part in zip(SPLIT_NAMES, parts)}
    stats = {
        "mean": round(mean, 6),
        "std": round(std, 6),
        "seed": seed,
        "image_size": IMAGE_SIZE,
        "classes": CLASSES,
        "sizes": {name: len(p) for name, p in zip(SPLIT_NAMES, parts)},
        "fingerprint": fingerprints,
        # 三份指纹合起来的总指纹：用它代表“这一次划分”
        "split_id": hashlib.sha256("".join(fingerprints.values()).encode()).hexdigest()[:12],
    }
    save_json(STATS_FILE, stats)
    logger.info(f"均值 {mean:.4f}  标准差 {std:.4f}  划分指纹 {stats['split_id']}  "
                f"→ 已写入 {rel(STATS_FILE)}")
    return stats


if __name__ == "__main__":
    # 自检：.\scripts\py.cmd -m steel.data.prepare
    # 只扫描、不写文件，用来确认数据放对了。
    from steel.common.logger import get_logger
    from steel.common.paths import LOGGING_DIR

    # 直接运行本文件时 __name__ 是 "__main__"，上面那个 logger 不在 steel 名下、没有输出。
    # 这里把全局变量 logger 换成装好 handler 的那个，本文件里所有函数的日志就都能看到了。
    logger = get_logger(LOGGING_DIR, log_type="prepare_test", temp_log=True)
    log_class_counts(scan_images(NEU_RAW_DIR), "扫描结果（自检，不写文件）")