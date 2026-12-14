# -*- coding: utf-8 -*-
# 文件：src/steel/data/dataset.py
# 作用：Dataset、数据增强、DataLoader —— 内容都是课上讲过的，这里只做了三处“工程化”改动：
#
#   1. 不再自己划分：直接读 prepare 写好的 train.csv / val.csv / test.csv 和 stats.json；
#   2. 输入听模型的：通道数、图片尺寸、用哪套均值方差，都由模型注册时的声明决定（第 6 章），
#      数据这边照着办。LeNet 要 64×64 灰度，VGG 要 224×224 三通道 + ImageNet 均值方差——
#      数据代码一行不改；
#   3. “预处理参数”打包成一个字典 preprocess，从训练一路带进模型包 best.pt，评估、预测时原样
#      取出来用：训练和推理的处理步骤保证一模一样。
#
#      preprocess = {"in_channels": 3, "image_size": 224, "norm": "imagenet",
#                    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "fill": 105}

# 导入日志模块
import logging

# 导入 pandas，用来读取划分好的 csv 表格
import pandas as pd
# 导入 torch 基础库
import torch
# 导入 PIL 图片处理库
from PIL import Image
# 导入 torch 数据集加载相关类
from torch.utils.data import DataLoader, Dataset
# 导入新版 torchvision 图像变换工具 v2
from torchvision.transforms import v2

# 导入项目根路径、相对路径工具
from steel.common.paths import ROOT, rel
# 导入 json 加载工具
from steel.common.recorder import load_json
# 导入常量：统计文件路径、获取划分文件路径函数
from steel.data.prepare import STATS_FILE, split_file

logger = logging.getLogger(__name__)

# ImageNet 的均值方差：ImageNet 预训练的网络，训练时输入就是按这组数归一化的
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# 按名字（train / val / test）读取提前分好的 csv 文件。csv 里面存的就是每张图片路径 + 标签
def load_split(name: str) -> pd.DataFrame:
    """读一个划分的 csv；没有就提示先运行 prepare_data.py。"""
    # 拼接得到 train / val / test 对应的 csv 路径
    path = split_file(name)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {rel(path)}，请先运行 .\\scripts\\py.cmd prepare_data.py")
    # 读取 csv 返回 DataFrame
    return pd.read_csv(path)


# 读取数据集的统计信息文件 stats.json，里面保存了训练集图片的平均灰度、标准差，
# 后面做归一化、填充旋转空白区域会用到
def load_stats() -> dict:
    """读数据集统计量；没有就提示先运行 prepare_data.py。"""
    if not STATS_FILE.is_file():
        raise FileNotFoundError(f"找不到 {rel(STATS_FILE)}，请先运行 .\\scripts\\py.cmd prepare_data.py")
    # 加载统计的 json，返回字典
    return load_json(STATS_FILE)


# 根据模型的要求 + 数据集统计值，打包一份预处理配置字典 preprocess
# 如果模型是在 ImageNet 预训练好的，就用 ImageNet 固定的均值方差；
# 如果是自己数据集训练的灰度模型，就用数据集本身算出的均值方差。
# 同时记录通道数、图片尺寸、旋转填充值。这份配置后面会跟着模型一起保存，预测的时候原样拿出来，
# 保证前后处理一致。
def make_preprocess(in_channels: int, image_size: int, norm: str, stats: dict) -> dict:
    """按模型的声明（通道、尺寸、归一化方式）和数据集统计量，生成预处理参数。"""
    # 如果归一化策略是 imagenet
    if norm == 'imagenet':
        # 预训练网络：照预训练时的均值方差来，权重才“认得”输入
        mean, std = list(IMAGENET_MEAN), list(IMAGENET_STD)
    else:
        # "dataset"：灰度图的均值方差，几个通道用同一组
        mean, std = [stats['mean']] * in_channels, [stats['std']] * in_channels
    # 打包返回预处理配置字典
    return {
        'in_channels': in_channels,
        'image_size': image_size,
        'norm': norm,
        'mean': mean,
        'std': std,
        'fill': int(round(stats['mean'] * 255)),   # 旋转后空出来的角，用平均灰度填
    }


# 统一灰度图通道：模型要 3 通道（RGB），就把单通道灰度复制三份变成伪彩色；要 1 通道就保持灰度不变
def to_model_image(gray: Image.Image, in_channels: int) -> Image.Image:
    """灰度图 → 模型要的通道数。in_channels=3 时把灰度复制成三份（R=G=B）。"""
    # 通道为 3 就转为 RGB，否则直接返回灰度图
    return gray.convert("RGB") if in_channels == 3 else gray


# 构造图片处理流水线
# 1. 训练模式：加上随机翻转、旋转、亮度对比度扰动、随机擦除这些数据增强，用来防止过拟合
# 2. 验证 / 测试模式：不要任何随机增强，保证结果稳定可比
# 3. 统一包含缩放、转张量、归一化这些基础步骤
def build_transforms(pre: dict, train: bool) -> v2.Compose:
    """训练用（带随机增强）或评估用（不带随机）的处理流水线"""
    # 取出模型要求的图片尺寸
    size = pre['image_size']
    # 处理步骤按顺序放进列表，最后交给 Compose 串起来
    steps = [
        v2.ToImage(),                                  # PIL → 张量 uint8
        v2.Resize((size, size), antialias=True),       # 缩放到模型要的尺寸（NEU 原图 200×200）
    ]
    # 如果是训练模式，追加随机增强
    if train:
        steps += [
            v2.RandomHorizontalFlip(),                 # 50% 概率左右翻转
            v2.RandomVerticalFlip(),                   # 50% 概率上下翻转
            v2.RandomRotation(10, fill=pre['fill']),   # -10°～10° 随机旋转，空角用平均灰度填
            v2.ColorJitter(brightness=0.2, contrast=0.2),  # 亮度、对比度随机变化 ±20%
        ]
    # 训练、验证、测试都要做的归一化基础步骤
    steps += [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(pre['mean'], pre['std']),
    ]
    # 训练时再加随机擦除，必须放在归一化之后
    if train:
        # 随机擦掉一小块：它要求输入已经是浮点张量，所以放在 Normalize 之后
        steps.append(v2.RandomErasing(p=0.25, scale=(0.02, 0.08)))
    # 把步骤串成一个“函数”：transform(图片) → 张量
    return v2.Compose(steps)


# NEUDataset 类：给一个序号，返回对应的图片张量和标签
# 它只负责按索引拿图、调用上面的 transform 流水线做变换，不负责分批、打乱
class NEUDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform, in_channels: int = 1):
        # 保存所有图片路径列表
        self.paths = df['path'].tolist()
        # 保存所有标签列表
        self.label = df['label'].tolist()
        # 保存图像变换流水线
        self.transform = transform
        # 保存模型需要的输入通道数
        self.in_channels = in_channels

    def __len__(self) -> int:
        # 返回样本总数，DataLoader 靠它知道一共有几张
        return len(self.paths)

    def __getitem__(self, i: int):
        # 读取第 i 张图片，转为灰度图
        gray = Image.open(ROOT / self.paths[i]).convert('L')
        # 根据通道要求转图，再执行图像变换
        x = self.transform(to_model_image(gray, self.in_channels))
        # 返回（图像张量，标签）
        return x, self.label[i]


# 一次性创建 train、val、test 三个 DataLoader
# DataLoader 在 Dataset 之上，负责分批、打乱、多进程读图、内存优化
def build_loaders(pre: dict, batch_size: int = 32, workers: int = 0,
                  device: str = "cpu") -> dict[str, DataLoader]:
    """按预处理配置建好三个 DataLoader。"""
    # 只有 cuda 设备才开启 pin_memory
    pin = device == "cuda"
    # 用来存放三个 DataLoader 的字典
    loaders = {}
    # 循环构建 train、val、test（用元组而不是集合，保证日志里的顺序稳定）
    for name in ("train", "val", "test"):
        # 判断当前是否训练集
        is_train = name == "train"
        # 构造数据集实例，绑定对应变换。
        # 通道数取 pre['in_channels']：让数据真正“听模型的”——lenet5 得到 1 通道，resnet18 得到 3 通道。
        ds = NEUDataset(load_split(name), build_transforms(pre, is_train),
                        in_channels=pre['in_channels'])
        # 构建 DataLoader
        loaders[name] = DataLoader(
            ds,
            # 评估不存梯度、省内存，批可以大一倍
            batch_size=batch_size if is_train else batch_size * 2,
            shuffle=is_train,                  # 只有训练集打乱；评估时顺序必须固定
            num_workers=workers,               # 读图子进程数
            pin_memory=pin,                    # 拷到显卡上
            persistent_workers=workers > 0,    # 有子进程时，每个 epoch 不用重新启动它们
        )
    # 打印日志，输出数据集与加载器信息
    logger.info(f"DataLoader 就绪：train {len(loaders['train'].dataset)} 张 | "
                f"val {len(loaders['val'].dataset)} 张 | test {len(loaders['test'].dataset)} 张 | "
                f"batch {batch_size} | workers {workers} | "
                f"输入 {pre['in_channels']}×{pre['image_size']}² | 归一化 {pre['norm']}")
    return loaders


if __name__ == '__main__':
    # 自检：.\scripts\py.cmd -m steel.data.dataset    （要先跑过 prepare_data.py）
    # 用两种模型的“声明”造数据：LeNet（1 通道 64²）和 ImageNet 网络（3 通道 224²）
    # 导入获取模型信息的函数
    from steel.models import get_model_info

    # 加载数据集统计信息
    stats = load_stats()
    # 遍历两个模型自检
    for name in ("lenet5", "resnet18"):
        # 获取模型注册信息
        info = get_model_info(name)
        # 生成该模型对应的预处理配置
        pre = make_preprocess(info.in_channels, info.input_size, info.norm, stats)
        # 取一批训练数据，测试加载是否正常
        x, y = next(iter(build_loaders(pre, batch_size=8)["train"]))
        # 打印模型、张量形状、数据类型、归一化方式、标签
        print(f"{name:<9} 一批训练数据：{tuple(x.shape)} {x.dtype} "
              f"归一化 {pre['norm']} 标签 {y.tolist()}")