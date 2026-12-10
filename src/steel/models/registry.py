# -*- coding: utf-8 -*-
# 文件：src/steel/models/registry.py
# 作用：模型注册表 —— “名字 → 怎么造这个模型 + 它要什么样的输入”的一本花名册。
#
# 没有注册表时，换模型要改代码：
#       if name == "alexnet":   model = build_alexnet()
#       elif name == "vgg16":   model = build_vgg16()
#       elif ...                ← 每加一个模型，就要回来改这一串 if
#
# 有了注册表：
#       模型文件里：  @register_model("vgg16", in_channels=3, input_size=224, norm="imagenet", ...)
#       用模型的地方：model = build_model("vgg16", 6)   ← 按名字查表，一行不用改
#
# 注册时除了“怎么造”，还要声明“它要什么”——这是本课的重点：
#   in_channels  要几通道输入：1 = 灰度，3 = 三通道（ImageNet 预训练的网络都要 3 通道）
#   input_size   输入图片边长：LeNet 64，自己设计的小网络 200（NEU 原图），ImageNet 网络 224
#   norm         归一化用谁的均值方差："dataset" = 本数据集算出来的；"imagenet" = 预训练时用的
#   lr / batch_size  推荐的学习率和批大小（命令行不写时就用它们）
# 数据、训练、推理的代码都去查这些声明，自己不做任何“如果是 VGG 就……”的判断。
#
# 本文件不 import torch，所以导入它很快。

# inspect：用来读取函数签名、参数、文档字符串
import inspect
# logging：日志模块，输出调试信息
import logging
# re：正则表达式，校验模型命名规则
import re
# dataclasses：用来快速定义一个数据类，存放模型登记信息
from dataclasses import dataclass
# typing：类型注解，方便阅读、IDE 提示
from typing import Any, Callable, Optional

# 获取日志对象
logger = logging.getLogger(__name__)

# 合法模型名正则：小写字母开头，后面只能是小写字母、数字、下划线
_NAME_RULE = re.compile(r"[a-z][a-z0-9_]*")

# 规定归一化方式只有这两种可选
NORMS = ("dataset", "imagenet")


# frozen=True：冻结这个类，实例创建之后属性不能修改，防止注册表信息被意外篡改
@dataclass(frozen=True)
class ModelInfo:
    # 注册的模型名称，例如 "vgg16"
    name: str
    # 建模函数，传入分类数量，返回模型对象
    builder: Callable
    # 模型简短描述，取自建模函数文档字符串第一行
    description: str
    # 模型定义所在模块（文件），出错时方便定位
    module: str
    # 输入通道：1 灰度 / 3 彩色
    in_channels: int
    # 输入图片尺寸（正方形边长）
    input_size: int
    # 归一化方案：dataset / imagenet
    norm: str
    # 推荐学习率
    lr: float
    # 推荐 batch 大小
    batch_size: int

    @property
    def mean_std(self) -> str:
        """归一化方案（新版讲义叫 mean_std，含义与 norm 完全相同）。"""
        return self.norm

    @property
    def options(self) -> dict[str, Any]:
        """建模函数除 num_classes 以外的参数及默认值，例如 {"pretrained": True, "freeze": False}。"""
        # 获取建模函数的参数列表
        params = inspect.signature(self.builder).parameters
        # 过滤掉 num_classes，把其余参数和默认值打包返回
        return {k: p.default for k, p in params.items() if k != "num_classes"}


# 花名册本体：字典，key 是模型名字，value 是上面的 ModelInfo
MODEL_REGISTRY: dict[str, ModelInfo] = {}

# 已注册模型名的集合：给“只读遍历 / 快速判断某个名字有没有登记过”用。
# 由 register_model 负责维护，外部不要手动增删（否则会和 MODEL_REGISTRY 对不上）。
MODEL_REGISTRY_NAMES: set[str] = set()


def register_model(name: str, *, in_channels: int = 1, input_size: int = 200,
                   norm: str = "dataset", mean_std: Optional[str] = None,
                   lr: float = 1e-3, batch_size: int = 32):
    """装饰器：把一个建模函数登记到 MODEL_REGISTRY。

        @register_model("resnet18", in_channels=3, input_size=224, mean_std="imagenet", lr=1e-4)
        def build_resnet18(num_classes: int = 6, pretrained: bool = True, freeze: bool = False):
            \"\"\"一句话说明\"\"\"
            return ...

    所有检查都在“登记时”做，写错了程序一启动就报，而不是训练到一半才发现。
    """
    # 归一化方案：norm 是旧叫法，mean_std 是新版讲义的叫法，两个都收，统一存进 norm
    if mean_std is not None:
        norm = mean_std
    # 校验模型名称是否符合命名规则
    if not _NAME_RULE.fullmatch(name):
        raise ValueError(f"模型名不合法: {name!r}（要求小写字母开头，只含小写字母、数字、下划线）")
    # 通道只能是 1 或者 3
    if in_channels not in (1, 3):
        raise ValueError(f"模型 {name} 的 in_channels 只能是 1 或 3，收到 {in_channels}")
    # 归一化方式必须是预设两种之一
    if norm not in NORMS:
        raise ValueError(f"模型 {name} 的归一化方式（norm / mean_std）只能是 {NORMS} 之一，"
                         f"收到 {norm!r}")
    # 如果使用 imagenet 归一化，必须是 3 通道图片
    if norm == "imagenet" and in_channels != 3:
        raise ValueError(f"模型 {name}：用 ImageNet 归一化就必须是 3 通道输入")
    # 输入尺寸限制在 32～1024 之间
    if not 32 <= input_size <= 1024:
        raise ValueError(f"模型 {name} 的 input_size 应在 32～1024 之间，收到 {input_size}")
    # 学习率必须大于 0，批次不能小于 1
    if lr <= 0 or batch_size < 1:
        raise ValueError(f"模型 {name} 的推荐 lr 必须 > 0、batch_size 必须 ≥ 1")

    # 装饰器本体，接收建模函数
    def decorator(builder: Callable):
        # 查找注册表里面是不是已经注册过同名模型
        old = MODEL_REGISTRY.get(name)
        # 如果名字重复，并且不是同一个函数，抛出冲突报错
        if old is not None and old.builder.__qualname__ != builder.__qualname__:
            raise ValueError(f"模型名 {name!r} 重复注册：{old.module} 和 "
                             f"{builder.__module__} 都用了这个名字")
        # 强制要求建模函数要有 num_classes 参数
        if "num_classes" not in inspect.signature(builder).parameters:
            raise ValueError(f"建模函数 {builder.__name__} 的第一个参数必须叫 num_classes")
        # 取出函数文档字符串，按行拆分
        doc = (builder.__doc__ or "").strip().splitlines()
        # 把模型全部信息打包存入注册表
        MODEL_REGISTRY[name] = ModelInfo(
            name=name,
            builder=builder,
            description=doc[0] if doc else "",
            module=builder.__module__,
            in_channels=in_channels,
            input_size=input_size,
            norm=norm,
            lr=lr,
            batch_size=batch_size,
        )
        # 名字集合与字典同步登记
        MODEL_REGISTRY_NAMES.add(name)
        # 输出调试日志：注册成功
        logger.debug(f"已注册模型：{name} {builder.__module__}")
        # 返回原函数，不破坏原有函数
        return builder

    # 执行装饰器并返回
    return decorator


def list_models() -> list[str]:
    """所有已注册的模型名，排好序（打印、报错时顺序稳定）。"""
    # 从名字集合取，排序后返回
    return sorted(MODEL_REGISTRY_NAMES)


def get_model_info(name: str) -> ModelInfo:
    """按名字查花名册；查不到时把所有可选的名字列出来。"""
    # 如果模型不存在，抛出异常并且列出全部可用模型
    if name not in MODEL_REGISTRY:
        raise KeyError(f"没有名为{name!r}的模型。可选：{list_models()}")
    # 返回查到的模型信息
    return MODEL_REGISTRY[name]


def build_model(name: str, num_classes: int, *, for_inference: bool = False, **options):
    """按名字造模型：查表 → 检查参数 → 调用建模函数。

    options：建模函数的可选参数，例如 pretrained=False、freeze=True。写了它不支持的参数会当场报错。
    for_inference=True：马上要从 best.pt 加载权重，不需要再下载预训练权重，自动传 pretrained=False。
    """
    # 根据模型名字拿到登记信息
    info = get_model_info(name)
    # 获取这个建模函数允许的可选参数列表
    allowed = info.options
    # 找出调用时传了、但是函数不认识的参数
    unknown = sorted(set(options) - set(allowed))
    # 存在未知参数，直接报错
    if unknown:
        raise ValueError(f"模型{name} 不支持参数{unknown};它能设置的参数："
                         f"{list(allowed) or '无'}")
    # 如果是推理模式，并且模型支持 pretrained，强制关掉预训练权重下载
    if for_inference and "pretrained" in allowed:
        options['pretrained'] = False
    # 调用建模函数，返回构建好的模型
    return info.builder(num_classes=num_classes, **options)