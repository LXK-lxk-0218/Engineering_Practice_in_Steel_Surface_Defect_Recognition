# -*- coding: utf-8 -*-
# 文件：src/steel/models/__init__.py
# 作用：models = 网络结构（零件）。一种网络一个文件，各自用 @register_model 登记到花名册
#       （src/steel/models/registry.py 里的 MODEL_REGISTRY）。
#
# 这个文件还负责“自动登记”：
#   包被 import 时，_auto_import() 会扫一遍本文件夹下的所有模块并把它们 import 进来；
#   模块一被 import，里面的 @register_model 装饰器就会执行，模型就进了花名册。
#   所以加一个新网络只要两步：新建 xxx.py 写好模型 + 加 @register_model —— 不必再改本文件。
#
# 以 _ 开头、或列在 _NOT_MODELS 里的文件不会被扫描（工具、草稿、注册表本身）。
import importlib
import logging
import pkgutil
from pathlib import Path

from steel.models.registry import (
    MODEL_REGISTRY,
    MODEL_REGISTRY_NAMES,
    ModelInfo,
    build_model,
    get_model_info,
    list_models,
    register_model,
)

# 重新导出：别人可以直接 from steel.models import build_model
__all__ = [
    "MODEL_REGISTRY",
    "MODEL_REGISTRY_NAMES",
    "ModelInfo",
    "build_model",
    "get_model_info",
    "list_models",
    "register_model",
]

# 获取当前模块的日志对象
logger = logging.getLogger(__name__)

# 定义集合：存放不需要当成模型扫描的文件名
_NOT_MODELS = {"registry"}

# 本包所在目录。用 __file__ 而不是 __path__：
# 这样无论是被 import，还是直接 python 本文件，都不会出现 __path__ 未定义的 NameError。
_HERE = Path(__file__).resolve().parent
# 包名：正常 import 时是 "steel.models"；直接运行本文件时 __package__ 为 None，退回默认值。
_PACKAGE = __package__ or "steel.models"


def _auto_import() -> None:
    """扫描本包下的模型文件并逐个 import，触发它们的 @register_model 完成登记。"""
    # 遍历当前包（models 文件夹）下所有模块
    for module in pkgutil.iter_modules([str(_HERE)]):
        # 取出模块名字（不带 .py）
        name = module.name
        # 跳过：以下划线开头的文件、以及在排除列表里的文件
        # 下划线开头一般是工具、草稿、临时文件；registry 是注册表本身，不是模型
        if name.startswith("_") or name in _NOT_MODELS:
            continue
        try:
            # 动态导入这个模型模块，等价于 import steel.models.xxx
            # 导入文件时，文件里面的代码会自动运行，@register_model 装饰器就会执行注册
            importlib.import_module(f"{_PACKAGE}.{name}")
        except Exception as e:
            # 如果某个模型文件代码出错，抛出明确异常，告诉是哪个模型文件挂了
            raise ImportError(f"模型文件 src/steel/models/{name}.py 导入失败：{e}") from e


# 包被 import 时自动登记所有模型
_auto_import()


if __name__ == "__main__":
    # 自检：.\scripts\py.cmd src\steel\models\__init__.py
    # （包不能直接 -m 运行，所以这里用“直接运行本文件”的方式看花名册内容）
    # 只想在代码里看一眼的话：.\scripts\py.cmd -c "import steel.models as m; print(m.list_models())"
    names = list_models()
    print(f"已注册模型 {len(names)} 个：{names or '（无，往本目录放模型文件即可自动登记）'}")
    for n in names:
        info = get_model_info(n)
        print(f"  {n}: in_channels={info.in_channels} input_size={info.input_size} "
              f"norm={info.norm} lr={info.lr} batch_size={info.batch_size} ← {info.module}")