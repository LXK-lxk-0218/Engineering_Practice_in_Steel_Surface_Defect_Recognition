# -*- coding: utf-8 -*-
# 文件：check_env.py（项目根目录）
# 作用：环境自检。在项目根目录运行  .\scripts\py.cmd check_env.py ，
#       每一行都是“√”就可以往下走。
#
# 它检查四件事：
#   1. 解释器是不是本项目固定的 3.13.5（这一步不过就直接停，见下方“为什么先认解释器”）；
#   2. src 有没有进到 sys.path（走 scripts\py.cmd 才会自动注入）；
#   3. 九个第三方库是否都装上了，各是什么版本；
#   4. 项目自己的包 steel 是不是从 src/steel 导入的。
#
# 为什么先认解释器：
#   这台机器上有 3.11.9 / 3.13.5 / 3.14.7 三个 Python，只有 3.13.5 装了本项目的库。
#   如果 IDE 里选了别的解释器，下面每一条都会显示“× 没装”，并提示 pip install 九个库——
#   照做会把 CPU 版 torch 装进错的 Python，装完照样用不上。所以解释器不对时必须先拦住。
#
# 退出码：
#   0 = 解释器正确、九个库齐全、steel 从 src/steel 导入
#   1 = 有库没装，或 steel 导入来源不对
#   5 = 解释器不是 3.13（多半 IDE 里选了 3.14 / 3.11，或直接敲了 python）
#
# 与 scripts/check_env.py 的分工：
#   本文件（根目录）= 讲义版：查“解释器对不对、九个库在不在、版本多少、steel 从哪来”；
#   scripts/check_env.py = 工程版：查“torch 是不是 GPU 版、CUDA 能不能用”并返回更细的退出码。

# 标准库：按“字符串形式的名字”导入模块，比如 importlib.import_module("numpy")
import importlib
# 标准库：处理路径
import os
# 标准库：查看 Python 自身的信息（版本、解释器路径）
import sys
from pathlib import Path

EXPECTED_PYTHON = (3, 13)
SRC_DIR = Path(__file__).resolve().parent / "src"

# sys.version 形如 "3.13.5 (main, …) [MSC v.1943 …]"，split() 后取第一段就是版本号
# sys.executable 是“正在运行这段代码的 python.exe”的完整路径
print(f"Python {sys.version.split()[0]} ({sys.executable})")

# ============================================================
# 0. 先认解释器：不是 3.13 就直接退出，不往下查库
# ============================================================
if sys.version_info[:2] != EXPECTED_PYTHON:
    # 先冲洗 stdout：重定向到文件时 stdout 是块缓冲，不 flush 的话第一行会跑到 stderr 后面
    sys.stdout.flush()
    print("", file=sys.stderr)
    print(f"× 解释器不对：当前是 {sys.version_info[0]}.{sys.version_info[1]}，"
          f"本项目固定使用 {EXPECTED_PYTHON[0]}.{EXPECTED_PYTHON[1]}.5。", file=sys.stderr)
    print("  最常见原因：IDE（VS Code / PyCharm）里选的解释器不是本项目的 Python313。", file=sys.stderr)
    print("", file=sys.stderr)
    print("  怎么修：", file=sys.stderr)
    print("    命令行  ： .\\scripts\\py.cmd check_env.py", file=sys.stderr)
    print("    VS Code ： Ctrl+Shift+P → Python: Select Interpreter → 选", file=sys.stderr)
    print("                 C:\\Users\\Lenovo\\AppData\\Local\\Programs\\Python\\Python313\\python.exe",
          file=sys.stderr)
    print("    PyCharm ： Settings → Project → Python Interpreter → Add Interpreter", file=sys.stderr)
    print("               → System Interpreter → 选同一个 python.exe", file=sys.stderr)
    print("", file=sys.stderr)
    print("  注意：不要手动 pip install 九个库——本项目依赖已装在 3.13.5 里，", file=sys.stderr)
    print("    在错的 Python 里装一遍既用不上，还可能装成 CPU 版 torch。", file=sys.stderr)
    sys.exit(5)

# ============================================================
# 1. src 有没有在 sys.path 里
# ============================================================
# 本项目没有 .venv：src 是通过 scripts\py.cmd 注入 PYTHONPATH 的。
# 不用它启动时 src 不在 sys.path 里，下面 import steel 就会失败。
_on_path = {os.path.normcase(str(Path(p).resolve())) for p in sys.path if p}
if os.path.normcase(str(SRC_DIR)) not in _on_path:
    print("！注意：src 不在 sys.path 里。用 IDE 直接运行时会出现这种情况——")
    print("        改用  .\\scripts\\py.cmd check_env.py  ，或把 src 标成 Sources Root")

# ============================================================
# 2. 九个第三方库
# ============================================================
# 要检查的库：(import 时写的名字, 安装时用的名字)
# 有几个库这两个名字不一样，比如安装叫 pillow、import 时却写 PIL，所以分开记
PACKAGES = [("torch", "torch"), ("torchvision", "torchvision"), ("numpy", "numpy"),
            ("pandas", "pandas"), ("PIL", "pillow"), ("sklearn", "scikit-learn"),
            ("matplotlib", "matplotlib"), ("cv2", "opencv-python"), ("colorlog", "colorlog")]

# 记下没装的库，最后统一提示
missing = []
for import_name, pip_name in PACKAGES:
    try:
        # 试着导入；没装会抛 ImportError
        module = importlib.import_module(import_name)
        # 大多数库都有 __version__ 属性；万一没有，getattr 的第三个参数让它返回空字符串而不是报错
        print(f"√ {pip_name:<15} {getattr(module, '__version__', '')}")
    except ImportError:
        print(f"× {pip_name:<15} 没装")
        missing.append(pip_name)

# ============================================================
# 3. 项目自己的包 steel
# ============================================================
# src 布局下，本项目靠 PYTHONPATH 把 src/ 加进来（不是 pip 可编辑安装），
# 所以这里要确认导入的那一份确实来自 src/steel，而不是项目根目录下多出来的同名文件夹。
project_ok = True
try:
    import steel
    # steel 包实际所在的文件夹
    location = Path(steel.__file__).resolve().parent
    if location.parent.name == 'src':
        print(f"√ {'steel':<15}{location}")
    else:
        # 典型原因：项目根目录下又多了一个 steel 文件夹，抢在 src/steel 前面被导入了
        print(f"× {'steel':<15} 是从 {location} 导入的，不是 src/steel："
              f"检查项目根目录是不是多了一个 steel 文件夹")
        project_ok = False
except ImportError:
    print(f"× {'steel':<15} 没装上：确认 scripts\\py.cmd 的 PYTHONPATH 指向 src，再重新运行本脚本")
    project_ok = False

# ============================================================
# 4. 汇总
# ============================================================
# 把所有没装的库拼成一条 pip 命令，复制就能用
if missing:
    print("\n请执行：.\\scripts\\py.cmd -m pip install " + " ".join(missing))
    sys.exit(1)
if not project_ok:
    print("\n按上面 ✗ 那一行的提示修好 steel 包，再重新运行本脚本")
    sys.exit(1)

# 走到这里说明 torch 一定装好了
import torch
# 有 NVIDIA 显卡并且装的是 GPU 版 torch 时为 True；CPU 版 torch 永远是 False
print("\n显卡CUDA 可用：", torch.cuda.is_available())
print("全部就绪 √")
sys.exit(0)