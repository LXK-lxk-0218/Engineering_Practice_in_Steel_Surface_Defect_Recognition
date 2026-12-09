"""校验本机 Python 3.13.5 里的 torch 是不是 GPU 版、CUDA 能不能用。

用法（项目根目录，必须走统一入口，不要直接敲 python）：
    scripts\\py.cmd scripts\\check_env.py
    .\\scripts\\py.ps1 scripts\\check_env.py

退出码：
    0 = 解释器正确 + GPU 版 torch + CUDA 可用
    1 = 没装 torch / torchvision
    2 = 装成了 CPU 版（需要重装，见 scripts/install_gpu_torch.ps1）
    3 = 是 GPU 版，但 CUDA 不可用（驱动 / CUDA 版本不匹配）
    4 = torch 装了但加载失败（DLL 缺失等，不是「没装」）
    5 = 解释器不是本项目固定的 3.13（多半是直接敲了 python，落到 3.11/3.14）
"""

import sys

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


EXPECTED_PYTHON = (3, 13)


def main() -> int:
    # 先认解释器，再认库：用错解释器时给出明确指引，而不是误导成「缺 torch」。
    v = sys.version_info
    print(f"Python      : {v.major}.{v.minor}.{v.micro}  ({sys.executable})")
    if (v.major, v.minor) != EXPECTED_PYTHON:
        print("", file=sys.stderr)
        print(
            f"ERROR: 当前解释器是 {v.major}.{v.minor}，本项目固定使用 "
            f"{EXPECTED_PYTHON[0]}.{EXPECTED_PYTHON[1]}（本机 3.13.5）。",
            file=sys.stderr,
        )
        print("       请改用统一入口：scripts\\py.cmd scripts\\check_env.py", file=sys.stderr)
        return 5

    try:
        import torch
        import torchvision
    except ModuleNotFoundError as exc:
        print(f"ERROR: 缺少依赖 {exc.name}，先执行 scripts\\py.cmd -m pip install -r requirements.txt", file=sys.stderr)
        return 1
    except (ImportError, OSError) as exc:
        print("", file=sys.stderr)
        print(f"ERROR: torch 已安装但加载失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "常见原因：缺少 Microsoft VC++ 运行库 / 显卡驱动过旧 / "
            "CUDA 运行库与 torch 构建不匹配。",
            file=sys.stderr,
        )
        return 4

    cuda_build = torch.version.cuda
    print(f"torch       : {torch.__version__}")
    print(f"torchvision : {torchvision.__version__}")
    print(f"CUDA 构建   : {cuda_build or '无（这是 CPU 版）'}")

    if cuda_build is None:
        print("", file=sys.stderr)
        print("ERROR: 当前装的是 CPU 版 torch，GPU 训练无法进行。", file=sys.stderr)
        print("修复: powershell -ExecutionPolicy Bypass -File scripts\\install_gpu_torch.ps1", file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        print("", file=sys.stderr)
        print("ERROR: 是 GPU 版，但 CUDA 不可用（检查显卡驱动是否支持 CUDA 13.x）。", file=sys.stderr)
        return 3

    props = torch.cuda.get_device_properties(0)
    print(f"GPU         : {torch.cuda.get_device_name(0)}")
    print(f"显存        : {props.total_memory / 1024**3:.1f} GiB")
    print(f"算力        : {props.major}.{props.minor}")
    print("")
    print("OK: 环境正常，GPU 版 torch，CUDA 可用。")
    return 0


if __name__ == "__main__":
    sys.exit(main())