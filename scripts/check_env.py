"""校验本机 Python 3.13.5 里的 torch 是不是 GPU 版、CUDA 能不能用。

用法（项目根目录）：
    python scripts/check_env.py

退出码：
    0 = GPU 版 torch 且 CUDA 可用
    1 = 没装 torch
    2 = 装成了 CPU 版（需要重装，见 scripts/install_gpu_torch.ps1）
    3 = 是 GPU 版，但 CUDA 不可用（驱动 / CUDA 版本不匹配）
"""

import sys

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> int:
    try:
        import torch
        import torchvision
    except ModuleNotFoundError as exc:
        print(f"ERROR: 缺少依赖 {exc.name}，先执行 python -m pip install -r requirements.txt", file=sys.stderr)
        return 1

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