# steel-defect · 钢材表面缺陷识别（工程化版）

东北大学 NEU-CLS 钢材表面缺陷数据集的图像分类工程实践。

## 数据集

- 来源：`NEU-CLS.rar`（东北大学钢材表面缺陷图片）
- 规模：6 类，每类 300 张，共 1800 张
- 规格：200×200 灰度图
- 类别目录：`crazing`（龟裂）、`inclusion`（夹杂）、`patches`（斑块）、
  `pitted_surface`（麻点）、`rolled-in_scale`（轧制氧化皮）、`scratches`（划痕）
- 放置方式：解压到 `data/`（原始数据体积大，不进 Git，需单独拷贝）

## 环境

- 解释器：本机 Python 3.13.5（**不创建虚拟环境**，`.python-version` 记录 3.13）
- 已装 PyTorch 2.14.0+cu132（GPU / CUDA 13.2 可用）
- 依赖库：torch、torchvision、numpy、pandas、pillow、scikit-learn、matplotlib、
  opencv-python、colorlog —— 均已安装在本地 Python 3.13.5 中，
  版本约束登记在 `pyproject.toml` 的 `dependencies` 里

## 依赖与镜像

- `requirements.txt`：9 个依赖的精确版本（含 GPU 版 `+cu132`），用于换机复现：

  ```powershell
  python -m pip install -r requirements.txt
  ```

- pip 已配置阿里镜像（用户级 `%APPDATA%\pip\pip.ini`）：
  `https://mirrors.aliyun.com/pypi/simple/`

### 防止装成 CPU 版 torch（三道防护）

阿里镜像 / PyPI 上 Windows 的 torch 轮子只有 **CPU 版**，GPU 版（`+cu132`）只存在于
`https://download.pytorch.org/whl/cu132`。pip 没有「按包指定索引」的能力，只能多个源一起看、
谁版本高选谁，所以靠记命令很容易翻车。本项目用三道防护：

| 防护 | 做法 | 挡住什么 |
|---|---|---|
| 1. 清单自带 CUDA 源 | `requirements.txt` 第一行 `--extra-index-url https://download.pytorch.org/whl/cu132` | `pip install -r requirements.txt` 不用记参数就拿到 GPU 版（PEP 440：`2.14.0+cu132 > 2.14.0`，同版本必选 GPU 构建） |
| 2. 一条命令升级 | `scripts/install_gpu_torch.ps1`：CUDA 源为主、阿里镜像补依赖，装完立刻自检 | 手动敲 `pip install -U torch` 忘了指定源 |
| 3. 装完就自检 | `scripts/check_env.py`：CPU 版返回退出码 2、CUDA 不可用返回 3 | 装错了却训练到一半才发现 |

```powershell
python scripts/check_env.py                                   # 随时体检
powershell -ExecutionPolicy Bypass -File scripts\install_gpu_torch.ps1   # 升级 GPU 版 torch
```

**残余风险（已知、无法用 pip 消除）**：若某天 PyPI 发布 `2.16.0`（CPU）而官方 CUDA 源还停在
`2.15.0+cu132`，pip 会按版本号选 CPU 版。此时第 3 道防护会以退出码 2 报错，而不是静默通过——
按提示显式指定 GPU 版本重装即可。真要「按包锁索引」，得用 uv 的 `[tool.uv.sources]`
（本项目按你的要求不建虚拟环境，未采用）。

## 项目结构

```
Engineering_Practice_in_Steel_Surface_Defect_Recognition/
├─ .git/                Git 仓库
├─ .gitignore           告诉 Git 哪些文件不要管
├─ .python-version      只有一行：3.13
├─ README.md            项目说明
├─ pyproject.toml       项目声明书（依赖、构建、镜像）
├─ requirements.txt     精确版本依赖清单（含 GPU 版 torch + CUDA 源）
├─ data/                原始数据集（不进 Git，单独拷贝解压）
├─ scripts/
│  ├─ check_env.py       环境体检（torch 是否 GPU 版、CUDA 是否可用）
│  └─ install_gpu_torch.ps1  升级 GPU 版 torch 并自检
└─ src/
   └─ steel/            项目包，全项目统一 from steel.xxx import …
      └─ __init__.py
```

## 使用

因为不建虚拟环境、包在 `src/` 下，导入 `steel` 时把 `src` 加进 `PYTHONPATH`：

```powershell
# 在项目根目录
$env:PYTHONPATH = "$PWD\src"
python -c "import steel; steel.main()"
```

或在脚本开头插入路径：

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
```

## 什么进 Git，什么不进

判断标准：能不能从别的文件重新生成。

- 进 Git：`pyproject.toml`、`requirements.txt`、代码、`README.md`、`.gitignore`、`.python-version`
- 不进 Git：`.venv`（本项目不建）、`data/`（原始数据）、`runs/`、`logs/`（运行产物）