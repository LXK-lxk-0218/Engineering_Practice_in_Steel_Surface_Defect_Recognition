# steel-defect · 钢材表面缺陷识别（工程化版）

东北大学 NEU-CLS 钢材表面缺陷数据集的图像分类工程实践。
章节顺序参照讲义《钢材表面缺陷识别工程实战》，但环境方案按本项目约定调整（见 [与讲义的差异](#6-与讲义的差异)）。

---

## 1. 数据集准备

| 项 | 内容 |
|---|---|
| 来源 | NEU-CLS（东北大学热轧钢带表面缺陷数据集） |
| 规模 | 6 类，每类 300 张，共 **1800** 张 |
| 规格 | **200×200×1** 单通道灰度 BMP（`PIL` 模式 `L`） |
| 位置 | `data/NEU-CLS/`（已就位，1800 张 bmp + 1 个 `Thumbs.db`，共 75.2 MB） |
| Git | **不进 Git**（`.gitignore` 已排除 `data/`），换机需重新拷贝 |

实际目录是**扁平结构 + 文件名前缀**，不是按类别分子目录：

```
data/NEU-CLS/
├─ Cr_1.bmp … Cr_300.bmp      龟裂
├─ In_1.bmp … In_300.bmp      夹杂
├─ Pa_1.bmp … Pa_300.bmp      斑块
├─ PS_1.bmp … PS_300.bmp      麻点
├─ RS_1.bmp … RS_300.bmp      氧化铁皮压入
├─ Sc_1.bmp … Sc_300.bmp      划痕
└─ Thumbs.db                  Windows 缩略图缓存，不是图片，必须排除
```

**类别编号照下表手写，不要用 `sorted()` 自动生成**——按字典序 `PS` 会排到 `Pa` 前面，编号就全错了：

| 编号 | 前缀 | 中文名 | 张数 |
|---|---|---|---|
| 0 | `Cr` | 龟裂 | 300 |
| 1 | `In` | 夹杂 | 300 |
| 2 | `Pa` | 斑块 | 300 |
| 3 | `PS` | 麻点 | 300 |
| 4 | `RS` | 氧化铁皮压入 | 300 |
| 5 | `Sc` | 划痕 | 300 |

> 因为「扁平 + 前缀」而不是「一类别一子目录」，`torchvision.datasets.ImageFolder` 在这里**直接用不了**，
> 必须自己按 `文件名.split("_")[0]` 建「路径 → 编号」索引。

---

## 2. 环境：解释器写死为本地 Python 3.13.5

**这台机器上有三个 Python，只有第三个是本项目环境：**

| 命令 | 实际解析到 | 能用吗 |
|---|---|---|
| `python` | 3.11.9（`...\Programs\Python\Python311\python.exe`） | ❌ 没装 torch |
| `py` | 3.14.7（启动器默认版本） | ❌ 不是本项目环境 |
| **`scripts\py.cmd`** | **3.13.5**（`...\Programs\Python\Python313\python.exe`，以 `py.cmd` 里的 `PY` 为准） | ✅ 唯一正确入口 |

所以本项目**不使用裸 `python`**：解释器路径只写死在一处 —— `scripts\py.cmd` 的 `PY` 变量，
其余所有地方（`scripts\py.ps1`、`scripts\install_gpu_torch.ps1`、`README`）都从它取，不重复保存路径。

```powershell
.\scripts\py.cmd  -c "import sys; print(sys.executable)"   # cmd 用户可去掉开头的 .\
.\scripts\py.ps1  -c "import sys; print(sys.executable)"   # PowerShell 用户（等价）
```

- `scripts\py.ps1` 只是把参数原样转发给 `py.cmd`，并原样传出退出码；它故意不声明 `param` 块，
  否则 `-c`、`-m` 会被 PowerShell 当成自身参数名而报错。
- `.cmd` 文件必须是纯 ASCII：`cmd.exe` 按 OEM 代码页（本机 936）读取批处理文件，
  UTF-8 中文注释会被误解码甚至被当成命令执行。中文说明一律写在 `.ps1` / `.md` / `.py` 里。
- `py.cmd` 运行时会临时把控制台代码页切成 65001（UTF-8），跑完再还原成原来的 936——
  否则 `check_env.py` 输出的中文在 cmd 窗口里是乱码。这是控制台级别的开关，只在该进程期间生效。
- 要换解释器：**只改 `scripts\py.cmd` 里的 `PY` 那一行**。

### 环境体检

```powershell
.\scripts\py.cmd scripts\check_env.py
```

| 退出码 | 含义 | 怎么修 |
|---|---|---|
| 0 | 解释器正确 + GPU 版 torch + CUDA 可用 | — |
| 1 | 没装 torch / torchvision | `.\scripts\py.cmd -m pip install -r requirements.txt` |
| 2 | 装成了 CPU 版 | `powershell -ExecutionPolicy Bypass -File scripts\install_gpu_torch.ps1` |
| 3 | 是 GPU 版，但 CUDA 不可用 | 检查显卡驱动是否支持 CUDA 13.x |
| 4 | torch 装了但加载失败（DLL 缺失等） | 装 VC++ 运行库 / 更新驱动 |
| 5 | 解释器不是 3.13（多半直接敲了 `python`） | 改用 `.\scripts\py.cmd ...` |

本机实测：Python 3.13.5 · torch 2.14.0+cu132 · torchvision 0.29.2+cu132 ·
CUDA 13.2 · RTX 4060 Laptop / 8.0 GiB / 算力 8.9 · 退出码 0。

---

## 3. 依赖与镜像

九个库各管什么（讲义第 4 节的清单，本项目完全一致）：

| 库 | 管什么 |
|---|---|
| `torch`、`torchvision` | 训练与模型、图像变换 |
| `numpy`、`pandas` | 数组运算、表格与结果汇总 |
| `pillow` | 读图（BMP → 张量） |
| `scikit-learn` | 分层划分、评价指标 |
| `matplotlib` | 画图（类别分布、样本、增强效果） |
| `opencv-python` | 视频 / 摄像头 / 在图上画结果 |
| `colorlog` | 彩色日志 |

### 复现清单

`requirements.txt` 锁定 9 个依赖的精确版本（含 GPU 版 `+cu132`），用于换机复现：

```powershell
.\scripts\py.cmd -m pip install -r requirements.txt
```

pip 已配置阿里镜像（用户级 `%APPDATA%\pip\pip.ini`）：`https://mirrors.aliyun.com/pypi/simple/`。

> 讲义用 `uv add` 生成 `uv.lock` 来锁精确版本；本项目不建 `.venv`，`requirements.txt` 就是
> 对应物——两者都满足「精确版本可复现」，只是实施工具不同。

### 防止装成 CPU 版 torch（三道防护）

阿里镜像 / PyPI 上 Windows 的 torch 轮子只有 **CPU 版**，GPU 版（`+cu132`）只存在于
`https://download.pytorch.org/whl/cu132`。pip 没有「按包指定索引」的能力，只能多个源一起看、
谁版本高选谁，所以靠记命令很容易翻车。本项目用三道防护：

| 防护 | 做法 | 挡住什么 |
|---|---|---|
| 1. 清单自带 CUDA 源 | `requirements.txt` 第一行 `--extra-index-url https://download.pytorch.org/whl/cu132` | `pip install -r requirements.txt` 不用记参数就拿到 GPU 版（`==2.14.0+cu132` 是硬钉，装不到就直接失败，不会静默降级成 CPU 版） |
| 2. 一条命令升级 | `scripts/install_gpu_torch.ps1`：CUDA 源为主、阿里镜像补依赖，装完立刻自检 | 手动敲 `pip install -U torch` 忘了指定源 |
| 3. 装完就自检 | `scripts/check_env.py`：CPU 版返回退出码 2、CUDA 不可用返回 3、用错解释器返回 5 | 装错了却训练到一半才发现 |

```powershell
.\scripts\py.cmd scripts\check_env.py                                   # 随时体检
powershell -ExecutionPolicy Bypass -File scripts\install_gpu_torch.ps1  # 升级 GPU 版 torch
```

**残余风险（已知、无法用 pip 消除）**：若某天 PyPI 发布 `2.16.0`（CPU）而官方 CUDA 源还停在
`2.15.0+cu132`，pip 会按版本号选 CPU 版。此时第 3 道防护会以退出码 2 报错，而不是静默通过——
按提示显式指定 GPU 版本重装即可。真要「按包锁索引」，得用 uv 的 `[tool.uv.sources]`
（本项目按你的要求不建虚拟环境，未采用）。

**另一条没被护住的路径**：`pip install -e .`（按 `pyproject.toml` 的 `torch>=2.14.0` 装）
会从阿里镜像拿 CPU 版 `2.14.0`，三道防护一道都不触发。**本项目不要用这条命令**，
装依赖一律走 `requirements.txt`。

---

## 4. 项目结构

```
Engineering_Practice_in_Steel_Surface_Defect_Recognition/
├─ .git/                Git 仓库
├─ .gitignore           告诉 Git 哪些文件不要管
├─ .python-version      只有一行：3.13.5
├─ README.md            项目说明（本文件）
├─ pyproject.toml       项目声明书（依赖、构建、镜像）
├─ requirements.txt     精确版本依赖清单（含 GPU 版 torch + CUDA 源）
├─ data/                原始数据集，不进 Git
│  └─ NEU-CLS/          1800 张 bmp + Thumbs.db
├─ scripts/
│  ├─ py.cmd            统一解释器入口（全项目唯一写死路径的地方）
│  ├─ py.ps1            同上，PowerShell 版（转发给 py.cmd）
│  ├─ check_env.py      环境体检（退出码 0~5，见第 2 节）
│  └─ install_gpu_torch.ps1  升级 GPU 版 torch 并自检
└─ src/
   └─ steel/            项目包，全项目统一 from steel.xxx import …
      └─ __init__.py
```

---

## 5. 使用

因为不建虚拟环境、包在 `src/` 下，导入 `steel` 时把 `src` 加进 `PYTHONPATH`：

```powershell
# 在项目根目录
$env:PYTHONPATH = "$PWD\src"
.\scripts\py.cmd -c "import steel; steel.main()"
```

或在脚本开头插入路径：

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
```

---

## 6. 与讲义的差异

| 讲义做法 | 本项目做法 | 原因 |
|---|---|---|
| `uv init steel-defect --python 3.12` | 包结构照搬（`src/` 布局 + 包名 `steel`），但**不建 `.venv`** | 按你的要求不建虚拟环境，直接用本机 3.13.5 |
| `uv add` 九个库，生成 `uv.lock` 与 `.venv` | 库已装在本机 3.13.5；`requirements.txt` 承担 `uv.lock` 的「精确版本」职责 | 同上；且 `uv.lock` 只对 uv 建的 venv 有意义 |
| `requires-python = ">=3.12"` | `">=3.13.5,<3.14"` | 解释器写死 3.13.5，同时挡掉本机默认的 3.14.7 |
| 讲义示例环境是 torch 2.15.0 / numpy 2.5.5 / pillow 13.0.0 | 本机实际 torch 2.14.0 / numpy 2.5.3 / pillow 11.3.0，`dependencies` 与本机一致 | 声明即事实，否则 `check_env.py` 的校验没有意义 |
| 删掉 `[project.scripts]` 两行 | 同样没有该段 | 与讲义一致 |
| 数据「解压到 `data/`」 | 数据放在 `data/NEU-CLS/`（扁平 + 前缀） | 保留一层命名目录，便于以后换数据集 |

---

## 7. 什么进 Git，什么不进

判断标准：能不能从别的文件重新生成。

- **进 Git**：`pyproject.toml`、`requirements.txt`、`code`、`README.md`、`.gitignore`、`.python-version`
- **不进 Git**：`.venv`（本项目不建）、`data/`（原始数据 75 MB）、`runs/`、`logs/`（运行产物）、
  模型权重（`*.pth`、`*.pt`、`*.ckpt`、`*.onnx`、`*.safetensors`、`checkpoints/`）