# steel-defect · 钢材表面缺陷识别（工程化版）

东北大学 NEU-CLS 钢材表面缺陷数据集的图像分类工程实践。
章节顺序参照讲义《钢材表面缺陷识别工程实战》，但环境方案按本项目约定调整（见 [与讲义的差异](#8-与讲义的差异)）。

---

## 1. 数据集准备

| 项 | 内容 |
|---|---|
| 来源 | NEU-CLS（东北大学热轧钢带表面缺陷数据集） |
| 规模 | 6 类，每类 300 张，共 **1800** 张 |
| 规格 | **200×200×1** 单通道灰度 BMP（`PIL` 模式 `L`） |
| 位置 | `data/raw/NEU-CLS/`（已就位，1800 张 bmp + 1 个 `Thumbs.db`，共 75.2 MB） |
| Git | **不进 Git**（`.gitignore` 已排除 `data/`），换机需重新拷贝 |

实际目录是**扁平结构 + 文件名前缀**，不是按类别分子目录：

```
data/raw/NEU-CLS/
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

**原始数据只读**：`data/raw/` 里的东西永远不改、不删、不往里写；清洗和划分的结果写到
`data/processed/`。`Thumbs.db` 不用手工删——读数据的代码跳过它并在日志里说一声即可。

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
  否则中文输出在 cmd 窗口里是乱码。同时设置 `PYTHONIOENCODING=utf-8`，让重定向/管道输出
  （`> file.txt`）也是 UTF-8，而不是 Python 默认的 locale 编码（cp936）。
- 要换解释器：**只改 `scripts\py.cmd` 里的 `PY` 那一行**。

### 让 `steel` 可以直接 import

讲义靠 `uv add` 把 `src/steel` **以可编辑方式装进 `.venv`**，所以在哪都能 `import steel`。
本项目不建 `.venv`，等价做法是：`py.cmd` 启动时把 `<项目根>\src` 注入 `PYTHONPATH`。
所以下面两种写法在任何目录下都能工作，不需要手动设环境变量、也没有往全局解释器里装任何东西：

```powershell
.\scripts\py.cmd -c "import steel; print(steel.__version__)"
.\scripts\py.cmd -m steel.common.paths
```

### 在 VS Code 里也对齐 3.13.5

VS Code 的「Run Python File」走的是它自己选中的解释器，**不会经过 `py.cmd`**。本机装了 3.11 / 3.13 / 3.14
三个 Python，Python 扩展默认会挑最新的 3.14.7，于是会出现「九个库全 ×、`steel` 也没装上」的假故障。

项目里已放好工作区配置，打开文件夹即生效：

| 文件 | 作用 |
|---|---|
| `.vscode/settings.json` | `python.defaultInterpreterPath` 指向 Python313；`python.analysis.extraPaths` 含 `src`（Pylance 不标红）；终端环境注入 `PYTHONPATH`、`PYTHONIOENCODING` |
| `.vscode/launch.json` | 5 条 F5 调试配置（两个 check_env + 三个 `-m steel.common.*`），每条都显式写死 3.13.5 与 `PYTHONPATH`，不依赖当前选中的解释器 |

`python.defaultInterpreterPath` 只在「该工作区还没选过解释器」时生效。**已经选过 3.14 的话，手动切一次**：

```
Ctrl+Shift+P → Python: Select Interpreter → 选 C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe
```

切完状态栏应显示 `Python 3.13.5`。之后「Run Python File」与 F5 都会用 3.13.5，
`import steel` 也正常（终端环境里的 `PYTHONPATH` 由 settings.json 提供）。

### 环境体检（两个入口，分工不同）

| 入口 | 查什么 | 输出 |
|---|---|---|
| `check_env.py`（**项目根目录**） | 讲义版：Python 版本、`src` 是否在 `sys.path`、九个库的版本、`steel` 是否从 `src/steel` 导入 | 逐行 `√` / `×`，末行 `全部就绪 √` |
| `scripts\check_env.py` | 工程版：torch 是不是 GPU 版、CUDA 能不能用、解释器对不对 | **退出码 0~5**，可被训练脚本和 CI 判断 |

```powershell
.\scripts\py.cmd check_env.py            # 讲义版：库清单 + steel 来源
.\scripts\py.cmd scripts\check_env.py    # 工程版：GPU/CUDA + 退出码
```

工程版退出码：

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
├─ .git/                           Git 仓库
├─ .gitignore
├─ .python-version                 3.13.5
├─ README.md                       项目说明（本文件）
├─ pyproject.toml                  项目声明书（依赖、构建、镜像）
├─ requirements.txt                精确版本依赖清单（含 GPU 版 torch + CUDA 源）
├─ steel-defect.workspace          项目根目录标记（paths.py 靠它定位根，删了就找不到根）
├─ check_env.py                    讲义版自检（库清单 + steel 来源），根目录的“开关”
├─ prepare_data.py                 数据准备入口（扫描/校验/划分，整个项目只跑一次）
├─ train.py                        训练入口（一次训练 = 一个目录 + 日志 + 模型包）
├─ evaluate.py                     评估入口（只认 best.pt，在测试集上出报告与图）
├─ data/                           原始数据集，不进 Git
│  ├─ raw/NEU-CLS/                 1800 张 bmp + Thumbs.db（只读）
│  └─ processed/                   划分结果、统计量（可随时删掉重新生成）
├─ runs/                           每次训练/评估/预测一个子目录（不进 Git）
├─ logs/                           日志文件（不进 Git）
├─ scripts/
│  ├─ py.cmd                       统一解释器入口 + 注入 PYTHONPATH（唯一写死路径的地方）
│  ├─ py.ps1                       同上，PowerShell 版（转发给 py.cmd）
│  ├─ check_env.py                 工程版体检（GPU/CUDA，退出码 0~5，见第 2 节）
│  └─ install_gpu_torch.ps1        升级 GPU 版 torch 并自检
└─ src/
   └─ steel/                       项目包（零件），全项目统一 from steel.xxx import …
      ├─ __init__.py               __version__ = "1.5.0"
      ├─ common/                   公共工具箱：路径、命名、日志、性能、落盘、运行目录
      │  ├─ __init__.py
      │  ├─ paths.py               所有路径的唯一来源
      │  ├─ naming.py              运行编号 / 名字主干
      │  ├─ logger.py              彩色控制台 + 完整文件日志
      │  ├─ perf.py                计时 / 分段占比表 / FPS / 显存峰值
      │  ├─ recorder.py            csv / json 落盘
      │  └─ run_dir.py             一次运行 = 名字 + 产物目录 + 日志
      ├─ data/                     数据：类别表 + 准备 + 读取
      │  ├─ __init__.py
      │  ├─ neu.py                 类别表（全项目唯一一份）
      │  ├─ prepare.py             扫描 → 校验 → 分层划分 → mean/std → 写 csv/json
      │  └─ dataset.py             读 csv/stats → 按模型声明做变换 → DataLoader
      ├─ engine/                   训练引擎
      │  ├─ __init__.py
      │  ├─ env.py                 选设备 / 固定随机种子
      │  ├─ loops.py               训练一轮 / 评估 / 批量预测（含分段计时与混合精度）
      │  ├─ checkpoint.py          模型包 best.pt 的存读（权重 + 说明书）
      │  └─ plots.py               训练曲线 / 混淆矩阵
      └─ models/                   网络结构（零件），一种网络一个文件，放进来自动登记
         ├─ __init__.py            自动扫描本目录并 import，触发 @register_model
         ├─ __main__.py            -m steel.models 的入口：打印花名册 + 前向自检 / --bench
         ├─ registry.py            模型注册表（花名册）
         ├─ _torchvision.py        预训练网络小工具（下划线开头 → 不被当模型扫描）
         ├─ lenet.py               lenet5：输入 64×64 单通道
         ├─ simple_cnn.py          simple_cnn：输入 200×200 单通道
         ├─ steelnet.py            steelnet：4 块卷积 + BN + Dropout
         ├─ alexnet.py             alexnet
         ├─ vgg.py                 vgg11_bn / vgg16 / vgg16_bn
         ├─ googlenet.py           googlenet
         ├─ resnet.py              resnet18 / resnet34 / resnet50
         ├─ densenet.py            densenet121
         ├─ mobilenet.py           mobilenet_v2
         └─ efficientnet.py        efficientnet_b0
```

---

## 5. 包结构：零件与开关

讲义第 3 章的核心设计：把「零件」和「开关」分开。

| 类型 | 放哪 | 职责 | 怎么运行 |
|---|---|---|---|
| **零件** | `src/steel/` 包里的模块 | 只被别人 `import`，每个只管一件事 | 文件底部有 `if __name__ == "__main__":` 自检，用 `-m` 跑 |
| **开关** | 项目根目录的脚本（`check_env.py`，以后再写数据准备/训练脚本） | 读命令行参数、把零件组装起来 | `.\scripts\py.cmd xxx.py` |

**为什么分**：课上那种「既能 import 又能直接跑」的脚本，读数据、训练、画图混在一起；想换个数据源要改训练脚本，想单独测一下划分逻辑得把整个训练跑一遍。分开以后，零件能被不同的开关反复使用，也能单独自检。

`src/steel/` 按职责分子包，用到哪个建哪个（`models/`、`data/`、`engine/`、`infer/` 以后按需再加）。
项目内一律写**绝对导入** `from steel.common.paths import ROOT`，不写相对导入。

### common 工具箱（讲义第 3~5 章，已定稿 6 个文件）

| 模块 | 职责 | 关键内容 |
|---|---|---|
| `paths.py` | 所有路径的唯一来源 | `ROOT`、`DATA_DIR`、`RAW_DIR`、`NEU_RAW_DIR`、`PROCESSED_DIR`、`RUNS_DIR`、`LOGGING_DIR`；`ensure_dirs()`、`rel()` |
| `naming.py` | 给每次运行起名字 | `new_run_id()` → `20261210-110820`；`run_stem()` → `train-20261210-110820-neu-cls-steelnet` |
| `logger.py` | 日志系统 | `get_logger()`：控制台彩色（colorlog）+ 文件完整格式（含 `logger名`、`文件名:行号`、`函数名`），日志与 `runs/` 产物**同名** |
| `perf.py` | 性能记录 | `Timer`（with/装饰器双用）、`StageTimer`（分段累计 + 占比表 + GPU `sync`）、`FPSMeter`、`gpu_memory_mb`；中文表格按“汉字占 2 格”对齐 |
| `recorder.py` | 数字落盘 | `CSVRecorder`（每行立刻写盘、`utf-8-sig` 让 Excel 不乱码）、`save_json`/`load_json`（`ensure_ascii=False` 中文可读） |
| `run_dir.py` | 一次运行的起点 | `start_run("train", model=...)` → `(Run, logger)`；产物 `runs/<阶段>/<名字>/`、日志 `logs/<阶段>/<名字>.log` 同名；同秒启动自动 `-2/-3` 防撞 |

```powershell
.\scripts\py.cmd -m steel.common.paths     # 项目根目录 + 各级路径（会建好 data/processed、runs、logs）
.\scripts\py.cmd -m steel.common.naming    # 运行编号 / 名字主干
.\scripts\py.cmd -m steel.common.logger    # 写 logs/log_test/*.log 并打印；第二次调用会换新文件
.\scripts\py.cmd -m steel.common.perf      # 计时、分段占比表、FPS、显存峰值（约 6 秒）
.\scripts\py.cmd -m steel.common.recorder  # 写 runs/_selftest/demo.csv 与 summary.json
.\scripts\py.cmd -m steel.common.run_dir   # 写 runs/selftest/<名字>/hello.txt 与同名日志
```

> 自检会在 `logs/` 下留 `log_test`、`perf_test`、`selftest`，在 `runs/` 下留 `selftest`、`_selftest`，
> 都是可随时删除的产物（已被 `.gitignore` 排除）。

### models：模型注册表（讲义第 7 章）

`registry.py` 是一本「花名册」：键是模型名，值是该模型的**建模函数 + 它对输入的要求**。

```python
# 模型文件里：登记时声明它要什么样的输入
@register_model("resnet18", in_channels=3, input_size=224, mean_std="imagenet", lr=1e-4)
def build_resnet18(num_classes=6, pretrained=True, freeze=False):
    """一句话说明"""
    ...

# 用模型的地方：按名字查表，不用 if/elif
model = build_model("resnet18", 6, freeze=True)
```

| 能力 | 说明 |
|---|---|
| 登记的声明 | `in_channels`（1 灰度 / 3 彩色）、`input_size`、`mean_std`（`dataset` / `imagenet`；旧叫法 `norm` 同义，两个都收）、`lr`、`batch_size` |
| 花名册 | `MODEL_REGISTRY`（字典：名字 → `ModelInfo`）、`MODEL_REGISTRY_NAMES`（名字集合，由 `register_model` 同步维护，可 `in` 快速判断） |
| 登记时校验（写错启动就报） | 名字格式、通道只能 1/3、`norm` 只能两种、ImageNet 归一化必须 3 通道、尺寸 32~1024、`lr>0`、`batch_size≥1`、重名冲突、建模函数必须有 `num_classes` 参数 |
| `build_model(name, num_classes, for_inference=False, **options)` | 可选参数来自建模函数签名（如 `pretrained`、`freeze`），写错参数名当场报错；`for_inference=True` 自动关掉预训练权重下载 |
| `list_models()` / `get_model_info(name)` | 列出全部 / 按名字取登记信息（查不到时把可选名字一起报出来） |

### 自动登记：加一个模型文件就够了

`models/__init__.py` 被 import 时会调用 `_auto_import()`：扫描本文件夹下所有不以 `_` 开头、
也不在 `_NOT_MODELS`（目前只有 `registry`）里的模块，逐个 `import`。模块一被导入，里面的
`@register_model` 就执行，模型自动进入花名册——**新网络不用再改 `__init__.py`**。

```powershell
.\scripts\py.cmd -m steel.models                            # 花名册：输入要求/参数量/大小/lr/batch，逐个造一次喂假图
.\scripts\py.cmd -m steel.models --bench                    # 再测每个模型 CPU 单张推理耗时
.\scripts\py.cmd -m steel.models lenet5 steelnet --bench    # 只看指定的几个
```

`models/__main__.py` 就是 `-m steel.models` 的入口：它逐个 `build_model(..., for_inference=True)`
（不下载预训练权重）、喂 2 张全黑假图、断言输出是 `[2, 6]`——所以「列出来」本身就是一次可用性检查。

当前已注册 **14 个**：自己写的 3 个 + torchvision 家族的 11 个（讲义说的「七个文件、十一个名字」）。

**从零训练（1 通道，`dataset` 归一化）**

| 名字 | 声明（尺寸 / lr / batch） | 参数量 | 结构要点 |
|---|---|---|---|
| `lenet5` | 64 / 1e-3 / 64 | 61,366 | 两层 5×5 卷积 + 池化 → 自适应池化 5×5 → 400-120-84-6 |
| `simple_cnn` | 200 / 1e-3 / 32 | 23,686 | 三层 3×3 卷积（16/32/64）→ 全局平均池化 → 64→6 |
| `steelnet` | 200 / 1e-3 / 32 | 98,166 | 4 个「卷积+BN+ReLU+池化」块（16/32/64/128）→ 全局平均池化 → Dropout(0.3) → 128→6 |

**torchvision 经典网络（3 通道 224²、`imagenet` 归一化、lr 1e-4，都换掉最后的分类头）**

| 名字 | 参数量 | 文件 | 换哪一层 |
|---|---|---|---|
| `alexnet` | 57.0M | [alexnet.py](src/steel/models/alexnet.py) | `classifier[-1]` |
| `vgg11_bn` / `vgg16` / `vgg16_bn` | 128.8M / 134.3M / 134.3M | [vgg.py](src/steel/models/vgg.py) | `classifier[-1]`，batch 16 |
| `googlenet` | 5.6M | [googlenet.py](src/steel/models/googlenet.py) | `model.fc`；随机初始化时 `aux_logits=False` |
| `resnet18` / `resnet34` / `resnet50` | 11.2M / 21.3M / 23.5M | [resnet.py](src/steel/models/resnet.py) | `model.fc`（resnet50 batch 16） |
| `densenet121` | 7.0M | [densenet.py](src/steel/models/densenet.py) | `model.classifier`，batch 16 |
| `mobilenet_v3_small` | 1.5M | [mobilenet.py](src/steel/models/mobilenet.py) | `classifier[-1]`，权重约 10 MB |
| `efficientnet_b0` | 4.0M | [efficientnet.py](src/steel/models/efficientnet.py) | `classifier[-1]` |

> 参数量是按 **6 类** 输出统计的（换成 1000 类会略大）。所有 torchvision 模型都支持
> `pretrained`（是否加载 ImageNet 权重）与 `freeze`（冻结主干、只训分类头）两个可选参数。

本机 CPU 实测（`--bench`）：`lenet5` 0.9 ms/张、`steelnet` 2.2 ms/张、`simple_cnn` 2.4 ms/张。

预训练网络共用的小工具在 **`models/_torchvision.py`**（下划线开头，自动扫描会跳过）：
`load_torchvision(arch, pretrained)` 取网络并在**下载失败时降级为随机初始化**（断网也不会崩）、
`freeze_all(model)` 冻结主干、`check_freeze()` 对「冻结随机初始化的主干」发警告。
所有 ImageNet 模型统一登记成 `in_channels=3, input_size=224, norm="imagenet"`，微调学习率 `1e-4`。

### data：数据准备（讲义第 8 / 25 / 26 章）

| 文件 | 职责 |
|---|---|
| `neu.py` | **类别表，全项目唯一一份**：`CLASSES = ["Cr","In","Pa","PS","RS","Sc"]`（列表顺序即编号 0~5）、`CLASS_ZH` 中文名、`NUM_CLASSES`、`IMAGE_SIZE = 200` |
| `prepare.py` | 扫描 → 逐张校验 → 分层划分 → 只用训练集算 mean/std → 写文件，**整个项目只跑一次** |
| `dataset.py` | 读 csv/stats → 按模型声明生成预处理配置 → 两套 transform（训练带增强 / 评估不带）→ `NEUDataset` + `build_loaders` |
| `__init__.py` | 包说明 |

```powershell
.\scripts\py.cmd prepare_data.py                  # 正式跑一次：扫描/校验/划分，产物写 data/processed/
.\scripts\py.cmd prepare_data.py --seed 0         # 换一种划分（换了以后旧模型不能和新划分比）
.\scripts\py.cmd -m steel.data.prepare            # 自检：只扫描、不写文件
.\scripts\py.cmd -m steel.data.dataset            # 自检：分别按 lenet5 / resnet18 的声明取一批数据
```

`prepare_data.py` 是项目第一个「开关」：读参数 → `start_run("prepare")` 起名字/建目录/装日志 →
调用 `prepare()` → 把摘要写进 `runs/prepare/<运行名>/prepare_report.json`。**入口只负责组装，逻辑都在包里。**

`dataset.py` 的「三处工程化改动」：

1. **不再自己划分**：直接读 `data/processed/` 的 `train/val/test.csv` 与 `stats.json`；
2. **输入听模型的**：通道数、尺寸、均值方差都来自模型登记信息（`get_model_info`）——
   `lenet5` 得到 `(8,1,64,64)`、`resnet18` 得到 `(8,3,224,224)`，数据代码一行不改；
3. **预处理参数打包**：`make_preprocess()` 产出
   `{in_channels, image_size, norm, mean, std, fill}`，训练时随模型包一起保存，评估/预测原样取用，
   保证「训练时怎么处理、推理时就怎么处理」。

训练增强（仅训练集）：水平翻转 + 垂直翻转 + ±10° 旋转（空白用平均灰度填）+ 亮度/对比度 ±20% +
`RandomErasing(p=0.25)`；评估/测试只用 Resize/Normalize，无任何随机操作。

### engine：训练引擎（讲义第 9 章 · 29）

| 文件 | 职责 |
|---|---|
| `env.py` | `pick_device()`（`cuda` / `mps` / `cpu` 自动选择）、`describe_device()`（日志里写清用的哪块卡）、`set_seed()`（Python/NumPy/PyTorch/CUDA 一次性固定） |

`loops.py`（训练/评估/预测循环）、`checkpoint.py`（`best.pt` 存读）、`plots.py`（训练曲线）
讲义只有标题、尚未给出代码，等下一版再补。

本机实测：`pick_device()` → `cuda (NVIDIA GeForce RTX 4060 Laptop GPU)`；`set_seed(123)` 两次抽样结果完全一致。

`prepare()` 的产物全部落在 `data/processed/`（`data/` 不进 Git）：

| 文件 | 内容 |
|---|---|
| `train.csv` / `val.csv` / `test.csv` | 三列 `path,label,code`；`path` 相对项目根，换机器也能用 |
| `stats.json` | 训练集 `mean`/`std`、`seed`、`image_size`、`classes`、三份 `sizes`、每份 `fingerprint`、总 `split_id` |

本机实测（seed=42，7:1.5:1.5 分层）：

```text
扫描结果: 共 1800张 | Cr(龟裂)=300 In(夹杂)=300 Pa(斑块)=300 PS(麻点)=300 RS(压入氧化皮)=300 Sc(划痕)=300
读图检查：正常 1800 张，坏图 0 张
train集: 共 1260张（每类 210）   val集: 共 270张（每类 45）   test集: 共 270张（每类 45）
均值 0.5014  标准差 0.2126  划分指纹 349fd0d9b468
```

设计要点（也是讲义强调的三件事）：

- **先校验再划分**：`Thumbs.db` 在扫描阶段就被跳过并记日志；坏图在 `check_images` 里剔除；每类张数不等会警告——问题在这一步暴露，而不是训练到一半崩掉。
- **划分落盘**：以后所有模型都读同一份 csv，对比才公平；`fingerprint`/`split_id` 可以机械地判断「训练时的划分」和「评估时的划分」是不是同一份。
- **只用训练集算 mean/std**（`compute_mean_std(parts[0])`），验证集/测试集不参与，避免信息泄漏。

### 项目根目录怎么定位

`paths.py` 不写死路径，而是**往上找标记文件** `steel-defect.workspace`：

| 顺序 | 规则 |
|---|---|
| 1 | 环境变量 `STEEL_ROOT` 指向的目录（若设置了，且里面有标记文件） |
| 2 | 从 `paths.py` 所在文件夹往上找，第一个含标记文件的就是项目根 |
| 3 | 从当前工作目录往上找 |
| 4 | 都没有 → 抛 `FileNotFoundError`，并报出找过的位置 |

所以「在哪个目录运行」「用 PyCharm 还是命令行」都不影响结果。标记文件刻意**不用** `pyproject.toml`
——那是通用文件名，往上找最近的可能会悄悄找错层。**这个文件不能删、不能改名、不能挪进子文件夹。**
`paths.py` 在 import 时不建任何文件夹，要建时显式调用 `ensure_dirs()`。

---

## 6. 训练与评估（讲义第 9 章 · 30–36）

### 三个零件

| 模块 | 职责 |
|---|---|
| `engine/loops.py` | `train_one_epoch`（分段计时「取数据 / 搬到设备 / 前向 / 反向+更新」+ 混合精度）、`evaluate`、`predict_all` |
| `engine/checkpoint.py` | 自描述模型包 `best.pt`：权重 + 模型名 + 建模参数 + 类别表 + 预处理参数 + 训练来历；`weights_only=True` 安全加载 |
| `engine/plots.py` | `plot_curves`（损失/准确率）、`plot_confusion`（混淆矩阵热力图）；图内文字一律英文（matplotlib 默认字体无中文） |

### 训练：`train.py`

```powershell
.\scripts\py.cmd train.py --model simple_cnn                 # 用注册表里的推荐 lr/batch
.\scripts\py.cmd train.py --model resnet18 --epochs 10       # 默认加载 ImageNet 预训练权重
.\scripts\py.cmd train.py --model vgg16 --freeze --lr 1e-3   # 冻结主干，只训输出层
.\scripts\py.cmd train.py --model alexnet --no-pretrained    # 从零训练
.\scripts\py.cmd train.py --model resnet50 --patience 5      # 早停
```

| 开关 | 作用 |
|---|---|
| `--model` | 必填，只能是花名册里的名字（填错会列出可选项） |
| `--epochs` / `--lr` / `--batch-size` | 不写就用模型注册时的推荐值 |
| `--pretrained` / `--no-pretrained` | 是否加载 ImageNet 预训练权重（只对 torchvision 模型有效） |
| `--freeze` | 冻结主干，只训练新换上的分类头 |
| `--amp` / `--no-amp` | 混合精度；不写时有 NVIDIA 显卡就开 |
| `--patience` | 验证准确率连续 N 轮没提升就早停；0 = 不停 |
| `--workers` / `--device` / `--seed` | 读图进程数 / auto·cpu·cuda / 随机种子 |

产物（`runs/train/<运行名>/`）：`args.json`、`metrics.csv`（每轮一行，立刻落盘）、`perf.csv`（分段耗时）、`best.pt`、`curves.png`、`summary.json`。

### 评估：`evaluate.py`

```powershell
.\scripts\py.cmd evaluate.py                                   # 自动找 runs/train 下最新的 best.pt
.\scripts\py.cmd evaluate.py --ckpt runs/train/<名字>/best.pt  # 指定某一个
```

产物（`runs/eval/<运行名>/`）：`report.txt`、`per_class.csv`、`confusion_matrix.png`、
`predictions.csv`（每张图的真实/预测/概率/对错）、`summary.json`。

**两道防呆**：模型名、通道、尺寸、均值方差全从 `best.pt` 读，不用手写；
并比对 `split_id`——训练后如果重新 `prepare` 过，日志会警告「测试结果不可信」。

### 首次实测（simple_cnn，3 轮，GPU + 混合精度）

```text
epoch 1/3 | lr 1.00e-03 | train 1.6517 / 0.2889 | val 1.5528 / 0.4370 | 5.9s  ★ 保存 best.pt
epoch 2/3 | lr 7.50e-04 | train 1.4456 / 0.4841 | val 1.3876 / 0.5037 | 4.7s  ★ 保存 best.pt
epoch 3/3 | lr 2.50e-04 | train 1.3169 / 0.5468 | val 1.2975 / 0.6111 | 4.7s  ★ 保存 best.pt
最好验证准确率 0.6111（第 3 轮），总耗时 15.29 秒

测试集 270 张，推理 660.8 ms，408.6 张/秒
测试准确率 0.5926 | macro-F1 0.5980
```

分段耗时（第 1 轮）：**取数据 64.1%**、反向+更新 16.7%、前向 9.6%、验证 9.1%、搬到设备 0.4%
——瓶颈明显在数据读取（`workers=0`），这正是「先量、再改」的意义。

---

## 7. 使用

`scripts\py.cmd` 启动时已把 `<项目根>\src` 注入 `PYTHONPATH`（等价于讲义里 uv 把包「可编辑安装」进
`.venv`），所以在任何目录下 `import steel` 与 `-m steel.xxx` 都能找到 `src/` 下这一份：

```powershell
.\scripts\py.cmd -c "import steel; print(steel.__version__)"
.\scripts\py.cmd -m steel.common.paths
```

自己写的「开关」脚本里，直接用 `from steel.common.paths import ROOT` 即可。
若在 IDE 里直接运行报 `ModuleNotFoundError: steel`，把 `src` 标成源代码根目录
（PyCharm：右键 `src` → Mark Directory as → Sources Root），或改用 `py.cmd` 启动。

---

## 8. 与讲义的差异

| 讲义做法 | 本项目做法 | 原因 |
|---|---|---|
| `uv init steel-defect --python 3.12` | 包结构照搬（`src/` 布局 + 包名 `steel`），但**不建 `.venv`** | 按你的要求不建虚拟环境，直接用本机 3.13.5 |
| `uv add` 九个库，生成 `uv.lock` 与 `.venv` | 库已装在本机 3.13.5；`requirements.txt` 承担 `uv.lock` 的「精确版本」职责 | 同上；且 `uv.lock` 只对 uv 建的 venv 有意义 |
| `uv run python -m steel.common.paths` | `.\scripts\py.cmd -m steel.common.paths` | 不建 venv；`py.cmd` 注入 `PYTHONPATH=<项目根>\src`，等价于 uv 的可编辑安装 |
| 讲义第 8 章：`[tool.uv.sources]` + `pytorch-cu126` 装 GPU 版 torch | 不采用；改用 `requirements.txt` 的 `+cu132` 源 + 三道防护 | 没有 uv/.venv，`tool.uv.sources` 没有消费者；现有方案还多了退出码自检 |
| `check_env.py` 一个文件放根目录 | 两个入口：根目录讲义版（九库 + `steel` 来源）+ `scripts/check_env.py`（GPU/CUDA + 退出码 0~5） | 讲义的「√/×」人眼可读，但训练脚本和 CI 需要机器可判定的退出码 |
| `requires-python = ">=3.12"` | `">=3.13.5,<3.14"` | 解释器写死 3.13.5，同时挡掉本机默认的 3.14.7 |
| 讲义示例环境是 torch 2.15.0 / numpy 2.5.5 / pillow 13.0.0 | 本机实际 torch 2.14.0 / numpy 2.5.3 / pillow 11.3.0，`dependencies` 与本机一致 | 声明即事实，否则体检的校验没有意义 |
| 删掉 `[project.scripts]` 两行 | 同样没有该段 | 与讲义一致 |
| 数据解压到 `data/raw/`，用 `NEU_RAW_DIR = RAW_DIR / 'NEU-CLS'` | 完全一致：`data/raw/NEU-CLS/` | 与讲义一致 |
| 讲义第 22 章「经典网络的家族」列出了 googlenet / resnet / densenet / mobilenet / efficientnet 五个文件名，但正文没给代码 | 按 torchvision 标准写法补齐，凑成讲义说的「七个文件、十一个名字」 | 讲义未给的实现由本项目补，风格与 alexnet/vgg 保持一致 |
| 讲义的 `.gitignore` 用 `data/` 忽略原始数据 | 改成 `/data/`（锚定项目根） | 不加 `/` 会把源码包 `src/steel/data/` 一起忽略，数据模块根本提交不上去（讲义那条也有同样的坑） |
| 讲义 `dataset.py` 的 `build_loaders` 写死 `in_channels=3` | 改成 `in_channels=pre['in_channels']` | 与「输入听模型的」设计目标一致：lenet5 得到 1 通道、resnet18 得到 3 通道（讲义自检输出里 lenet5 是 3 通道，是硬编码导致的） |
| 讲义 `find_latest_checkpoint` 用 `split("_")[1]` 取时间（假设运行名用下划线连接） | 改用正则提取 `\d{8}-\d{6}` 再排序 | 本项目 `naming.run_stem` 用中划线连接（`train-20261214-175120-neu-cls-simple_cnn`），按 `_` 切分取不到时间，排序会退化成目录名比较 |

---

## 9. 什么进 Git，什么不进

判断标准：能不能从别的文件重新生成。

- **进 Git**：`pyproject.toml`、`requirements.txt`、`src/` 下的代码、根目录脚本（`check_env.py`）、
  `README.md`、`.gitignore`、`.python-version`、**`steel-defect.workspace`**（根目录标记，删了就定位不到根）
- **不进 Git**：`.venv`（本项目不建）、`data/`（原始数据 75 MB + 生成结果）、`runs/`、`logs/`、
  模型权重（`*.pth`、`*.pt`、`*.ckpt`、`*.onnx`、`*.safetensors`、`checkpoints/`）