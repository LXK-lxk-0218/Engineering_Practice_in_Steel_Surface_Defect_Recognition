# 安装 / 升级 GPU 版 torch + torchvision，并立刻校验结果。
#
# 背景：阿里镜像和 PyPI 上的 Windows torch 轮子是 CPU 版，GPU 版（+cu132）只在官方源。
#      pip 没有“按包指定索引”的能力，只能两个源一起看、谁版本高选谁，
#      所以极端情况下（官方源还没发布新版本时）仍可能装到 CPU 版。
#      本脚本装完马上调用 check_env.py 校验，装错会大声报错，不会静默通过。
#
# 用法（项目根目录）：
#     powershell -ExecutionPolicy Bypass -File scripts\install_gpu_torch.ps1
#     可选：-Python <解释器路径>；默认从 scripts\py.cmd 取，
#           那里是全项目唯一写死解释器的地方，本文件不再存第二份路径。

param(
    [string]$Python = ''
)

$ErrorActionPreference = 'Stop'

# ---- 解释器：统一向 py.cmd 要，避免路径重复维护 ----
if (-not $Python) {
    $launcher = Join-Path $PSScriptRoot 'py.cmd'
    if (-not (Test-Path -LiteralPath $launcher)) {
        Write-Host "找不到统一入口：$launcher" -ForegroundColor Red
        exit 1
    }
    $Python = (& $launcher -c "import sys; print(sys.executable)" 2>$null | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $Python -or -not (Test-Path -LiteralPath $Python)) {
        Write-Host "无法从 scripts\py.cmd 取得解释器路径" -ForegroundColor Red
        exit 1
    }
}

$cudaIndex = 'https://download.pytorch.org/whl/cu132'
$aliyun    = 'https://mirrors.aliyun.com/pypi/simple/'

if (-not (Test-Path $Python)) {
    Write-Host "找不到 Python 解释器：$Python" -ForegroundColor Red
    exit 1
}

Write-Host "==> 解释器：$Python"
Write-Host "==> GPU 源：$cudaIndex"
Write-Host "==> 依赖源：$aliyun"
Write-Host ""

& $Python -m pip install --upgrade --index-url $cudaIndex --extra-index-url $aliyun torch torchvision
if ($LASTEXITCODE -ne 0) {
    Write-Host "pip 安装失败，退出码 $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "==> 校验安装结果" -ForegroundColor Cyan
& $Python (Join-Path $PSScriptRoot 'check_env.py')
$code = $LASTEXITCODE

if ($code -ne 0) {
    Write-Host ""
    Write-Host "安装结果不是 GPU 版（退出码 $code）。" -ForegroundColor Red
    Write-Host "可能原因：官方 CUDA 源还没有比镜像更新的版本，pip 选了镜像上的 CPU 版。" -ForegroundColor Yellow
    Write-Host "处理：显式指定版本重装，例如" -ForegroundColor Yellow
    Write-Host "  & `"$Python`" -m pip install --force-reinstall --no-deps --index-url $cudaIndex torch torchvision" -ForegroundColor Yellow
    exit $code
}

Write-Host "已完成：GPU 版 torch 就绪。" -ForegroundColor Green
exit 0