# 与 py.cmd 等价的 PowerShell 入口，供 PowerShell / PyCharm 终端使用。
#
# 解释器路径只写在 scripts\py.cmd 里，本文件不重复保存路径：
# 它只是把参数原样转发给 py.cmd，再把退出码原样传出去。
#
# 用法（项目根目录）：
#     .\scripts\py.ps1 scripts\check_env.py
#     .\scripts\py.ps1 -m pip install -r requirements.txt
#     .\scripts\py.ps1 -c "import steel; steel.main()"
#
# 注意：本文件故意不声明 param 块。若有 param 块，PowerShell 会把 -c、-m
# 当成自己的参数名并报「找不到参数」；没有 param 块时，所有参数都原样进 $args。

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$launcher = Join-Path $PSScriptRoot 'py.cmd'
if (-not (Test-Path -LiteralPath $launcher)) {
    [Console]::Error.WriteLine("[py] 找不到 $launcher")
    exit 9
}

& $launcher @args
exit $LASTEXITCODE