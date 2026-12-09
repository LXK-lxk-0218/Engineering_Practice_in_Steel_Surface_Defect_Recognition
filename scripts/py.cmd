@echo off
rem ============================================================
rem  Single entry point for this project's interpreter:
rem  hard-coded local CPython 3.13.5.
rem
rem  To change the interpreter, change ONLY the PY line below.
rem  py.ps1, README, check_env.py and install_gpu_torch.ps1 all
rem  obtain the interpreter from here -- never duplicate the path.
rem
rem  Usage (from the project root):
rem      scripts\py.cmd scripts\check_env.py
rem      scripts\py.cmd -m pip install -r requirements.txt
rem      scripts\py.cmd -c "import steel; steel.main()"
rem
rem  Why not bare "python":
rem      on this machine PATH resolves "python" to 3.11.9 and the
rem      "py" launcher defaults to 3.14.7. Neither is this project's
rem      environment (3.11.9 does not even have torch installed).
rem      This file guarantees every call lands on 3.13.5.
rem
rem  NOTE: keep this file pure ASCII. A .cmd file is read by cmd.exe
rem  in the OEM code page (936 here), so UTF-8 Chinese comments get
rem  mis-decoded and can be executed as commands.
rem ============================================================
setlocal
set "PY=C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe"

if not exist "%PY%" (
    echo [py] interpreter not found: %PY% 1>&2
    echo [py] fix the PY line in scripts\py.cmd 1>&2
    exit /b 9
)

rem check_env.py forces UTF-8 on stdout. In a CP936 cmd window that shows up
rem as mojibake, so switch the console to UTF-8 for the child process and put
rem the previous code page back afterwards (chcp is session-wide, not per-proc).
for /f "tokens=2 delims=:" %%a in ('chcp') do set "OLDCP=%%a"
chcp 65001 >nul 2>&1

"%PY%" %*
set "RC=%ERRORLEVEL%"

if defined OLDCP chcp%OLDCP% >nul 2>&1
exit /b %RC%