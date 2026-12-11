@echo off
chcp 65001 >nul
title TritonCryoEM v0.1.0 - Friend 1-Click GPU Benchmark
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap_windows.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [错误] 测试过程中出现异常，请截图此窗口发给朋友排查~
    pause
    exit /b %ERRORLEVEL%
)
echo.
echo 测试已完成！结果压缩包已在弹出的 results_out 文件夹中，按任意键关闭此窗口...
pause >nul
