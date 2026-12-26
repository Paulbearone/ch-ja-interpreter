@echo off
chcp 65001 >nul
title 中日同传
cd /d "%~dp0"
echo.
echo   正在启动中日同传，请稍候...
echo   首次启动需要加载模型，约 20 秒。
echo.
"%~dp0runtime\python\python.exe" "%~dp0app\launch.py"
if errorlevel 1 pause
