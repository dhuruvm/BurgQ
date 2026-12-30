@echo off
chcp 65001 >nul
title Burg Mantis Chat ^& Web Research Agent [F:\BurgMantis]
set TEMP=F:\BurgMantis\.tmp
set TMP=F:\BurgMantis\.tmp
set PYTHONUNBUFFERED=1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d I:\QNN
if exist "F:\BurgMantis\checkpoints\final\model.safetensors" (
    I:\QNN\.venv-cuda\Scripts\python.exe I:\QNN\projects\burgq_omni\agent.py --checkpoint F:\BurgMantis\checkpoints\final %*
) else (
    I:\QNN\.venv-cuda\Scripts\python.exe I:\QNN\projects\burgq_omni\agent.py --checkpoint F:\BurgMantis\checkpoints\latest %*
)
pause
