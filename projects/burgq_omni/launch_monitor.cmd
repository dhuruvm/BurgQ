@echo off
chcp 65001 >nul
title Burg Mantis Live Monitor [F:\BurgMantis]
set TEMP=F:\BurgMantis\.tmp
set TMP=F:\BurgMantis\.tmp
set PYTHONUNBUFFERED=1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d I:\QNN
I:\QNN\.venv-cuda\Scripts\python.exe I:\QNN\projects\burgq_omni\monitor.py --run-dir F:\BurgMantis %*
pause
