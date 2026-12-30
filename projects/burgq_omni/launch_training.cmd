@echo off
chcp 65001 >nul
title Burg Mantis Trainer [RTX 5050 CUDA - Saving to F:\BurgMantis]
if not exist "F:\BurgMantis\.tmp" mkdir "F:\BurgMantis\.tmp"
if not exist "F:\BurgMantis\.cache\hf" mkdir "F:\BurgMantis\.cache\hf"
set HF_HOME=F:\BurgMantis\.cache\hf
set HF_DATASETS_CACHE=F:\BurgMantis\.cache\hf\datasets
set HF_TOKEN_PATH=F:\BurgMantis\.cache\hf\token
set TEMP=F:\BurgMantis\.tmp
set TMP=F:\BurgMantis\.tmp
set PYTHONUNBUFFERED=1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d I:\QNN
echo.
echo ====================================================================
echo   BURG Q v2.0.0 - Burg Mantis From-Scratch Training [RTX 5050 CUDA]
echo   Model Save Path: F:\BurgMantis  ^|  HF Auth: Configured
echo ====================================================================
echo.
I:\QNN\.venv-cuda\Scripts\python.exe -u I:\QNN\projects\burgq_omni\train_burgq_omni.py --run-dir F:\BurgMantis %*
echo.
echo Trainer process exited with code %ERRORLEVEL%.
pause
