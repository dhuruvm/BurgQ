@echo off
chcp 65001 >nul
title Burg Mantis — Live Monitored Ollama Chat ^& Benchmark [RTX 5050]
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
curl -s http://127.0.0.1:11434/api/version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    start /b "" ollama serve >nul 2>&1
    timeout /t 2 /nobreak >nul
)
I:\QNN\.venv-cuda\Scripts\python.exe -u I:\QNN\projects\burgq_omni\eval_ollama_cmd.py %*
set EXIT_CODE=%ERRORLEVEL%
echo.
echo Live Ollama chat benchmark finished (exit code %EXIT_CODE%). Closing window in 5 seconds...
timeout /t 5 /nobreak >nul
exit /b %EXIT_CODE%
