@echo off
chcp 65001 >nul
title Burg Mantis [Ollama GGUF - RTX 5050]
curl -s http://127.0.0.1:11434/api/version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo Starting Ollama server in background...
    start /b "" ollama serve >nul 2>&1
    timeout /t 2 /nobreak >nul
)
echo.
echo ====================================================================
echo   BURG Q v2.0.0 - Burg Mantis GGUF running on Ollama (RTX 5050)
echo   Model: burg-mantis:latest  ^|  GGUF: F:\BurgMantis\checkpoints\final\burg-mantis-46m-q8_0.gguf
echo   Type your message below, or type /bye to exit.
echo ====================================================================
echo.
ollama run burg-mantis
pause
