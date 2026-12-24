@echo off
title Sonolith - Acoustic Edge Classifier
echo ================================================================================
echo   Sonolith - Edge Acoustic TinyML Classifier
echo ================================================================================
echo.

where python >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python is not installed or not in PATH!
    echo.
    echo Please install Python 3.10+ from:
    echo   https://www.python.org/downloads/
    echo Make sure to check [Add Python to PATH] during installation.
    echo.
    pause
    exit /b 1
)

python "%~dp0launcher.py"
if %ERRORLEVEL% neq 0 (
    echo.
    echo An error occurred during launch.
    pause
)
