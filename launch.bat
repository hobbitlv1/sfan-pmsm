@echo off
REM Automatic one-command setup and reproduction launcher for SFAN v3d (Windows).
REM Examples:
REM   launch.bat
REM   launch.bat verify
REM   launch.bat eval
REM   launch.bat train --mode quick
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist ".sfan-therm" (
    echo [launch] Creating virtual environment in .sfan-therm ...
    python -m venv --prompt sfan-therm .sfan-therm
    if errorlevel 1 exit /b 1
)

call ".sfan-therm\Scripts\activate.bat"

if not exist ".sfan-therm\.sfan_installed" (
    echo [launch] Installing SFAN dependencies ...
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python -m pip install --no-deps -e .
    if errorlevel 1 exit /b 1
    type nul > ".sfan-therm\.sfan_installed"
)

if "%~1"=="" (
    python reproduce.py all
) else (
    python reproduce.py %*
)
