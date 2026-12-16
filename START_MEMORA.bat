@echo off
:: MEMORA One-Click Launcher
:: Double-click this. Everything happens automatically.
:: (Only manual step ever: install Python and Ollama once)

cd /d "%~dp0"

:: Use PowerShell to run the launcher
powershell -ExecutionPolicy Bypass -File "%~dp0launch_memora.ps1"

pause
