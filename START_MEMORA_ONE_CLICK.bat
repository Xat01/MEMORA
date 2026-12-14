@echo off
setlocal
cd /d "%~dp0"
title Start MEMORA for Claude

set "PROJECT_DIR=%~dp0"
set "SQLITE_PATH=%PROJECT_DIR%data\memora.db"
set "CHROMA_PATH=%PROJECT_DIR%data\chromadb"
set "VAULT_PATH=C:\Users\sa595\Desktop\Cybersecurity-.-\MY Cyb"
set "OLLAMA_HOST=http://localhost:11434"
set "EMBEDDING_PROVIDER=ollama"
set "EMBEDDING_MODEL=nomic-embed-text"
set "PYTHONUNBUFFERED=1"

if not exist "%PROJECT_DIR%.venv\Scripts\python.exe" (
  echo MEMORA Python environment not found:
  echo %PROJECT_DIR%.venv\Scripts\python.exe
  echo Set up MEMORA in this folder first.
  pause
  exit /b 1
)

where ollama.exe >nul 2>&1
if errorlevel 1 (
  echo Ollama was not found. Install Ollama, then run this button again.
  pause
  exit /b 1
)

echo Checking Ollama...
powershell -NoProfile -Command "try { Invoke-RestMethod -Uri 'http://localhost:11434/api/tags' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }" >nul 2>&1
if errorlevel 1 (
  echo Starting Ollama...
  start "Ollama server" /min ollama.exe serve
)

set "OLLAMA_READY="
echo Waiting for Ollama (up to 40 seconds)...
for /L %%i in (1,1,40) do (
  powershell -NoProfile -Command "try { Invoke-RestMethod -Uri 'http://localhost:11434/api/tags' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }" >nul 2>&1
  if not errorlevel 1 set "OLLAMA_READY=1"
  if defined OLLAMA_READY goto ollama_ready
  timeout /t 1 /nobreak >nul
)

echo Ollama did not become ready. Check that Ollama is installed and running.
pause
exit /b 1

:ollama_ready
echo Checking for nomic-embed-text...
ollama list | findstr /i "nomic-embed-text" >nul
if errorlevel 1 (
  echo Downloading nomic-embed-text. This can take a few minutes...
  ollama pull nomic-embed-text
  if errorlevel 1 (
    echo Could not download nomic-embed-text.
    pause
    exit /b 1
  )
) else (
  echo nomic-embed-text is already installed.
)

echo Loading the embedding model into Ollama...
powershell -NoProfile -Command "$body = @{ model = 'nomic-embed-text'; input = 'MEMORA startup warmup'; keep_alive = '10m' } | ConvertTo-Json -Compress; Invoke-RestMethod -Uri 'http://localhost:11434/api/embed' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 300 | Out-Null"
if errorlevel 1 (
  echo Ollama could not load the embedding model. See the error above.
  pause
  exit /b 1
)

if exist "%LOCALAPPDATA%\Programs\Claude\Claude.exe" (
  echo Opening Claude Desktop...
  start "" "%LOCALAPPDATA%\Programs\Claude\Claude.exe"
) else (
  echo Opening the installed Claude app...
  start "" explorer.exe "shell:AppsFolder\Claude_pzs8sxrjxfjjc!Claude"
)

echo Ollama and nomic-embed-text are ready.
echo Claude starts MEMORA through its mcpServers configuration.
timeout /t 5

