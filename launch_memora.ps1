# =========================================================================
# MEMORA One-Click Launcher (Windows PowerShell)
# Double-click START_MEMORA.bat — everything else happens automatically.
# =========================================================================

$ErrorActionPreference = "Continue"
$PROJECT_ROOT = Split-Path -Parent $MyInvocation.MyCommand.Definition
if (-not $PROJECT_ROOT) { $PROJECT_ROOT = $PWD }

Write-Host "`n==========================================" -ForegroundColor Cyan
Write-Host "  MEMORA One-Click Setup & Launch" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

# ---- 1. Find Python (try multiple ways, no PATH needed) ----
Write-Host "`n[1/7] Finding Python..." -ForegroundColor Yellow
$python = $null

# Try 'py' launcher (comes with Python on Windows)
try { $py = py -3 --version 2>$null; if ($py) { $python = "py" } } catch {}

# Try 'python'
if (-not $python) {
    try { $p = python --version 2>$null; if ($p) { $python = "python" } } catch {}
}

# Try common install paths
if (-not $python) {
    $paths = @(
        "$env:LOCALAPPDATA\Programs\Python\Python*\python.exe",
        "C:\Python*\python.exe",
        "$env:ProgramFiles\Python*\python.exe"
    )
    foreach ($pat in $paths) {
        $found = Get-ChildItem -Path $pat -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) { $python = $found.FullName; break }
    }
}

if (-not $python) {
    Write-Host "ERROR: Python not found on this machine." -ForegroundColor Red
    Write-Host "Please install Python from https://python.org and re-run this.`n" -ForegroundColor Red
    pause
    exit 1
}
Write-Host "OK: Found Python at $python" -ForegroundColor Green

# ---- 2. Install Python dependencies ----
Write-Host "`n[2/7] Installing Python dependencies..." -ForegroundColor Yellow
& $python -m pip install -r "$PROJECT_ROOT\requirements.txt" --break-system-packages 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "WARNING: pip had issues, trying without --break-system-packages..." -ForegroundColor Yellow
    & $python -m pip install -r "$PROJECT_ROOT\requirements.txt" 2>$null
}
Write-Host "OK: Dependencies ready." -ForegroundColor Green

# ---- 3. Ensure Ollama is running ----
Write-Host "`n[3/7] Checking Ollama..." -ForegroundColor Yellow

function Test-Ollama {
    try {
        $resp = Invoke-WebRequest -Uri "http://localhost:11434/api/tags" -TimeoutSec 3 -ErrorAction Stop
        return $resp.StatusCode -eq 200
    } catch { return $false }
}

if (-not (Test-Ollama)) {
    # Try to find ollama.exe
    $ollama = $null
    try { $o = Get-Command ollama -ErrorAction SilentlyContinue; if ($o) { $ollama = "ollama" } } catch {}
    if (-not $ollama) {
        $ollamaPaths = @(
            "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe",
            "C:\Program Files\Ollama\ollama.exe",
            "$env:ProgramFiles(x86)\Ollama\ollama.exe"
        )
        foreach ($pat in $ollamaPaths) {
            if (Test-Path $pat) { $ollama = $pat; break }
        }
    }

    if (-not $ollama) {
        Write-Host "ERROR: Ollama not found." -ForegroundColor Red
        Write-Host "Install it from https://ollama.ai, then re-run this launcher.`n" -ForegroundColor Red
        pause
        exit 1
    }

    Write-Host "Starting Ollama server..." -ForegroundColor Yellow
    Start-Process $ollama -ArgumentList "serve" -WindowStyle Hidden
    # Wait up to 40 seconds
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Seconds 1
        if (Test-Ollama) { break }
    }
    if (-not (Test-Ollama)) {
        Write-Host "WARNING: Ollama may still be starting. Continuing anyway..." -ForegroundColor Yellow
    } else {
        Write-Host "OK: Ollama server running." -ForegroundColor Green
    }
} else {
    Write-Host "OK: Ollama already running." -ForegroundColor Green
}

# ---- 4. Pull embedding model ----
Write-Host "`n[4/7] Preparing embedding model (nomic-embed-text)..." -ForegroundColor Yellow
try {
    $tags = Invoke-WebRequest -Uri "http://localhost:11434/api/tags" -TimeoutSec 5 -ErrorAction Stop | ConvertFrom-Json
    $hasModel = $tags.models | Where-Object { $_.name -like "*nomic-embed-text*" }
    if (-not $hasModel) {
        Write-Host "Pulling nomic-embed-text (may take a minute)..." -ForegroundColor Yellow
        ollama pull nomic-embed-text 2>$null
        Write-Host "OK: Model ready." -ForegroundColor Green
    } else {
        Write-Host "OK: Model already available." -ForegroundColor Green
    }
} catch {
    Write-Host "WARNING: Could not check/pull model automatically." -ForegroundColor Yellow
    Write-Host "Run: ollama pull nomic-embed-text" -ForegroundColor Yellow
}

# ---- 5. Auto-detect vault and create .env ----
Write-Host "`n[5/7] Configuring vault path..." -ForegroundColor Yellow

$vaultPath = & $python -c "
import sys
sys.path.insert(0, r'$PROJECT_ROOT')
from memora.config import discover_obsidian_vaults
vaults = discover_obsidian_vaults()
if not vaults:
    print('NO_VAULT_FOUND')
elif len(vaults) == 1:
    print(str(vaults[0]))
else:
    for i, v in enumerate(vaults, 1):
        print(f'{i}::{v}')
" 2>$null

if ($vaultPath -eq "NO_VAULT_FOUND" -or -not $vaultPath) {
    Write-Host "No vault auto-detected." -ForegroundColor Yellow
    $vaultPath = Read-Host "Enter full path to your Obsidian vault"
    if (-not $vaultPath) {
        Write-Host "ERROR: No vault path provided." -ForegroundColor Red
        pause
        exit 1
    }
} elseif ($vaultPath -match "^(\d+)::(.+)$") {
    $choice = $matches[1]
    $allVaults = & $python -c "
import sys
sys.path.insert(0, r'$PROJECT_ROOT')
from memora.config import discover_obsidian_vaults
for v in discover_obsidian_vaults():
    print(str(v))
" 2>$null
    $vaultList = $allVaults -split "`n"
    $vaultPath = $vaultList[$choice - 1]
    Write-Host "Selected vault: $vaultPath" -ForegroundColor Green
} else {
    Write-Host "Auto-detected vault: $vaultPath" -ForegroundColor Green
}

# Write .env
$envContent = @"
# MEMORA Configuration (auto-generated by One-Click Launcher)
VAULT_PATH="$vaultPath"
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_DIMENSIONS=768
OLLAMA_HOST=http://localhost:11434
CHROMA_PATH=./data/chromadb
SQLITE_PATH=./data/memora.db
CHUNK_SIZE=512
CHUNK_OVERLAP=50
DEFAULT_SEARCH_K=10
HYBRID_RRF_K=60
MCP_TRANSPORT=stdio
LOG_LEVEL=INFO
"@
$envContent | Out-File -FilePath "$PROJECT_ROOT\.env" -Encoding utf8
Write-Host "OK: .env created." -ForegroundColor Green

# ---- 6. Run initial index ----
Write-Host "`n[6/7] Running initial vault index..." -ForegroundColor Yellow
& $python -m memora.ingestion.indexer --full 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "WARNING: Indexer had some issues (check output above)." -ForegroundColor Yellow
} else {
    Write-Host "OK: Indexing complete." -ForegroundColor Green
}

# ---- 7. Start MCP server ----
Write-Host "`n[7/7] Starting MEMORA MCP server..." -ForegroundColor Yellow
Start-Process $python -ArgumentList "-m memora.mcp.server" -WorkingDirectory $PROJECT_ROOT -WindowStyle Normal
Write-Host "OK: MCP server started in new window." -ForegroundColor Green

Write-Host "`n==========================================" -ForegroundColor Cyan
Write-Host "  MEMORA is running!" -ForegroundColor Green
Write-Host "  Vault:      $vaultPath" -ForegroundColor Green
Write-Host "  Ollama:     http://localhost:11434" -ForegroundColor Green
Write-Host "  MCP Server: started (keep window open)" -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "`nYou can now use MEMORA skill commands in Claude.`n" -ForegroundColor Cyan

pause
