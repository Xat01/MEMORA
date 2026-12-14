#!/usr/bin/env python3
"""
MEMORA One-Click Launcher
=========================
Double-click this (or run `python start_memora.py`) and everything happens:

  1. Checks Python
  2. Installs Python dependencies
  3. Detects Ollama (or starts it if installed but not running)
  4. Pulls the nomic-embed-text embedding model
  5. Auto-detects your Obsidian vault
  6. Creates .env with your vault path
  7. Runs the initial vault index
  8. Starts the MEMORA MCP server

The only thing you need to install yourself is Ollama (https://ollama.ai).
"""

import os
import sys
import subprocess
import time
import urllib.request
import urllib.error
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"
REQUIREMENTS = PROJECT_ROOT / "requirements.txt"
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "nomic-embed-text"

# Preferred Obsidian vault path (your real vault, not test fixtures)
PREFERRED_VAULT = Path(r"C:\Users\sa595\Desktop\Cybersecurity-.-\MY Cyb")


def log(msg):
    print(f"[memora] {msg}")


def run(cmd, check=True, capture=False, timeout=None):
    """Run a shell command, optionally capturing output."""
    log(f"$ {cmd}")
    result = subprocess.run(
        cmd, shell=True,
        capture_output=capture,
        text=True,
        timeout=timeout,
    )
    if check and result.returncode != 0:
        log(f"ERROR: command failed (exit {result.returncode})")
        if capture and result.stderr:
            log(result.stderr[-1000:])
        sys.exit(1)
    return result


def check_python():
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        log(f"ERROR: Python 3.10+ required, found {version.major}.{version.minor}")
        sys.exit(1)
    log(f"Python {version.major}.{version.minor}.{version.micro} OK")


def install_deps():
    log("Installing Python dependencies (may take a minute)...")
    run(f'"{sys.executable}" -m pip install -r "{REQUIREMENTS}" --break-system-packages',
        capture=True, timeout=300)
    log("Dependencies installed")


def ollama_running():
    """Check if Ollama server is responding."""
    try:
        req = urllib.request.Request(f"{OLLAMA_HOST}/api/tags")
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def start_ollama():
    """Start Ollama server in the background."""
    log("Starting Ollama server...")
    subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Wait up to 40 seconds
    for _ in range(40):
        if ollama_running():
            log("Ollama server started")
            return True
        time.sleep(1)
    log("WARNING: Ollama did not respond in time — it may still be starting")
    return False


def ensure_ollama():
    """Make sure Ollama is installed and running."""
    # Check if ollama CLI exists
    result = subprocess.run(["where", "ollama"], capture_output=True, text=True, shell=True)
    if result.returncode != 0:
        result = subprocess.run(["which", "ollama"], capture_output=True, text=True)
        if result.returncode != 0:
            log("ERROR: Ollama not found.")
            log("  Install it from: https://ollama.ai")
            log("  Then re-run this script.")
            sys.exit(1)
    log("Ollama CLI found")

    if not ollama_running():
        if not start_ollama():
            log("WARNING: Could not confirm Ollama is running — continuing anyway")
    else:
        log("Ollama server already running")


def pull_model():
    """Pull the embedding model if not already present."""
    log(f"Checking for model '{OLLAMA_MODEL}'...")
    try:
        req = urllib.request.Request(f"{OLLAMA_HOST}/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
        models = [m.get("name", "") for m in data.get("models", [])]
        if any(OLLAMA_MODEL in m for m in models):
            log(f"Model '{OLLAMA_MODEL}' already available")
            return
    except Exception:
        pass

    log(f"Pulling model '{OLLAMA_MODEL}' (may take a minute)...")
    run(f"ollama pull {OLLAMA_MODEL}", capture=True, timeout=300)
    log(f"Model '{OLLAMA_MODEL}' ready")


def discover_vaults():
    """Auto-detect Obsidian vaults using MEMORA's own discovery logic."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from memora.config import discover_obsidian_vaults
    return discover_obsidian_vaults()


def pick_vault():
    vaults = discover_vaults()

    # If the preferred vault exists, use it by default
    if PREFERRED_VAULT.exists() and (PREFERRED_VAULT / ".obsidian").exists():
        log(f"Using preferred vault: {PREFERRED_VAULT}")
        return PREFERRED_VAULT

    if not vaults:
        log("No Obsidian vault auto-detected.")
        if PREFERRED_VAULT.exists():
            log(f"Preferred vault found at {PREFERRED_VAULT} (no .obsidian detected)")
            choice = input("  Use this vault anyway? [y/N]: ").strip().lower()
            if choice in ("y", "yes"):
                return PREFERRED_VAULT
        vp = input("  Enter full path to your Obsidian vault: ").strip().strip('"')
        if not vp:
            log("ERROR: No vault path provided.")
            sys.exit(1)
        return Path(vp)

    if len(vaults) == 1:
        log(f"Auto-detected vault: {vaults[0]}")
        choice = input("  Use this vault? [Y/n]: ").strip().lower()
        if choice in ("", "y", "yes"):
            return vaults[0]

    log("Found multiple vaults:")
    for i, v in enumerate(vaults, 1):
        marker = " (preferred)" if v == PREFERRED_VAULT else ""
        log(f"  {i}. {v}{marker}")
    choice = input("  Select vault number (or custom path): ").strip()
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(vaults):
            return vaults[idx]
    except ValueError:
        pass
    return Path(choice)


def create_env(vault_path: Path):
    if ENV_FILE.exists():
        log(f".env already exists at {ENV_FILE}")
        overwrite = input("  Overwrite? [y/N]: ").strip().lower()
        if overwrite not in ("y", "yes"):
            log("Keeping existing .env")
            return

    example = PROJECT_ROOT / ".env.example"
    if example.exists():
        content = example.read_text()
    else:
        content = "# MEMORA Configuration\n"

    import re
    # Replace or set VAULT_PATH (no quotes — config parser handles Path coercion)
    pattern = r'^(#?\s*VAULT_PATH\s*=).*$'
    replacement = rf'\1{vault_path}'
    new_content = re.sub(pattern, replacement, content, flags=re.MULTILINE)

    if "VAULT_PATH" not in new_content:
        new_content += f'\nVAULT_PATH="{vault_path}"\n'

    # Ensure Ollama settings
    for key, val in [
        ("EMBEDDING_PROVIDER", "ollama"),
        ("EMBEDDING_MODEL", OLLAMA_MODEL),
        ("EMBEDDING_DIMENSIONS", "768"),
        ("OLLAMA_HOST", OLLAMA_HOST),
    ]:
        if not re.search(rf'^{key}\s*=', new_content, flags=re.MULTILINE):
            new_content += f"\n{key}={val}"

    ENV_FILE.write_text(new_content)
    log(f".env created with VAULT_PATH={vault_path}")


def run_indexer():
    log("Running initial vault index...")
    run(f'"{sys.executable}" -m memora.ingestion.indexer --full',
        cwd=str(PROJECT_ROOT), capture=True, timeout=300)
    log("Indexing complete")


def start_mcp_server():
    log("Starting MEMORA MCP server...")
    # Start in background so this script can exit
    subprocess.Popen(
        [sys.executable, "-m", "memora.mcp.server"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    log("MCP server started (running in background)")


def main():
    print("=" * 60)
    print("  MEMORA One-Click Launcher")
    print("=" * 60)
    print()

    check_python()
    install_deps()
    ensure_ollama()
    pull_model()

    vault_path = pick_vault()
    create_env(vault_path)

    run_indexer()
    start_mcp_server()

    print()
    print("=" * 60)
    print("  MEMORA is running!")
    print(f"  Vault:     {vault_path}")
    print(f"  Ollama:    {OLLAMA_HOST} ({OLLAMA_MODEL})")
    print("  MCP Server: started in background")
    print("=" * 60)
    print()
    print("You can now use MEMORA skill commands in Claude.")


if __name__ == "__main__":
    main()
