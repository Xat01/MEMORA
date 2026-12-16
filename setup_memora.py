"""
MEMORA One-Click Setup

Run this once after installing Ollama. It handles everything else:
- Installs Python dependencies
- Auto-detects your Obsidian vault
- Creates .env with your vault path
- Verifies Ollama is running with the embedding model
- Runs the initial vault index

Usage:
    python setup_memora.py
"""

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"
ENV_EXAMPLE = PROJECT_ROOT / ".env.example"
REQUIREMENTS = PROJECT_ROOT / "requirements.txt"


def run(cmd, **kwargs):
    """Run a command, streaming output."""
    print(f"  $ {cmd}")
    return subprocess.run(cmd, shell=True, check=False, **kwargs)


def check_python():
    """Ensure Python 3.10+ is available."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print("ERROR: MEMORA requires Python 3.10 or newer.")
        print(f"  Found: Python {version.major}.{version.minor}.{version.micro}")
        sys.exit(1)
    print(f"OK: Python {version.major}.{version.minor}.{version.micro}")


def install_deps():
    """Install Python dependencies from requirements.txt."""
    print("\nInstalling Python dependencies (this may take a minute)...")
    result = run(f'"{sys.executable}" -m pip install -r "{REQUIREMENTS}"',
                 capture_output=True, text=True)
    if result.returncode != 0:
        print("  Retrying with --break-system-packages...")
        result = run(f'"{sys.executable}" -m pip install -r "{REQUIREMENTS}" --break-system-packages',
                     capture_output=True, text=True)
    if result.returncode != 0:
        print("WARNING: Some dependencies may not have installed cleanly.")
        print(result.stderr[-500:] if result.stderr else "")
    else:
        print("OK: Dependencies installed")


def discover_vaults():
    """Auto-detect Obsidian vaults on the system."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from memora.config import discover_obsidian_vaults
    vaults = discover_obsidian_vaults()
    return vaults


def pick_vault():
    """Let the user pick a vault, or auto-select if only one found."""
    vaults = discover_vaults()

    if not vaults:
        print("\nNo Obsidian vaults auto-detected.")
        vault_path = input("  Enter the full path to your Obsidian vault: ").strip().strip('"')
        if not vault_path:
            print("ERROR: No vault path provided. Setup aborted.")
            sys.exit(1)
        return Path(vault_path)

    if len(vaults) == 1:
        print(f"\nAuto-detected vault: {vaults[0]}")
        choice = input("  Use this vault? [Y/n]: ").strip().lower()
        if choice in ("", "y", "yes"):
            return vaults[0]

    print("\nFound multiple vaults:")
    for i, v in enumerate(vaults, 1):
        print(f"  {i}. {v}")
    choice = input("  Select a vault number (or enter a custom path): ").strip()
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(vaults):
            return vaults[idx]
    except ValueError:
        pass
    return Path(choice)


def create_env(vault_path: Path):
    """Create .env from .env.example with VAULT_PATH filled in."""
    if ENV_FILE.exists():
        print(f"\n.env already exists at {ENV_FILE}")
        overwrite = input("  Overwrite? [y/N]: ").strip().lower()
        if overwrite not in ("y", "yes"):
            print("  Keeping existing .env")
            return

    example = ENV_EXAMPLE.read_text() if ENV_EXAMPLE.exists() else ""
    import re
    pattern = r'^(#?\s*VAULT_PATH\s*=).*$'
    replacement = rf'\1"{vault_path}"'
    new_content = re.sub(pattern, replacement, example, flags=re.MULTILINE)

    if "VAULT_PATH" not in new_content:
        new_content += f'\nVAULT_PATH="{vault_path}"\n'

    ENV_FILE.write_text(new_content)
    print(f"OK: Created .env with VAULT_PATH={vault_path}")


def check_ollama():
    """Check if Ollama is running and the embedding model is available."""
    import urllib.request
    import json

    print("\nChecking Ollama...")
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
    except Exception:
        print("  Ollama is NOT running at http://localhost:11434")
        print("\n" + "=" * 60)
        print("  ACTION NEEDED: Install and start Ollama")
        print("  1. Download Ollama from https://ollama.ai")
        print("  2. Install and launch it (it runs in the background)")
        print("  3. Pull the embedding model:  ollama pull nomic-embed-text")
        print("  4. Re-run this setup script")
        print("=" * 60 + "\n")
        return False

    models = [m.get("name", "") for m in data.get("models", [])]
    print(f"  Ollama is running. Models: {', '.join(models) if models else 'none'}")

    if not any("nomic-embed-text" in m for m in models):
        print("  Pulling nomic-embed-text model (this may take a minute)...")
        result = run("ollama pull nomic-embed-text", capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            print("  WARNING: Could not pull nomic-embed-text automatically.")
            print("  Run: ollama pull nomic-embed-text")
            return False
        print("  OK: nomic-embed-text ready")
    else:
        print("  OK: nomic-embed-text already available")

    return True


def run_indexer():
    """Run the initial MEMORA indexer."""
    print("\nRunning initial vault index...")
    result = run(f'"{sys.executable}" -m memora.ingestion.indexer --full',
                 capture_output=True, text=True, cwd=str(PROJECT_ROOT),
                 timeout=300)
    if result.returncode != 0:
        print("  Indexer completed with warnings/errors:")
        print((result.stdout or "")[-1000:])
        print((result.stderr or "")[-1000:])
    else:
        print("  OK: Initial index complete")
    print((result.stdout or "")[-1500:])


def main():
    print("=" * 60)
    print("  MEMORA One-Click Setup")
    print("  (Only Ollama needs to be installed by you)")
    print("=" * 60)

    check_python()
    install_deps()
    vault_path = pick_vault()
    create_env(vault_path)

    if not check_ollama():
        print("\nSetup paused. Install Ollama, then re-run: python setup_memora.py")
        sys.exit(0)

    run_indexer()

    print("\n" + "=" * 60)
    print("  MEMORA is ready!")
    print("  Run the MCP server:  python -m memora.mcp.server")
    print("  Or use the skill commands in Claude.")
    print("=" * 60)


if __name__ == "__main__":
    main()
