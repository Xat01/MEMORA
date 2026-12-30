# MEMORA V2 (Rust — Standalone Single Binary)

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)

> **Zero-daemon, zero-venv persistent memory for AI apps — zero-bloat hooks + built-in 4-tool MCP.**

`memora-rs` compiles to one standalone **`~6.5 MB`** executable (`memora` / `memora.exe`) with bundled SQLite FTS5, zero-copy `mmap` local embeddings (`minishlab/potion-base-8M`), and a tiny built-in stdio MCP server (`memora mcp`) for Claude Desktop. No Python virtualenv, no Docker, no Ollama server, no ChromaDB, and no mandatory Obsidian setup.

---

## New-User Setup Guide (2 Steps — Zero Manual CLI Afterward)

### 1. Download (or Install) the Binary
- **Prebuilt (recommended, no Rust needed):** download the latest archive for Windows x64, macOS (`arm64` / `x64`), or Linux x64 from **[GitHub Releases](https://github.com/Xat01/MEMORA/releases/latest)**, extract it, and run `.\memora.exe setup` (`./memora setup` on macOS/Linux) from that folder.
- **From source (requires Rust 1.88+):**
  ```bash
  git clone https://github.com/Xat01/MEMORA.git && cd MEMORA/memora-rs
  cargo install --path .
  ```
  *Installs `memora` into `~/.cargo/bin` (already on `PATH`) so you never hunt inside `target/release/` and configs keep working even if you delete the clone. (Prefer `cargo build --release`? The binary is at `target/release/memora.exe` / `target/release/memora`.)*

### 2. Run One Command From Any Folder: `memora setup`
```powershell
# Preview exact diffs & target DB (writes nothing):
memora setup --dry-run

# Auto-detects installed apps, shows diff, creates .bak backups, asks [y/N],
# initializes ~/.memora/memora.db, and caches potion-base-8M once (offline after):
memora setup

# Optional: index an existing Obsidian vault / Markdown folder at the same time
# (remembered for future hooks & protects captured/* notes automatically):
memora setup --vault "C:\path\to\your\notes"
```

| Flag | Global Path (default) | Project Path (`--project <dir>`) | Mechanism |
| --- | --- | --- | --- |
| `--claude` | `~/.claude/settings.json` | `<dir>/.claude/settings.json` | `SessionStart` (`index`) + `UserPromptSubmit` (`recall --from-hook --budget 400`) |
| `--claude-desktop` | `claude_desktop_config.json` *(std + Win MSIX)* | *(global only — skipped with `--all --project`)* | Built-in 4-tool stdio `memora mcp` (`recall`, `save`, `index`, `handoff`) |
| `--codex` | `~/.codex/AGENTS.md` | `<dir>/AGENTS.md` | Managed `<!-- MEMORA:START/END -->` block |
| `--opencode` | `~/.config/opencode/AGENTS.md` | `<dir>/AGENTS.md` | Managed `<!-- MEMORA:START/END -->` block *(deduped with `--codex`)* |
| `--antigravity` | `~/.gemini/config/GEMINI.md` | `<dir>/GEMINI.md` | Managed `<!-- MEMORA:START/END -->` block |
| `--gemini` | `~/.gemini/GEMINI.md` | `<dir>/GEMINI.md` | Managed `<!-- MEMORA:START/END -->` block *(deduped with `--antigravity`)* |
| `--cursor` | `<cwd>/.cursor/rules/memora.mdc` *(if `.cursor/` exists)* | `<dir>/.cursor/rules/memora.mdc` | `alwaysApply: true` rule |

> **Upgrading from Python V1?** `memora setup` automatically replaces legacy `memora-server.exe` / `uv run memora mcp` in `claude_desktop_config.json` (leaving a timestamped `.bak` backup) and alerts Antigravity users if a legacy `mcpServers.memora` entry exists in `~/.gemini/config/mcp_config.json`.

After setup, your AI apps invoke `memora` automatically using the exact absolute binary path — no manual CLI commands needed during chats.

---

## Python V1 vs. Rust V2

| Dimension | Rust V2 (`memora-rs/`, Recommended) | Python V1 (Legacy / Full MCP Suite) |
| --- | --- | --- |
| **Install & Runtime** | Single `6.45 MB` binary (zero deps) | Python + `uv`/venv + 68 packages |
| **Embeddings** | Built-in `mmap` `potion-base-8M` (zero daemon) | External `ollama serve` or OpenAI API |
| **Storage** | 1 file: `~/.memora/memora.db` (`3.17 MB`*) | 2 stores: SQLite + ChromaDB (`23.8 MB`*) |
| **Agent Interface** | Hooks + rules + built-in 3-tool MCP (`~250 tokens`) | 12 MCP tools (`~2,000+` schema tokens/turn) |
| **Cold Hybrid Recall** | **`108 ms`** (`32 ms` `--fast` BM25)* | `~3,100 ms` (`349 ms` BM25-only)* |
| **Extras** | Core `index`, `save`, `recall`, `setup` | Graph UI, contradictions, lenses, diff, resurfacing |

*\*Measured on a real 107-note / 1,251-chunk vault on Windows.*

### Setup Comparison Screenshots

**Rust V2 (Single Binary · Hooks + 3-Tool MCP · Zero Ollama)**
![Rust V2 Setup](../docs/images/setup-rust-v2.png)

**Python V1 (Virtualenv · Ollama · MCP Server)**
![Python V1 Setup](../docs/images/setup-python-v1.png)

---

## CLI Quick Reference

| Command | Description |
| --- | --- |
| `memora index [--dir <path>] [--full] [--no-embed]` | Incremental SHA-256 index + pending vector backfill |
| `memora save "<text>" [--title <t>] [--tags a,b] [--source <s>] [--repo <r>\|--no-repo]` | Write plain `.md` note (auto-tagged with git repo) and index immediately |
| `memora handoff save --goal <g> --next <n> [--decisions <d>] [--blockers <b>] [--source <s>]` | Capture git-anchored handoff capsule before switching AI apps |
| `memora handoff show [--repo <r>] [--any] [--budget 400]` | Show latest handoff for the current repo (or any repo) |
| `memora recall "<query>" [--budget 400] [--k 5] [--fast\|--hybrid] [--repo <r>\|--global]` | Token-budgeted recall with active-repo boost (`--from-hook` reads Claude stdin JSON) |
| `memora mcp [--db <path>] [--dir <path>]` | Run built-in 4-tool stdio MCP server (`recall`, `save`, `index`, `handoff`) |
| `memora doctor [--project <dir>] [--json]` | Check DB integrity, offline embeddings, all 7 app configs, and active git handoff |
| `memora setup [--vault <dir>] [--claude] [--claude-desktop] [--codex] [--cursor] [--antigravity] [--gemini] [--opencode] [--all]` | Auto-detect apps (when no flag given), preview diff, `.bak` backups & `[y/N]` |

---

## License

MIT License — see [LICENSE](LICENSE) for full text.
