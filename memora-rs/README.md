# MEMORA V2 (Rust — Standalone Single Binary)

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)

> **Zero-daemon, zero-venv, zero-MCP persistent memory for AI coding agents.**

`memora-rs` compiles to one standalone **`~6.45 MB`** executable (`memora` / `memora.exe`) with bundled SQLite FTS5 and zero-copy `mmap` local embeddings (`minishlab/potion-base-8M`). No Python virtualenv, no Docker, no Ollama server, no ChromaDB, and no mandatory Obsidian setup.

---

## New-User Setup Guide (3 Steps — Zero Manual CLI Afterward)

### 1. Build (or Grab) the Binary
```bash
cd memora-rs
cargo build --release
# Output: target/release/memora.exe (Windows) or target/release/memora (macOS/Linux)
```

### 2. Index Your Notes Once
```powershell
# Default folder (~/.memora/notes — auto-created):
memora.exe index

# Or point directly at an existing Obsidian vault / Markdown folder:
memora.exe index --dir "C:\path\to\your\notes"
```
- On the first run, `memora` auto-downloads `minishlab/potion-base-8M` (~30 MB) **once** into `~/.memora/models/` (or reuses an existing Hugging Face cache). Everything runs **100% offline** after that.
- If you are offline without a cached model (or pass `--no-embed`), keyword search (FTS5 BM25) works immediately and vectors backfill automatically on the next run.

### 3. Wire Your AI App(s) Once
```powershell
# Preview every change first (writes nothing):
memora.exe setup --all --dry-run

# Pick only the apps you use (prompts [y/N] and creates timestamped .bak backups):
memora.exe setup --claude --codex --antigravity --opencode --cursor
```

| Flag | Global Path (default) | Project Path (`--project <dir>`) | Mechanism |
| --- | --- | --- | --- |
| `--claude` | `~/.claude/settings.json` | `<dir>/.claude/settings.json` | `SessionStart` (`index`) + `UserPromptSubmit` (`recall --from-hook --budget 400`) |
| `--codex` | `~/.codex/AGENTS.md` | `<dir>/AGENTS.md` | Managed `<!-- MEMORA:START/END -->` block |
| `--opencode` | `~/.config/opencode/AGENTS.md` | `<dir>/AGENTS.md` | Managed `<!-- MEMORA:START/END -->` block (deduped with `--codex`) |
| `--antigravity` | `~/.gemini/config/GEMINI.md` | `<dir>/GEMINI.md` | Managed `<!-- MEMORA:START/END -->` block |
| `--cursor` | `<cwd>/.cursor/rules/memora.mdc` | `<dir>/.cursor/rules/memora.mdc` | `alwaysApply: true` rule |

After setup, your AI apps invoke `memora` automatically using the exact absolute binary path — no manual CLI commands needed during chats.

---

## Python V1 vs. Rust V2

| Dimension | Rust V2 (`memora-rs/`, Recommended) | Python V1 (Legacy / Full MCP Suite) |
| --- | --- | --- |
| **Install & Runtime** | Single `6.45 MB` binary (zero deps) | Python + `uv`/venv + 68 packages |
| **Embeddings** | Built-in `mmap` `potion-base-8M` (zero daemon) | External `ollama serve` or OpenAI API |
| **Storage** | 1 file: `~/.memora/memora.db` (`3.17 MB`*) | 2 stores: SQLite + ChromaDB (`23.8 MB`*) |
| **Agent Interface** | Hooks / rules (zero MCP schema bloat) | 12 MCP tools (~2,000+ schema tokens/turn) |
| **Cold Hybrid Recall** | **`108 ms`** (`32 ms` `--fast` BM25)* | `~3,100 ms` (`349 ms` BM25-only)* |
| **Extras** | Core `index`, `save`, `recall`, `setup` | Graph UI, contradictions, lenses, diff, resurfacing |

*\*Measured on a real 107-note / 1,251-chunk vault on Windows.*

### Setup Comparison Screenshots

**Rust V2 (Single Binary · Zero-MCP · Zero Ollama)**
![Rust V2 Setup](../docs/images/setup-rust-v2.png)

**Python V1 (Virtualenv · Ollama · MCP Server)**
![Python V1 Setup](../docs/images/setup-python-v1.png)

---

## CLI Quick Reference

| Command | Description |
| --- | --- |
| `memora index [--dir <path>] [--full] [--no-embed]` | Incremental SHA-256 index + pending vector backfill |
| `memora save "<text>" [--title <t>] [--tags a,b] [--source <s>]` | Write plain `.md` note under `captured/` and index immediately |
| `memora recall "<query>" [--budget 400] [--k 5] [--fast\|--hybrid]` | Token-budgeted recall for prompt injection (`--from-hook` reads Claude stdin JSON) |
| `memora setup [--claude] [--codex] [--cursor] [--antigravity] [--opencode] [--all]` | Safe setup with diff preview, `.bak` backups, and `[y/N]` confirmation |

---

## License

MIT License — see [LICENSE](LICENSE) for full text.
