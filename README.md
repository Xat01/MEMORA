<div align="center">

![MEMORA V2 — Local-First Persistent Memory for AI Coding Agents](docs/images/memora-banner.png)

[![Rust V2](https://img.shields.io/badge/Rust%20V2-6.45%20MB%20binary-10b981?style=flat-square&logo=rust)](memora-rs/README.md)
[![SQLite FTS5](https://img.shields.io/badge/Storage-Single%20SQLite%20DB-06b6d4?style=flat-square&logo=sqlite)](#architecture)
[![Zero Ollama](https://img.shields.io/badge/Embeddings-Zero%20Ollama%20%2F%20mmap-22c55e?style=flat-square)](#benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-e2e8f0?style=flat-square)](LICENSE)

**Your AI forgets everything the moment you close a chat. MEMORA fixes that in one binary — no cloud, no Ollama, no Python venv. Zero-bloat hooks + optional built-in 4-tool MCP.**

[Quickstart](#-60-second-setup) · [Why MEMORA](#-why-memora) · [Benchmarks](#-real-benchmarks) · [Supported Apps](#-works-automatically-in-7-ai-apps) · [V2 vs V1](#-rust-v2-vs-python-v1) · [Architecture](#-under-the-hood) · [Python V1](#-python-v1-full-mcp-suite)

</div>

---

## 🧠 Why MEMORA?

Most "AI memory" tools make you trade one pain for another: heavy Docker stacks, background Ollama servers, fragile Python venvs, or 12+ MCP tool schemas silently eating **~2,000–3,000 tokens on every turn**.

MEMORA V2 (`memora-rs/`) takes the opposite path:
- **One portable `6.45 MB` binary** — SQLite FTS5 is bundled directly inside `memora.exe` / `memora`. No Python, no Node, no Docker.
- **Zero-daemon semantic search** — Distilled `minishlab/potion-base-8M` embeddings run straight from a zero-copy `mmap` file. Auto-caches once (~30 MB), runs **100% offline forever after**.
- **Plain Markdown stays yours** — Notes live as readable `.md` files in `~/.memora/notes/` (or your existing Obsidian vault). Never locked in, never uploaded.
- **Zero-bloat hooks + built-in 4-tool MCP** — Hooks inject only the top **~400 relevant tokens** in `~100 ms`; GUI apps like Claude Desktop get a tiny built-in `memora mcp` server (`recall`, `save`, `index`, `handoff`).
- **Cross-agent handoffs & diagnostics (`v2.1`)** — `memora handoff save` / `show` anchors goal/next-step state to git repo, branch, `HEAD`, and dirty files; `memora recall` auto-boosts the active repo; `memora doctor` checks DB, model cache, and all 7 wired apps.

---

## 🚀 60-Second Setup

**Option A — Prebuilt binary (no Rust required):** download the latest archive for Windows, macOS (`arm64` / `x64`), or Linux from **[GitHub Releases](https://github.com/Xat01/MEMORA/releases/latest)**, extract it, and run `.\memora.exe setup` (`./memora setup` on macOS/Linux) inside that folder.

**Option B — Build from source (requires Rust 1.88+):**
```bash
git clone https://github.com/Xat01/MEMORA.git && cd MEMORA/memora-rs
cargo install --path .
```
*Installs `memora` permanently into `~/.cargo/bin` (on `PATH`) — safe even if you delete the cloned folder afterward. (Prefer `cargo build --release`? Run `.\target\release\memora.exe` instead.)*

Then run **one command from any folder** — zero manual CLI afterward:
```powershell
# Preview every change first (writes nothing):
memora setup --dry-run

# Auto-detects installed AI apps, previews diffs, creates .bak backups, asks [y/N],
# initializes ~/.memora/memora.db, and caches potion-base-8M once (offline after):
memora setup

# Optional: point directly at an existing Obsidian vault / Markdown folder
# (remembered automatically for future hooks & protects captured/* notes):
memora setup --vault "C:\path\to\your\notes"
```

> Full guide & flags: **[memora-rs/README.md](memora-rs/README.md)** · Offline without a cached model? Add `--no-embed` — BM25 keyword search works immediately and vectors backfill on your next online run.
> **Upgrading from Python V1?** `memora setup` automatically replaces legacy `memora-server.exe` / `uv run memora mcp` in `claude_desktop_config.json` (with a `.bak` backup) and alerts Antigravity users if a legacy `mcpServers.memora` entry remains in `~/.gemini/config/mcp_config.json`.

---

## 🔌 Works Automatically in 7 AI Apps

| Flag | Global Config (default) | Project Config (`--project <dir>`) | How It Fires |
| --- | --- | --- | --- |
| `--claude` | `~/.claude/settings.json` | `<dir>/.claude/settings.json` | `SessionStart` (`index`) + `UserPromptSubmit` (`recall --from-hook --budget 400`) |
| `--claude-desktop` | `claude_desktop_config.json` *(std + Win MSIX)* | *(global only — skipped with `--all --project`)* | Built-in 4-tool stdio `memora mcp` (`recall`, `save`, `index`, `handoff`) |
| `--codex` | `~/.codex/AGENTS.md` | `<dir>/AGENTS.md` | Managed `<!-- MEMORA:START/END -->` block |
| `--opencode` | `~/.config/opencode/AGENTS.md` | `<dir>/AGENTS.md` | Managed `<!-- MEMORA:START/END -->` block *(deduped with `--codex`)* |
| `--antigravity` | `~/.gemini/config/GEMINI.md` | `<dir>/GEMINI.md` | Managed `<!-- MEMORA:START/END -->` block |
| `--gemini` | `~/.gemini/GEMINI.md` | `<dir>/GEMINI.md` | Managed `<!-- MEMORA:START/END -->` block *(deduped with `--antigravity`)* |
| `--cursor` | `<cwd>/.cursor/rules/memora.mdc` *(only if `.cursor/` exists)* | `<dir>/.cursor/rules/memora.mdc` | `alwaysApply: true` rule |

Every `setup` edit is **transparent and safe**: prints a surgical diff (`preserve_order`), strips JSONC comments safely (preserving URLs & escapes), creates a timestamped `.bak` backup before modifying existing files, prompts `[y/N]`, and writes the **absolute binary path** so GUI apps never hit `ENOENT`.

---

## 📊 Real Benchmarks

Measured on a real **107-note / 1,251-chunk** Obsidian vault on Windows (cold subprocess, zero warm daemon):

| Metric | Python V1 (`Ollama` / `ONNX` + ChromaDB) | Rust V2 (`mmap` `potion-base-8M` + SQLite) | Improvement |
| --- | ---: | ---: | --- |
| **Cold Hybrid Recall** | `3,078 ms` | **`108 ms`** | **28× faster** *(32× w/ raw mmap)* |
| **Cold BM25 Recall (`--fast`)** | `349 ms` | **`32 ms`** | **11× faster** |
| **Storage Footprint** | `23.8 MB` (2 stores) | **`3.17 MB`** (1 file) | **7.5× smaller** |
| **Embed All 1,251 Chunks (CPU)** | `61.8 s` (ONNX) | **`0.30 s`** | **~200× faster** |
| **Paraphrase Recall (Hit@5)** | `62.5%` (BM25-only) | **`100.0%` (8/8)** | **+37.5 pts** |

---

## ⚔️ Rust V2 vs. Python V1

Pick **Rust V2** for fast daily agent memory across coding tools. Keep **Python V1** if you want the full MCP server, semantic browser graph, contradiction scanner, lenses, or knowledge diff.

**Rust V2 — Single Binary · Hooks + 3-Tool MCP · Zero Ollama:**
![MEMORA Rust V2 Setup](docs/images/setup-rust-v2.png)

**Python V1 — Virtualenv · Ollama · 12 MCP Tools:**
![MEMORA Python V1 Setup](docs/images/setup-python-v1.png)

---

## 🏗 Under the Hood

```text
Plain Markdown Notes (~/.memora/notes or Obsidian vault)
          │
          ▼
  UTF-8-Safe Chunker + SHA-256 Incremental Diff
          │
     ┌────┴──────────────────────────────────┐
     ▼                                       ▼
Single memora.db (WAL, Bundled SQLite)   Zero-Copy mmap Model2Vec
• files & chunks metadata                • minishlab/potion-base-8M
• chunks_fts (FTS5 + Porter stem)        • 256-dim L2-norm f32 BLOBs
• chunk_vectors (ON DELETE CASCADE)      • offline auto-backfill queue
     │                                       │
     └───────────────────┬───────────────────┘
                         ▼
       BM25-Weighted RRF (1.5 / (60+r) + 1.0 / (60+r))
                         │
                         ▼
       memora recall --budget 400  →  Claude / Codex / Antigravity / OpenCode / Cursor
```

---

<details>
<summary><h2>🐍 Python V1 (Full MCP Suite — Legacy Setup & Features)</h2></summary>

Python V1 remains intact on `master` for users who want MCP-native tooling alongside the Rust V2 core.

**Install & Quickstart:**
```bash
uv tool install git+https://github.com/Xat01/MEMORA.git@TestRe   # or: uv venv && uv pip install -e .
uv run memora init --vault "C:\path\to\Obsidian\Vault"
ollama serve && uv run memora pull-model                          # or configure EMBEDDING_PROVIDER=openai / none
uv run memora ingest && uv run memora doctor
```

**MCP Config (`claude_desktop_config.json` / Cursor):**
```json
{
  "mcpServers": {
    "memora": {
      "command": "uv",
      "args": ["--directory", "C:\\path\\to\\MEMORA", "run", "memora", "mcp"],
      "env": { "VAULT_PATH": "C:\\path\\to\\Obsidian\\Vault", "PYTHONUNBUFFERED": "1" }
    }
  }
}
```

**V1 Exclusive Features:** `memora lenses` (`research`, `code-review`, `journaling`, `decision-log`) · `memora contradictions` · `memora diff --since 2w` · `memora resurface` · `memora graph` (semantic browser graph) · `memora backlinks` · `memora secrets` (CI-ready credential scanner) · `memora watch` · full answer provenance. See [docs/INSTALLATION.md](docs/INSTALLATION.md) and [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

</details>

---

<div align="center">

Built for developers who got tired of babysitting virtualenvs and embedding daemons.

**[MIT License](LICENSE)** · Made by [Xat01](https://github.com/Xat01) & contributors

</div>
