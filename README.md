# MEMORA

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)

> **Local-First Persistent Memory Infrastructure for AI Agents**

MEMORA is an open-source, model-independent memory infrastructure that enables AI agents to maintain persistent, searchable knowledge across sessions using Retrieval-Augmented Generation (RAG) with plain Markdown notes as the single source of truth.

## ⚡ Two Editions: Rust V2 vs. Python V1

| Edition | Best For | Runtime | Storage | Cold Hybrid Recall |
| --- | --- | --- | --- | --- |
| **[Rust V2 (`memora-rs/`)](memora-rs/README.md)** *(Recommended)* | Fast daily memory in Claude Code, Codex, Antigravity, OpenCode & Cursor | Single `6.45 MB` binary (no venv, no Ollama) | 1 file: `memora.db` (`3.17 MB`) | **`108 ms`** (`32 ms` `--fast`) |
| **Python V1** *(Below)* | Full MCP suite, Obsidian graph UI, contradictions, lenses & knowledge diff | Python + venv + Ollama / OpenAI API | SQLite + ChromaDB (`23.8 MB`) | `~3,100 ms` |

**Rust V2 Setup — Zero-MCP Single Binary:**
![MEMORA Rust V2 Setup](docs/images/setup-rust-v2.png)

**Python V1 Setup — Full MCP Server:**
![MEMORA Python V1 Setup](docs/images/setup-python-v1.png)

> New to MEMORA? Start with the **[3-step Rust V2 Setup Guide](memora-rs/README.md#new-user-setup-guide-3-steps--zero-manual-cli-afterward)**. Continue below for Python V1 docs.

---

## ✨ Features

- **Obsidian Markdown as Source of Truth** — Your notes are never modified or altered during indexing.
- **Dual Storage & Hybrid Search** — SQLite for metadata and BM25 keyword search (FTS5), paired with ChromaDB for semantic vector embeddings via Reciprocal Rank Fusion (RRF).
- **High-Performance Batch Engine** — High-throughput indexing with SQLite WAL mode and native batch embedding generation (Ollama `/api/embed` & OpenAI batching).
- **Instant MCP Handshake (<10ms)** — Lazy-loads storage drivers on tool execution, guaranteeing instant detection and connection in Claude Desktop and other MCP clients.
- **Flexible Inference & Embeddings** — Built-in support for:
  - **Local Ollama** (e.g. `nomic-embed-text`, `mxbai-embed-large`) — 100% private and offline.
  - **OpenAI-compatible APIs** (OpenAI `text-embedding-3-small`, OpenRouter, Together AI, Fireworks, Azure OpenAI).
  - **Self-hosted inference** (vLLM, LiteLLM, text-embeddings-inference, LM Studio).
  - **Custom providers** via Python subclassing.
- **Embedding-Free Mode** - Set `EMBEDDING_PROVIDER=none` to run with zero ML dependencies: pure BM25 keyword search via SQLite FTS5. Works on any machine - no Ollama, no GPU, no API keys. Perfect for Raspberry Pi, CI, or minimal setups.
- **Memory Lenses** - Pre-configured search views (`--lens research`, `--lens code-review`, `--lens journaling`, `--lens decision-log`) that filter by tags, boost relevant categories, and re-weight keyword vs semantic scores. One vault, multiple personalities.
- **Contradiction Detection** - `memora contradictions` scans your vault for notes that likely conflict (negation flips, opposing terms, numeric mismatches) and surfaces them with confidence scores. Works in both embedding and keyword-only modes.
- **Query-Aware Reranking** - Optional `--rerank lexical` boosts results whose content actually matches your query terms (exact, early-position, and phrase matches). Zero dependencies; optional neural cross-encoder used automatically if `sentence-transformers` is installed.
- **Knowledge Diff** - `memora diff --since 2w` is a changelog for your *knowledge*, not your files: what's new, what changed, what vanished, which contradictions appeared or got resolved, which notes superseded which. Snapshot mode and time-window mode; also available to AI agents via the `knowledge_diff` MCP tool.
- **Memory Resurfacing** - Human memory decays without reinforcement; note stores don't. Every note's *memory strength* decays with an exponential half-life (default 90d). `memora resurface` pulls high-value, high-staleness notes back into attention — ranked by staleness × importance, superseded notes excluded. Also exposed to AI agents via the `resurface_memories` MCP tool ("ask me if these are still true").
- **Answer Provenance** - Every search result carries a trust trail: source file, index time, embedding model, supersession lineage (`--prov` on CLI; automatically on `search_memory` / `get_context` via MCP). AI agents see exactly where each answer came from — including whether a note was superseded or flagged in a contradiction.
- **Semantic Graph View** - `memora graph` renders your vault as an interactive knowledge graph in the browser — edges are *semantic similarity* (via ChromaDB ANN, Rust-backed HNSW), not just wikilinks. Works in BM25-only mode using keyword-overlap edges.
- **Wikilinks & Backlinks** - MEMORA parses Obsidian `[[links]]` (aliases, headings, folders, embeds) at index time and stores them alongside the semantic index. `memora backlinks "Note"` shows which notes link to it and which it links to, with broken-link detection. These are the edges *you* wrote — a real Obsidian link graph, not just similarity.
- **Full MCP Feature Parity** - Desktop AI agents (Claude Desktop, Cursor, any MCP client) get everything the CLI has: `search_memory` accepts `lens` and `rerank` params, plus new `list_lenses` and `find_contradictions` tools. If you only ever use MEMORA through your AI assistant, nothing is missing.
- **Optional Rust Accelerator** - Install the `chunker_rs` wheel (`pip install chunker_rs`) for a 2-3x faster indexer on large vaults. Outputs are byte-identical to the Python chunker; MEMORA silently falls back when it's absent. Disable anytime with `MEMORA_DISABLE_RUST=1`.
- **Incremental Indexing** - Fast hashing detects added, modified, and deleted notes; only processes what changed.
- **Zero-Dependency Watch Mode** - `memora watch` keeps the index fresh automatically: a small poller detects added/modified/deleted notes and runs an incremental re-index (debounced). No `watchdog`/fsnotify, no extra installs — just MEMORA watching your vault.
- **Model Context Protocol (MCP)** — Exposes memory tools directly to Claude Desktop, Cursor, Antigravity, and any MCP client.
- **Security First** — Path traversal protection, zero external telemetry, local-first by design.
- **Secret Scanner** - `memora secrets` scans your vault for exposed credentials (AWS, OpenAI, Anthropic, GitHub, Google, Slack, Stripe, Twilio and SendGrid keys, PEM private keys, JWTs, connection strings, and high-entropy strings) *before* they get embedded into agent memory. Findings are always masked; `--json` and `--fail-on-found` make it CI-ready, and `memora doctor` runs a high-confidence scan automatically.

---

## 🚀 Installation

### Option 1: Install as a global command (Recommended)

Install once with [`pipx`](https://pipx.pypa.io) or [`uv tool`](https://docs.astral.sh/uv/concepts/tools/), then just type `memora` from anywhere — no venv activation, no `cd` into the repo:

```bash
# With pipx (isolates MEMORA in its own env, exposes `memora` on PATH)
pipx install git+https://github.com/Xat01/MEMORA.git@TestRe

# Or with uv
uv tool install git+https://github.com/Xat01/MEMORA.git@TestRe
```

Config + data live in a per-user directory (no repo checkout needed):
- **Windows:** `%LOCALAPPDATA%\MEMORA`
- **macOS:** `~/Library/Application Support/MEMORA`
- **Linux:** `~/.local/share/memora` (or `~/.memora`)

Then: `memora init` → `memora ingest` → `memora search "query"`.

### Option 2: Using `uv` in a repo checkout (Development)

[uv](https://github.com/astral-sh/uv) provides instant virtualenv creation and package management.

```bash
git clone https://github.com/Xat01/MEMORA.git
cd MEMORA

uv venv
uv pip install -e .
```

Run with `uv run memora <command>` or activate the venv first.

### Option 3: Using `pip`

```bash
# Install directly from Git branch
pip install git+https://github.com/Xat01/MEMORA.git@TestRe

# Or clone and install locally
git clone https://github.com/Xat01/MEMORA.git
cd MEMORA
pip install -e .
```

> **Windows Tip**: On Windows, you can always invoke MEMORA directly via the Python launcher using `py -m memora <command>` or `python -m memora <command>`.

---

## 🏁 Quick Start

### 1. Initialize Configuration
Run the automatic initialization wizard in your workspace:
```bash
# With uv:
uv run memora init

# With standard Python:
py -m memora init --vault "C:\path\to\your\Obsidian\Vault"
# (On macOS/Linux: memora init --vault "/path/to/vault")
```

If you don't pass `--vault`, MEMORA will automatically scan standard locations (Documents, Notes, etc.) and auto-detect your vault.

### 2. Choose Your Embedding Provider

Edit the generated `.env` file:

#### Option A: Local Ollama (Default, Free & Offline)
```ini
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_DIMENSIONS=768
OLLAMA_HOST=http://localhost:11434
```
Ensure Ollama is running (`ollama serve`) and pull the model:
```bash
uv run memora pull-model
# or: py -m memora pull-model
```

#### Option B: OpenAI / OpenRouter / Cloud Inference
```ini
EMBEDDING_PROVIDER=openai
EMBEDDING_API_KEY=sk-...
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSIONS=1536

# Optional: Custom endpoint (OpenRouter, Together AI, Azure, vLLM)
# EMBEDDING_API_BASE=https://openrouter.ai/api/v1
```

### 3. Verify Health
Run diagnostics to verify Python environment, database integrity, and embedding connectivity:
```bash
uv run memora doctor
# or: py -m memora doctor
```

### 4. Ingest Your Vault
Index your notes into MEMORA (processes ~1,000 chunks in a few minutes, with subsequent incremental runs taking ~1s):
```bash
uv run memora ingest
# or: py -m memora ingest
```

### 5. Test Search
Test hybrid retrieval from your terminal:
```bash
uv run memora search "cybersecurity"
# or: py -m memora search "cybersecurity"
```

---

## 🤖 Claude Desktop & MCP Integration

MEMORA exposes 5 high-level tools over the **Model Context Protocol (MCP)** via standard I/O:

* `search_memory` — Hybrid semantic + keyword search across all indexed notes.
* `get_context` — Retrieve structured context chunks for any topic.
* `memorize` — Capture new insights and summaries back into your vault.
* `list_sources` — Show all indexed files and chunk counts (unlimited).
* `reindex` — Trigger full vault re-indexing on demand.

### Configuration (`claude_desktop_config.json`)

Edit your Claude Desktop config file:
* **Windows**: `%APPDATA%\Claude\claude_desktop_config.json`
* **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`

#### Option 1: Using `uv` (Recommended)
```json
{
  "mcpServers": {
    "memora": {
      "command": "uv",
      "args": [
        "--directory",
        "C:\\path\\to\\MEMORA",
        "run",
        "memora",
        "mcp"
      ],
      "env": {
        "VAULT_PATH": "C:\\path\\to\\your\\Obsidian\\Vault",
        "PYTHONUNBUFFERED": "1"
      }
    }
  }
}
```

#### Option 2: Using `uvx` (Zero Local Setup)
```json
{
  "mcpServers": {
    "memora": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/Xat01/MEMORA.git@TestRe",
        "memora",
        "mcp"
      ],
      "env": {
        "VAULT_PATH": "C:\\path\\to\\your\\Obsidian\\Vault",
        "PYTHONUNBUFFERED": "1"
      }
    }
  }
}
```

#### Option 3: Using Python Launcher (`py` / `python`)
```json
{
  "mcpServers": {
    "memora": {
      "command": "py",
      "args": ["-u", "-m", "memora", "mcp"],
      "env": {
        "VAULT_PATH": "C:\\path\\to\\your\\Obsidian\\Vault",
        "PYTHONUNBUFFERED": "1"
      }
    }
  }
}
```

*(On macOS/Linux, set `"command": "python3"`)*

Restart Claude Desktop, and the hammer icon will immediately turn green with all 5 memory tools ready to use.

---

## 🛠️ CLI Commands

| Command | Description |
|---|---|
| `memora init` | Initialize configuration (`.env`) with vault auto-discovery |
| `memora doctor` | Run system diagnostics and verify connectivity |
| `memora status` | Show database statistics, files tracked, and chunk counts |
| `memora ingest` | Ingest vault (incremental by default) |
| `memora ingest --full` | Full re-index (rebuilds entire database) |
| `memora watch` | Watch the vault and auto-reindex on changes (zero dependencies) |
| `memora watch --no-initial` | Watch without an initial index pass |
| `memora search "query"` | Search knowledge using hybrid retrieval |
| `memora search "q" --lens research` | Search through a lens (code-review, research, journaling, decision-log) |
| `memora search "q" --rerank lexical` | Re-rank results by query-term relevance |
| `memora search "q" --prov` | Show provenance: source, index time, embedding model, supersession lineage |
| `memora contradictions` | Find notes that likely contradict each other |
| `memora diff --since 2w` | Knowledge changelog: new/changed/vanished notes, new contradictions, lineage events |
| `memora diff` | Diff against last snapshot (first run creates baseline) |
| `memora resurface` | Surface stale but valuable notes you haven't touched — "still true?" |
| `memora secrets` | Scan for exposed secrets (API keys, tokens, private keys); matches are masked |
| `memora secrets --json --fail-on-found` | CI gate: emit JSON and exit 1 when secrets are found |
| `memora graph` | Render a semantic similarity graph of your vault in the browser |
| `memora backlinks "Note"` | Show notes that link to a note, plus outgoing links (Obsidian wikilinks) |
| `memora check-provider` | Verify connection to configured embedding provider |
| `memora pull-model` | Download embedding model in Ollama |
| `memora mcp` | Start MCP server (stdio transport for AI clients) |

---

## 🏗️ Architecture

```
Obsidian Markdown Vault
         │
         ▼
  Vault Reader & Chunker
         │
    ┌────┴──────────────────────────┐
    ▼                               ▼
SQLite (WAL + FTS5)        Embedding Provider
Metadata & Keyword         (Ollama / OpenAI / vLLM)
Search                              │
    │                               ▼
    │                           ChromaDB
    │                           Semantic Vector Search
    │                               │
    └──────────────┬────────────────┘
                   ▼
         Hybrid Search (RRF)
                   │
                   ▼
       MEMORA MCP Server (stdio)
                   │
    ┌──────────────┴──────────────┐
    ▼                             ▼
Claude Desktop              Antigravity / Cursor
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
