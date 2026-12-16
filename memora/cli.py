"""
MEMORA Command-Line Interface
"""

import sys
import time
from pathlib import Path
import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

# Windows consoles default to a legacy codepage (cp1252) that cannot render
# Unicode spinner/emoji glyphs used by rich. Reconfigure to UTF-8 with a safe
# fallback so CLI output never crashes on encoding (best-effort, Python 3.7+).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass

from memora.config import get_config, MemoraConfig

app = typer.Typer(
    name="memora",
    help="MEMORA — Local-First Personal Knowledge Infrastructure for AI",
    add_completion=False,
)
console = Console()


def _get_embedding_provider(config: MemoraConfig):
    """Create the configured embedding provider, with fallback."""
    from memora.embeddings import create_provider
    from memora.embeddings.base import EmbeddingProvider, EmbeddingResult

    try:
        provider = create_provider(config.embedding_provider)
        if provider.health_check():
            return provider
        raise Exception(f"{config.embedding_provider} provider not available")
    except Exception as e:
        console.print(f"[yellow]Warning: {e}[/yellow]")
        console.print("[yellow]Falling back to keyword-only search (no embeddings)[/yellow]")
        # Return a mock provider that produces zero vectors
        class MockEmbeddingProvider(EmbeddingProvider):
            @property
            def provider_name(self): return "mock"
            @property
            def model_name(self): return "mock-model"
            @property
            def dimensions(self): return config.embedding_dimensions
            def generate_embeddings(self, texts):
                return EmbeddingResult(
                    embeddings=[[0.0] * self.dimensions for _ in texts],
                    model=self.model_name,
                    dimensions=self.dimensions,
                    token_count=sum(len(t) // 4 for t in texts),
                    provider=self.provider_name,
                )
            def get_model_info(self): return {"name": self.model_name, "dimensions": self.dimensions}
            def health_check(self): return True
        return MockEmbeddingProvider()


def get_config_or_exit() -> MemoraConfig:
    """Get config, validate vault, exit on failure."""
    try:
        config = get_config()
        if not config.validate_vault():
            console.print("[red]Error:[/red] No valid Obsidian vault found.")
            if config.vault_path:
                console.print(f"  Configured path: {config.vault_path}")
            console.print("  Set VAULT_PATH in .env or as an environment variable.")
            console.print("  Run [bold]memora init[/bold] to set up configuration.")
            sys.exit(1)
        config.ensure_dirs()
        return config
    except Exception as e:
        console.print(f"[red]Configuration error:[/red] {e}")
        sys.exit(1)


@app.command()
def init(
    vault: str = typer.Option(None, "--vault", "-v", help="Path to Obsidian vault"),
    provider: str = typer.Option("ollama", "--provider", "-p", help="Embedding provider: ollama, openai"),
):
    """Initialize MEMORA configuration (.env file)."""
    from memora.config import find_project_root, discover_obsidian_vaults

    project_root = find_project_root()
    env_path = project_root / ".env"
    example_path = project_root / ".env.example"

    # Auto-discover vault if not specified
    if not vault:
        console.print("[bold]Searching for Obsidian vaults...[/bold]")
        vaults = discover_obsidian_vaults()
        if vaults:
            console.print(f"[green]Found {len(vaults)} vault(s):[/green]")
            for i, v in enumerate(vaults):
                console.print(f"  {i+1}. {v}")
            if len(vaults) == 1:
                vault = str(vaults[0])
                console.print(f"\nUsing: {vault}")
            else:
                console.print("\nSpecify with: memora init --vault /path/to/vault")
                return
        else:
            console.print("[yellow]No Obsidian vaults found.[/yellow]")
            console.print("Specify manually: memora init --vault /path/to/vault")
            return

    # Template for fresh .env if no example exists
    default_env = f"""# =============================================================================
# MEMORA Configuration
# =============================================================================

# Obsidian Vault Path
VAULT_PATH={vault}

# Storage Paths (relative to project root)
CHROMA_PATH=./data/chromadb
SQLITE_PATH=./data/memora.db

# Embedding Provider (ollama, openai, or custom)
EMBEDDING_PROVIDER={provider}
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_DIMENSIONS=768
OLLAMA_HOST=http://localhost:11434

# Chunking Configuration
CHUNK_SIZE=512
CHUNK_OVERLAP=50

# Search Configuration
DEFAULT_SEARCH_K=10
HYBRID_RRF_K=60

# MCP Server Configuration
MCP_TRANSPORT=stdio
MCP_HOST=127.0.0.1
MCP_PORT=8080

# Logging
LOG_LEVEL=INFO
LOG_FILE=./logs/memora.log
"""

    # Ensure the target directory exists (user_data_dir starts empty on fresh installs)
    env_path.parent.mkdir(parents=True, exist_ok=True)

    if not env_path.exists():
        if example_path.exists():
            content = example_path.read_text(encoding="utf-8")
            import re
            if re.search(r'^VAULT_PATH=', content, re.MULTILINE):
                content = re.sub(r'^VAULT_PATH=.*$', lambda m: f'VAULT_PATH={vault}', content, flags=re.MULTILINE)
            else:
                content += f"\nVAULT_PATH={vault}\n"
            if provider != "ollama":
                content = re.sub(r'^EMBEDDING_PROVIDER=.*$', lambda m: f'EMBEDDING_PROVIDER={provider}', content, flags=re.MULTILINE)
        else:
            content = default_env
    else:
        content = env_path.read_text(encoding="utf-8")
        console.print(f"[yellow]Updating existing .env[/yellow]")
        import re
        if re.search(r'^VAULT_PATH=', content, re.MULTILINE):
            content = re.sub(r'^VAULT_PATH=.*$', lambda m: f'VAULT_PATH={vault}', content, flags=re.MULTILINE)
        else:
            content += f"\nVAULT_PATH={vault}\n"
        if provider != "ollama":
            content = re.sub(r'^EMBEDDING_PROVIDER=.*$', lambda m: f'EMBEDDING_PROVIDER={provider}', content, flags=re.MULTILINE)

    env_path.write_text(content, encoding="utf-8")

    console.print(f"\n[green]✓[/green] Configuration saved to {env_path}")
    console.print(f"  Vault: {vault}")
    console.print(f"  Provider: {provider}")
    console.print(f"\nNext steps:")
    console.print(f"  1. Edit {env_path} to customize settings")
    console.print(f"  2. Run [bold]memora ingest[/bold] to index your vault")
    console.print(f"  3. Run [bold]memora search \"query\"[/bold] to search")


@app.command()
def status():
    """Show MEMORA index status and configuration."""
    from memora.storage.metadata_store import MetadataStore
    from memora.storage.vector_store import VectorStore
    from memora.ingestion.indexer import Indexer

    config = get_config_or_exit()

    metadata_store = MetadataStore()
    vector_store = VectorStore()
    indexer = Indexer(metadata_store=metadata_store, vector_store=vector_store)

    stats = indexer.get_status()

    console.print(Panel.fit(
        "[bold]MEMORA Status[/bold]",
        border_style="blue"
    ))

    table = Table(show_header=False, box=None)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Vault Path", str(config.vault_path))
    table.add_row("ChromaDB Path", str(config.chroma_path))
    table.add_row("SQLite Path", str(config.sqlite_path))
    table.add_row("Embedding Provider", config.embedding_provider)
    table.add_row("Embedding Model", config.embedding_model)
    table.add_row("Embedding Dimensions", str(config.embedding_dimensions))
    table.add_row("Chunk Size", str(config.chunk_size))
    table.add_row("Chunk Overlap", str(config.chunk_overlap))
    table.add_row("", "")
    table.add_row("Total Files Tracked", str(stats.get("total_files", 0)))
    table.add_row("Indexed Files", str(stats.get("indexed_files", 0)))
    table.add_row("Modified Files", str(stats.get("modified_files", 0)))
    table.add_row("Deleted Files", str(stats.get("deleted_files", 0)))
    table.add_row("Total Chunks", str(stats.get("total_chunks", 0)))
    table.add_row("Vector Count", str(stats.get("vector_count", 0)))
    table.add_row("Last Indexed", stats.get("last_indexed", "never"))

    console.print(table)


@app.command()
def ingest(
    full: bool = typer.Option(False, "--full", "-f", help="Full re-index (ignore change detection)"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """Ingest Obsidian vault into MEMORA (incremental by default)."""
    from memora.ingestion.indexer import create_indexer

    config = get_config_or_exit()

    def progress_callback(message: str, current: int, total: int):
        if verbose or total <= 1:
            console.print(f"  [dim]{message}[/dim] ({current}/{total})")

    indexer = create_indexer(progress_callback=progress_callback)

    console.print(f"[bold]Starting ingestion[/bold] {'(full re-index)' if full else '(incremental)'}...")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Indexing...", total=None)
        stats = indexer.index(full_reindex=full)
        progress.update(task, completed=True)

    console.print("\n[bold]Ingestion Complete[/bold]")
    results_table = Table(show_header=False, box=None)
    results_table.add_column("Metric", style="cyan")
    results_table.add_column("Value", style="white")

    results_table.add_row("Files Processed", str(stats.files_processed))
    results_table.add_row("Files Indexed", str(stats.files_indexed))
    results_table.add_row("Files Skipped", str(stats.files_skipped))
    results_table.add_row("Files Deleted", str(stats.files_deleted))
    results_table.add_row("Chunks Created", str(stats.chunks_created))
    results_table.add_row("Chunks Updated", str(stats.chunks_updated))
    results_table.add_row("Chunks Deleted", str(stats.chunks_deleted))
    results_table.add_row("Embeddings Generated", str(stats.embeddings_generated))
    results_table.add_row("Duration", f"{stats.duration_seconds:.2f}s")

    if stats.errors:
        results_table.add_row("Errors", str(len(stats.errors)))
        for err in stats.errors[:5]:
            console.print(f"  [red]• {err}[/red]")
        if len(stats.errors) > 5:
            console.print(f"  [red]... and {len(stats.errors) - 5} more errors[/red]")

    console.print(results_table)


@app.command()
def watch(
    interval: float = typer.Option(2.0, "--interval", help="Seconds between vault polls"),
    debounce: float = typer.Option(0.6, "--debounce", help="Seconds to coalesce rapid edits"),
    initial: bool = typer.Option(True, "--initial/--no-initial", help="Index once before watching"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """Watch the vault and auto-reindex on changes (zero dependencies)."""
    import time as _time
    from memora.ingestion.indexer import create_indexer
    from memora.watch import VaultWatcher

    config = get_config_or_exit()

    def progress_callback(message: str, current: int, total: int):
        if verbose:
            console.print(f"  [dim]{message}[/dim] ({current}/{total})")

    indexer = create_indexer(progress_callback=progress_callback)

    if initial:
        console.print("[bold]Initial index[/bold] [dim](incremental)[/dim]…")
        stats = indexer.index()
        console.print(
            f"[green]Ready[/green] — {stats.files_indexed} indexed, "
            f"{stats.files_skipped} unchanged, {stats.files_deleted} deleted."
        )

    last = {}

    def reindex():
        last["stats"] = indexer.index()
        return last["stats"]

    watcher = VaultWatcher(
        config.vault_path, reindex=reindex, interval=interval, debounce=debounce,
    )

    def on_change(changes):
        bits = ", ".join(
            f"{len(changes[k])} {k}" for k in ("added", "modified", "removed")
            if changes[k]
        )
        s = last.get("stats")
        extra = (f" [dim]({s.files_indexed} files, "
                 f"{s.chunks_created}+{s.chunks_updated} chunks)[/dim]") if s else ""
        console.print(f"[cyan]↻[/cyan] {bits} → reindexed{extra}")

    console.print(f"[bold]Watching[/bold] {config.vault_path} [dim](Ctrl+C to stop)[/dim]")
    try:
        while True:
            changes = watcher.poll_once()
            if changes:
                on_change(changes)
            _time.sleep(watcher.interval)
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped watching.[/dim]")


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    k: int = typer.Option(10, "--k", "-k", help="Number of results"),
    mode: str = typer.Option("hybrid", "--mode", "-m", help="Search mode: hybrid, vector, keyword"),
    file: str = typer.Option(None, "--file", help="Filter by file path"),
    tag: str = typer.Option(None, "--tag", help="Filter by tag"),
    lens: str = typer.Option(None, "--lens", help="Search lens: all, code-review, research, journaling, decision-log"),
    rerank: str = typer.Option(None, "--rerank", help="Reranker: lexical, cross-encoder, none"),
    show_metadata: bool = typer.Option(False, "--meta", help="Show metadata"),
    show_provenance: bool = typer.Option(False, "--prov", help="Show provenance (index time, model, lineage)"),
):
    """Search indexed knowledge using hybrid (keyword + vector) search."""
    config = get_config_or_exit()

    if mode not in ("hybrid", "vector", "keyword"):
        console.print(f"[red]Invalid mode:[/red] {mode}. Use: hybrid, vector, keyword")
        sys.exit(1)

    file_paths = [file] if file and not isinstance(file, typer.models.OptionInfo) else None
    tags = [tag] if tag and not isinstance(tag, typer.models.OptionInfo) else None

    # Create search components
    from memora.storage.metadata_store import MetadataStore
    from memora.storage.vector_store import VectorStore
    from memora.retrieval.keyword_search import KeywordSearch
    from memora.retrieval.vector_search import VectorSearch
    from memora.retrieval.hybrid_search import HybridSearch

    metadata_store = MetadataStore(db_path=config.sqlite_path)
    keyword_search = KeywordSearch(metadata_store=metadata_store)

    if config.embeddings_disabled:
        # Embedding-free mode: BM25 keyword search only
        if mode == "vector":
            console.print("[yellow]Embeddings disabled (EMBEDDING_PROVIDER=none); "
                          "falling back to keyword search[/yellow]")
        hybrid_search = HybridSearch(keyword_search=keyword_search, vector_search=None)
    else:
        vector_store = VectorStore(persist_path=str(config.chroma_path))
        embedding_provider = _get_embedding_provider(config)
        vector_search = VectorSearch(vector_store=vector_store, embedding_provider=embedding_provider)
        hybrid_search = HybridSearch(keyword_search=keyword_search, vector_search=vector_search)

    console.print(f"[bold]Searching[/bold] ({mode}): [cyan]{query}[/cyan]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Searching...", total=None)
        results = hybrid_search.search(query, k=k, mode=mode, file_paths=file_paths,
                                       tags=tags, lens=lens, rerank=rerank)
        progress.update(task, completed=True)

        # Attach full provenance (source, index time, model, lineage)
        if show_provenance:
            try:
                from memora.retrieval.provenance import ProvenanceEnricher
                ProvenanceEnricher(
                    metadata_store=metadata_store,
                    memora_version="unknown",
                ).enrich(results)
            except Exception as e:
                console.print(f"[dim]Provenance enrichment skipped: {e}[/dim]")

    if lens:
        console.print(f"[dim]Lens: {lens}[/dim]")
    if rerank:
        console.print(f"[dim]Reranker: {rerank}[/dim]")

    if not results:
        console.print("[yellow]No results found[/yellow]")
        return

    console.print(f"\n[bold]Found {len(results)} result(s):[/bold]\n")

    for i, result in enumerate(results, 1):
        source_color = {"hybrid": "blue", "vector": "green", "keyword": "yellow", "direct": "white"}
        color = source_color.get(result.source, "white")

        header = f"[{color}]{i}. {result.source.upper()}[/{color}]  "
        header += f"[dim]score: {result.rrf_score:.3f}[/dim]"
        if result.vector_score is not None:
            header += f"  [green]vec: {result.vector_score:.3f}[/green]"
        if result.keyword_score is not None:
            header += f"  [yellow]kw: {result.keyword_score:.3f}[/yellow]"

        console.print(header)
        console.print(f"  [cyan]{result.file_path}[/cyan]")
        if result.heading_path:
            console.print(f"  [dim]↳ {result.heading_path}[/dim]")
        if result.tags:
            console.print(f"  [dim]tags: {', '.join(result.tags)}[/dim]")

        content_preview = result.content[:500]
        if len(result.content) > 500:
            content_preview += "..."
        console.print(f"  {content_preview}")

        if show_metadata:
            console.print(f"  [dim]chunk_id: {result.chunk_id} | index: {result.chunk_index}[/dim]")

        if show_provenance:
            from memora.retrieval.provenance import ProvenanceEnricher
            if getattr(result, "provenance", None):
                line = ProvenanceEnricher.format_line(result.provenance)
                style = "bold red" if (result.provenance.get("superseded_by")
                                       or result.provenance.get("contradiction_flagged")) else "dim"
                console.print(f"  [{style}]prov: {line}[/{style}]")
            else:
                console.print("  [dim]prov: unavailable[/dim]")

        console.print()


@app.command()
def check_provider():
    """Check embedding provider availability."""
    try:
        config = get_config()
    except Exception as e:
        console.print(f"[red]Configuration error:[/red] {e}")
        sys.exit(1)

    console.print(f"[bold]Checking {config.embedding_provider} provider...[/bold]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Connecting...", total=None)
        try:
            from memora.embeddings import create_provider
            provider = create_provider(config.embedding_provider)
            healthy = provider.health_check()
        except Exception as e:
            console.print(f"[red]✗ Provider error:[/red] {e}")
            sys.exit(1)
        progress.update(task, completed=True)

    if healthy:
        console.print(f"[green]✓[/green] {config.embedding_provider} provider is available")
        model_info = provider.get_model_info()
        info_table = Table(show_header=False, box=None)
        info_table.add_column("Property", style="cyan")
        info_table.add_column("Value", style="white")
        for key, value in model_info.items():
            info_table.add_row(key, str(value))
        console.print(info_table)
    else:
        console.print(f"[red]✗[/red] {config.embedding_provider} provider not available")
        if config.embedding_provider == "ollama":
            console.print(f"  Host: {config.ollama_host}")
            console.print(f"  Model: {config.embedding_model}")
            console.print("\n  Run: ollama serve")
            console.print(f"  Then: ollama pull {config.embedding_model}")
        elif config.embedding_provider == "openai":
            console.print(f"  API Base: {config.embedding_api_base}")
            console.print(f"  Model: {config.embedding_model}")
            console.print("\n  Check EMBEDDING_API_KEY and EMBEDDING_API_BASE in .env")
        sys.exit(1)


# Keep backward compatibility
@app.command(name="check-ollama", hidden=True)
def check_ollama():
    """(Deprecated: use check-provider) Check Ollama availability."""
    check_provider()


@app.command(name="pull-model")
def pull_model():
    """Pull the embedding model in Ollama."""
    try:
        config = get_config()
    except Exception as e:
        console.print(f"[red]Configuration error:[/red] {e}")
        sys.exit(1)

    if config.embedding_provider != "ollama":
        console.print(f"[yellow]pull-model is only for Ollama. Current provider: {config.embedding_provider}[/yellow]")
        return

    from memora.embeddings.ollama_provider import OllamaProvider
    provider = OllamaProvider(host=config.ollama_host, model=config.embedding_model)

    console.print(f"[bold]Pulling model:[/bold] {config.embedding_model}")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Downloading model...", total=None)
        success = provider.pull_model()
        progress.update(task, completed=True)

    if success:
        console.print("[green]✓[/green] Model pulled successfully")
    else:
        console.print("[red]✗[/red] Failed to pull model")
        sys.exit(1)


@app.command()
def mcp():
    """Start the MCP server (stdio transport for Claude Desktop, etc.)."""
    import sys
    import asyncio
    # Force unbuffered output on stdio pipes for MCP clients (Claude Desktop, etc.)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(line_buffering=True)

    from memora.mcp.server import create_server

    try:
        config = get_config()
        config.ensure_dirs()
    except Exception as e:
        console.print(f"[red]Configuration error:[/red] {e}")
        sys.exit(1)

    server = create_server()

    if config.mcp_transport == "http":
        console.print(f"[bold]Starting MEMORA MCP server on HTTP {config.mcp_host}:{config.mcp_port}[/bold]")
        asyncio.run(server.run_http(config.mcp_host, config.mcp_port))
    else:
        # stdio — no console output (it would corrupt the protocol)
        asyncio.run(server.run_stdio())


@app.command()
def contradictions(
    max_pairs: int = typer.Option(20, "--max", help="Maximum contradictions to show"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
):
    """Scan the vault for notes that likely contradict each other."""
    import json as _json
    from memora.config import get_config
    from memora.storage.metadata_store import MetadataStore
    from memora.retrieval.keyword_search import KeywordSearch
    from memora.memory.contradiction import ContradictionDetector

    config = get_config_or_exit()
    metadata_store = MetadataStore(db_path=config.sqlite_path)
    keyword_search = KeywordSearch(metadata_store=metadata_store)

    vector_search = None
    if not config.embeddings_disabled:
        try:
            from memora.storage.vector_store import VectorStore
            from memora.retrieval.vector_search import VectorSearch
            vector_store = VectorStore(persist_path=str(config.chroma_path))
            embedding_provider = _get_embedding_provider(config)
            vector_search = VectorSearch(vector_store=vector_store,
                                         embedding_provider=embedding_provider)
        except Exception:
            vector_search = None

    detector = ContradictionDetector(vector_search=vector_search,
                                     keyword_search=keyword_search)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Scanning for contradictions...", total=None)
        pairs = detector.detect()
        progress.update(task, completed=True)

    # Record sightings so `memora diff --since` can report "new since X"
    from memora.memory.contradiction import pair_key as _pair_key
    metadata_store.record_sightings([
        {"pair_key": _pair_key(p.chunk_id_a, p.chunk_id_b),
         "file_a": p.file_path_a, "file_b": p.file_path_b,
         "confidence": p.confidence}
        for p in pairs
    ])

    pairs = pairs[:max_pairs]

    if json_output:
        console.print(_json.dumps([p.to_dict() for p in pairs], indent=2))
        return

    if not pairs:
        console.print("[green]No contradictions detected.[/green]")
        return

    console.print(f"[bold yellow]Found {len(pairs)} potential contradiction(s):[/bold yellow]\n")
    for i, p in enumerate(pairs, 1):
        console.print(f"[bold]#{i}[/bold] [dim]confidence: {p.confidence:.0%}[/dim]"
                      + (f"  [dim]sim: {p.similarity:.2f}[/dim]" if p.similarity else ""))
        console.print(f"  [cyan]A[/cyan] [dim]{p.file_path_a}[/dim]")
        snippet_a = (p.content_a or "")[:150].replace("\n", " ")
        console.print(f"     {snippet_a}...")
        console.print(f"  [magenta]B[/magenta] [dim]{p.file_path_b}[/dim]")
        snippet_b = (p.content_b or "")[:150].replace("\n", " ")
        console.print(f"     {snippet_b}...")
        console.print(f"  [yellow]signals:[/yellow] {', '.join(p.signals)}\n")


@app.command()
def graph(
    max_nodes: int = typer.Option(300, "--max-nodes", help="Maximum chunk nodes"),
    static: bool = typer.Option(False, "--static", help="Export a static HTML file instead of the interactive localhost viewer"),
    output: Path = typer.Option(None, "--output", "-o", help="[static] Output HTML path"),
    port: int = typer.Option(8619, "--port", help="[viewer] Localhost port"),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open in the browser"),
):
    """Explore your vault as an interactive cluster bubble graph.

    Default: serves an interactive viewer on 127.0.0.1 — clusters -> files ->
    chunks with drill-down, live lens switching and an inline contradiction
    panel. Use --static for a plain single-file export.
    """
    import tempfile
    from memora.config import get_config
    from memora.storage.metadata_store import MetadataStore
    from memora.retrieval.keyword_search import KeywordSearch

    config = get_config_or_exit()
    metadata_store = MetadataStore(db_path=config.sqlite_path)
    keyword_search = KeywordSearch(metadata_store=metadata_store)

    vector_search = None
    if not config.embeddings_disabled:
        try:
            from memora.storage.vector_store import VectorStore
            from memora.retrieval.vector_search import VectorSearch
            vector_store = VectorStore(persist_path=str(config.chroma_path))
            embedding_provider = _get_embedding_provider(config)
            vector_search = VectorSearch(vector_store=vector_store,
                                         embedding_provider=embedding_provider)
        except Exception:
            vector_search = None

    if not static:
        # Interactive localhost viewer (read-only)
        from memora.retrieval.graph_server import serve_graph

        console.print("[bold]Starting MEMORA graph viewer[/bold] "
                      f"[dim]on http://127.0.0.1:{port}[/dim]")
        console.print("[dim]Press Ctrl+C to stop.[/dim]")
        httpd = serve_graph(config, vector_search=vector_search,
                            keyword_search=keyword_search, port=port,
                            open_browser=open_browser)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            console.print("\n[dim]Viewer stopped.[/dim]")
        return

    # Static single-file export (legacy behavior)
    import webbrowser
    from memora.retrieval.graph import GraphBuilder, render_html

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Building semantic graph...", total=None)
        builder = GraphBuilder(vector_search=vector_search, keyword_search=keyword_search,
                               max_nodes=max_nodes)
        g = builder.build()
        html = render_html(g)
        progress.update(task, completed=True)

    stats = g.stats
    console.print(f"[green]Graph built:[/green] {stats['nodes']} nodes, "
                  f"{stats['edges']} edges across {stats['files']} files")

    if output is None:
        out_path = Path(tempfile.gettempdir()) / "memora_graph.html"
    else:
        out_path = output
        out_path.parent.mkdir(parents=True, exist_ok=True)

    out_path.write_text(html, encoding="utf-8")
    console.print(f"[dim]Saved to {out_path}[/dim]")

    if open_browser:
        webbrowser.open(f"file://{out_path}")
        console.print("[bold]Opened in browser.[/bold]")


@app.command()
def supersede(
    new_file: str = typer.Argument(..., help="The current/new note (vault-relative path or basename)"),
    old_file: str = typer.Argument(..., help="The outdated note it replaces"),
    reason: str = typer.Option(None, "--reason", "-r", help="Why the old note was replaced"),
    list_all: bool = typer.Option(False, "--list", help="List all supersession links instead"),
    undo: bool = typer.Option(False, "--undo", help="Remove the new->old supersession link"),
):
    """Mark a note as replacing another (temporal memory lineage).

    Superseded notes are demoted in search results and annotated with
    'superseded by' lineage, so queries return current truth first.
    """
    from memora.config import get_config
    from memora.storage.metadata_store import MetadataStore

    config = get_config_or_exit()
    store = MetadataStore(db_path=config.sqlite_path)

    if list_all:
        rows = store.get_supersessions()
        if not rows:
            console.print("[yellow]No supersession links recorded.[/yellow]")
            return
        table = Table(title="Supersession lineage (newest first)")
        table.add_column("Superseded (old)", style="red")
        table.add_column("Replaced by (new)", style="green")
        table.add_column("When", style="dim")
        table.add_column("Reason")
        for r in rows:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["created_at"] / 1000))
            table.add_row(r["old_path"], r["new_path"], when, r["reason"] or "")
        console.print(table)
        return

    def _resolve(name: str) -> str:
        """Accept full paths or just basenames."""
        if store.get_file(name):
            return name
        matches = [f.path for f in store.get_all_files()
                   if f.path.replace("\\", "/").endswith("/" + name) or f.path == name]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            console.print(f"[red]Ambiguous '{name}':[/red] " + ", ".join(matches))
            sys.exit(1)
        console.print(f"[red]File not found in index:[/red] {name}")
        sys.exit(1)

    new_path, old_path = _resolve(new_file), _resolve(old_file)

    if undo:
        if store.remove_supersession(new_path, old_path):
            console.print(f"[green]Removed:[/green] {old_path} no longer superseded by {new_path}")
        else:
            console.print("[yellow]No such supersession link.[/yellow]")
        return

    if store.add_supersession(new_path, old_path, reason=reason):
        console.print(f"[green]Recorded:[/green] {old_path}")
        console.print(f"  superseded by {new_path}" + (f" — {reason}" if reason else ""))
        console.print("[dim]Search results from the old note will now be demoted and annotated.[/dim]")
    else:
        console.print("[yellow]Supersession link already exists (or self-reference).[/yellow]")


@app.command()
def resolve(
    show_resolved: bool = typer.Option(False, "--show-resolved", help="Include already-resolved pairs in the scan"),
    auto_dismiss_low: bool = typer.Option(False, "--auto-dismiss-low", help="Auto-dismiss pairs with confidence below 30%"),
):
    """Interactively resolve detected contradictions.

    For each conflicting pair choose:
      [A] A wins — A supersedes B (lineage recorded, B demoted in search)
      [B] B wins — B supersedes A
      [D] Dismiss — reviewed, not a real contradiction
      [S] Skip — decide later
    """
    from memora.config import get_config
    from memora.storage.metadata_store import MetadataStore
    from memora.retrieval.keyword_search import KeywordSearch
    from memora.memory.contradiction import ContradictionDetector

    config = get_config_or_exit()
    store = MetadataStore(db_path=config.sqlite_path)
    keyword_search = KeywordSearch(metadata_store=store)

    vector_search = None
    if not config.embeddings_disabled:
        try:
            from memora.storage.vector_store import VectorStore
            from memora.retrieval.vector_search import VectorSearch
            vector_store = VectorStore(persist_path=str(config.chroma_path))
            embedding_provider = _get_embedding_provider(config)
            vector_search = VectorSearch(vector_store=vector_store,
                                         embedding_provider=embedding_provider)
        except Exception:
            vector_search = None

    detector = ContradictionDetector(vector_search=vector_search,
                                     keyword_search=keyword_search,
                                     store=store,
                                     exclude_resolved=not show_resolved)
    pairs = detector.detect()

    if auto_dismiss_low:
        dismissed = 0
        for p in list(pairs):
            if p.confidence < 0.30:
                detector.resolve(p, "dismiss")
                dismissed += 1
        pairs = [p for p in pairs if p.confidence >= 0.30]
        if dismissed:
            console.print(f"[dim]Auto-dismissed {dismissed} low-confidence pair(s).[/dim]")

    if not pairs:
        console.print("[green]No unresolved contradictions. Your vault agrees with itself.[/green]")
        return

    console.print(f"[bold yellow]{len(pairs)} contradiction(s) to resolve:[/bold yellow]\n")
    resolved_count = {"a": 0, "b": 0, "d": 0, "s": 0}

    for i, p in enumerate(pairs, 1):
        signal_txt = f" · {', '.join(p.signals)}" if p.signals else ""
        console.print(f"[bold]── Pair {i}/{len(pairs)}[/bold] [dim]confidence {p.confidence:.0%}{signal_txt}[/dim]")
        console.print(f"  [cyan]A[/cyan] [{p.file_path_a}]")
        console.print(f"     {(p.content_a or '')[:220]}")
        console.print(f"  [magenta]B[/magenta] [{p.file_path_b}]")
        console.print(f"     {(p.content_b or '')[:220]}")

        choice = typer.prompt("  Resolve [A]/[B]/[D]ismiss/[S]kip", default="s").strip().lower()
        if choice.startswith("a"):
            detector.resolve(p, "a_over_b")
            resolved_count["a"] += 1
            console.print(f"  [green]→ A supersedes B[/green] ({p.file_path_b} demoted in search)\n")
        elif choice.startswith("b"):
            detector.resolve(p, "b_over_a")
            resolved_count["b"] += 1
            console.print(f"  [green]→ B supersedes A[/green] ({p.file_path_a} demoted in search)\n")
        elif choice.startswith("d"):
            detector.resolve(p, "dismiss")
            resolved_count["d"] += 1
            console.print("  [dim]→ Dismissed (won't be re-reported)[/dim]\n")
        else:
            resolved_count["s"] += 1
            console.print("  [dim]→ Skipped[/dim]\n")

    console.print(f"[bold]Done:[/bold] {resolved_count['a']} A-wins, {resolved_count['b']} B-wins, "
                  f"{resolved_count['d']} dismissed, {resolved_count['s']} skipped")
    if resolved_count["a"] or resolved_count["b"]:
        console.print("[dim]Supersession links recorded — search now prefers the surviving notes.[/dim]")


@app.command()
def resurface(
    limit: int = typer.Option(10, "--limit", "-n", help="Number of notes to surface"),
    min_age: str = typer.Option("60d", "--min-age", help="Minimum untouched age, e.g. 30d, 6m, 1y"),
    half_life: float = typer.Option(90.0, "--half-life", help="Days for memory strength to halve"),
    include_superseded: bool = typer.Option(False, "--include-superseded", help="Include notes already superseded"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
):
    """Surface stale but valuable notes you haven't touched — 'still true?'."""
    import json as _json
    import re as _re
    from memora.config import get_config
    from memora.storage.metadata_store import MetadataStore
    from memora.memory.resurfacing import ResurfacingEngine

    config = get_config_or_exit()
    store = MetadataStore(db_path=config.sqlite_path)

    # Duration with month/year support: 30d, 6w, 3mo, 1y
    _unit_ms = {"d": 86_400_000, "w": 604_800_000,
                "mo": 2_592_000_000, "y": 31_536_000_000}
    m = _re.match(r"^\s*(\d+(?:\.\d+)?)\s*(d|w|mo|y)?\s*$", (min_age or "").lower())
    if not m:
        console.print(f"[red]Invalid --min-age: {min_age!r}. "
                      "Use forms like 30d, 6w, 3mo, 1y.[/red]")
        sys.exit(1)
    min_age_days = (float(m.group(1)) * _unit_ms[m.group(2) or "d"]) / 86_400_000

    engine = ResurfacingEngine(metadata_store=store,
                               half_life_days=half_life)
    items = engine.resurface(limit=limit, min_age_days=min_age_days,
                             include_superseded=include_superseded)

    if json_output:
        console.print(_json.dumps([i.to_dict() for i in items], indent=2))
        return

    if not items:
        console.print("[green]Nothing stale enough to resurface. Your memory is fresh.[/green]")
        return

    console.print(f"\n[bold cyan]Resurface[/bold cyan] "
                  f"[dim](half-life {half_life:.0f}d, min age {min_age_days:.0f}d)[/dim]\n")
    for i, item in enumerate(items, 1):
        bar = "█" * int(item.strength * 10) + "░" * (10 - int(item.strength * 10))
        console.print(f"[bold]#{i}[/bold] [dim]strength[/dim] [{bar}] "
                      f"{item.strength:.0%}  [dim]({item.age_days:.0f}d old)[/dim]")
        console.print(f"    [link]{item.path}[/link]")
        if item.heading_sample:
            console.print(f"    [dim]sections: {', '.join(item.heading_sample)}[/dim]")
        console.print("")

    console.print("[dim]Strength decays with a half-life — low strength + high importance = revisit first.[/dim]")


@app.command()
def diff(
    since: str = typer.Option(None, "--since", help="Time window, e.g. 2w, 7d, 12h, 30m. Default: since last snapshot"),
    update: bool = typer.Option(True, "--update/--no-update", help="Save current state as the new snapshot"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
):
    """Show how your knowledge changed — new/changed/vanished notes, new contradictions, lineage events."""
    import json as _json
    from rich.table import Table as _Table
    from memora.config import get_config
    from memora.storage.metadata_store import MetadataStore
    from memora.knowledge_diff import KnowledgeDiffEngine

    config = get_config_or_exit()
    store = MetadataStore(db_path=config.sqlite_path)
    engine = KnowledgeDiffEngine(metadata_store=store)

    try:
        if since:
            report = engine.diff_since(since)
        else:
            report = engine.diff_against_snapshot(update=update)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    if json_output:
        console.print(_json.dumps(report.to_dict(), indent=2))
        return

    console.print(f"\n[bold cyan]Knowledge diff[/bold cyan] "
                  f"[dim]({report.mode} mode{', since ' + report.since_iso if report.since_iso else ''})[/dim]\n")

    if report.is_baseline:
        console.print("[yellow]No previous snapshot — baseline created.[/yellow]")
        console.print("[dim]Run `memora diff` again after working on your vault to see changes.[/dim]")
        return

    def _section(title, items, style, fmt=None):
        if not items:
            return
        console.print(f"\n[bold {style}]{title} ({len(items)})[/bold {style}]")
        for item in items[:15]:
            if fmt:
                console.print(f"  {fmt(item)}")
            else:
                console.print(f"  • {item}")
        if len(items) > 15:
            console.print(f"  [dim]... and {len(items) - 15} more[/dim]")

    _section("New knowledge", report.new_files, "green")
    _section("Changed knowledge", report.changed_files, "blue")
    _section("Vanished knowledge", report.vanished_files, "red")

    _section("New contradictions", report.new_contradictions, "yellow",
             lambda c: f"⚠ {c.get('file_a', '?')}  ↔  {c.get('file_b', '?')}"
                       f"  [dim](confidence {c.get('confidence', 0):.0%})[/dim]")

    _section("Resolved contradictions", report.resolved_contradictions, "green",
             lambda r: f"✓ {r.get('pair_key', '?')[:60]}  →  {r.get('resolution', '?')}")

    _section("Supersession events", report.new_supersessions, "magenta",
             lambda s: f"↷ {s.get('old_path', '?')}"
                       f"  [dim]superseded by[/dim]  {s.get('new_path', '?')}")

    if report.total_changes == 0:
        console.print("\n[green]No knowledge changes in this window.[/green]")
    else:
        console.print(f"\n[bold]{report.summary_line()}[/bold]")

    if not since and update and not report.is_baseline:
        console.print("[dim]Snapshot updated. Use --no-update to diff without saving.[/dim]")


@app.command()
def backlinks(
    note: str = typer.Argument(..., help="Note name or vault path (e.g. 'Threat Model' or 'Projects/Threat Model.md')"),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON"),
):
    """Show Obsidian wikilinks: backlinks to a note and its outgoing links."""
    import json as _json
    from memora.storage.metadata_store import MetadataStore, wikilink_keys_for_path

    config = get_config_or_exit()
    store = MetadataStore(db_path=config.sqlite_path)

    def _key(value: str) -> str:
        q = str(value).strip().replace("\\", "/")
        if q.lower().endswith(".md"):
            q = q[:-3]
        return q.lower()

    files = store.get_all_files()
    note_key = _key(note)
    resolved = next((f.path for f in files if _key(f.path) == note_key), None)
    if resolved is None:
        stem = note_key.rsplit("/", 1)[-1]
        resolved = next(
            (f.path for f in files if _key(f.path).rsplit("/", 1)[-1] == stem),
            None,
        )

    backlinks = store.find_backlinks(resolved or note)
    outgoing = store.get_wikilinks(resolved) if resolved else []

    all_keys = set()
    for f in files:
        all_keys.update(wikilink_keys_for_path(f.path))
    for link in outgoing:
        link["resolved"] = link["target_key"] in all_keys

    if json_output:
        console.print(_json.dumps({
            "note": note,
            "resolved": resolved,
            "backlinks": backlinks,
            "outgoing": outgoing,
        }, indent=2))
        raise typer.Exit(0)

    if resolved:
        console.print(f"[bold]{resolved}[/bold]")
    else:
        console.print(
            f"[yellow]No indexed note matched[/yellow] [bold]{note}[/bold] "
            "— resolving links by name only."
        )

    if backlinks:
        table = Table(title=f"Backlinks ({len(backlinks)})")
        table.add_column("From", overflow="fold")
        table.add_column("Line", justify="right")
        table.add_column("Link", overflow="fold")
        for b in backlinks:
            table.add_row(b["source_path"], str(b["line"]), b["target_raw"])
        console.print(table)
    else:
        console.print("[dim]No backlinks.[/dim]")

    if outgoing:
        table = Table(title=f"Outgoing links ({len(outgoing)})")
        table.add_column("Line", justify="right")
        table.add_column("Link", overflow="fold")
        table.add_column("Target", overflow="fold")
        table.add_column("Status")
        for link in outgoing:
            status = "[green]ok[/green]" if link["resolved"] else "[red]broken[/red]"
            table.add_row(str(link["line"]), link["target_raw"], link["target_key"], status)
        console.print(table)
    elif resolved:
        console.print("[dim]No outgoing links.[/dim]")


@app.command()
def secrets(
    path: str = typer.Option(None, "--path", help="File or directory to scan (default: the vault)"),
    min_severity: str = typer.Option("low", "--min-severity", help="Minimum severity: info, low, medium, high, critical"),
    json_output: bool = typer.Option(False, "--json", help="Emit findings as JSON"),
    entropy: bool = typer.Option(True, "--entropy/--no-entropy", help="Also flag high-entropy strings"),
    exclude: str = typer.Option(None, "--exclude", help="Comma-separated globs to skip (e.g. 'Archive/*,*.tmp.md')"),
    fail_on_found: bool = typer.Option(False, "--fail-on-found", help="Exit 1 when findings meet the threshold"),
):
    """Scan the vault for exposed secrets (API keys, tokens, private keys)."""
    import json as _json
    from memora.security.secrets import (
        Severity,
        at_least,
        scan_text,
        scan_vault,
        summarize,
    )

    try:
        minimum = Severity.parse(min_severity)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)

    config = get_config_or_exit()
    excludes = [p.strip() for p in exclude.split(",") if p.strip()] if exclude else []

    target = Path(path) if path else Path(config.vault_path)
    if target.is_file():
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            console.print(f"[red]Cannot read {target}:[/red] {exc}")
            raise typer.Exit(1)
        findings = scan_text(text, str(target), include_entropy=entropy)
    elif target.is_dir():
        findings = scan_vault(target, include_entropy=entropy, exclude=excludes)
    else:
        console.print(f"[red]Path not found:[/red] {target}")
        raise typer.Exit(1)

    findings = sorted(
        at_least(findings, minimum),
        key=lambda f: (-int(f.severity), f.file, f.line),
    )

    if json_output:
        console.print(_json.dumps([f.to_dict() for f in findings], indent=2))
        raise typer.Exit(1 if (fail_on_found and findings) else 0)

    if not findings:
        console.print(
            f"[green]✓[/green] No secrets found at or above "
            f"[bold]{minimum.name.lower()}[/bold] severity."
        )
        raise typer.Exit(0)

    colors = {
        Severity.CRITICAL: "bold red",
        Severity.HIGH: "red",
        Severity.MEDIUM: "yellow",
        Severity.LOW: "dim",
        Severity.INFO: "dim",
    }
    table = Table(title=f"Potential secrets ({len(findings)})", show_lines=False)
    table.add_column("Severity", no_wrap=True)
    table.add_column("Location", overflow="fold")
    table.add_column("Type", overflow="fold")
    table.add_column("Match (masked)", overflow="fold")
    for f in findings:
        table.add_row(
            f"[{colors[f.severity]}]{f.severity.name}[/]",
            f"{f.file}:{f.line}",
            f.name,
            f.masked,
        )
    console.print(table)

    counts = summarize(findings)
    console.print("  " + ", ".join(
        f"{name}: {count}" for name, count in counts.items() if count
    ))
    console.print(
        "[dim]Matches are masked. Move secrets to a password manager or a "
        ".env outside the vault, then re-index.[/dim]"
    )
    if fail_on_found:
        raise typer.Exit(1)


@app.command()
def doctor(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show detailed output"),
    json_output: bool = typer.Option(False, "--json", "-j", help="Output as JSON"),
):
    """Run system diagnostics to verify MEMORA installation and configuration."""
    from memora.diagnostics import run_doctor

    try:
        config = get_config()
    except Exception as e:
        console.print(f"[red]Configuration error:[/red] {e}")
        config = None

    report = run_doctor(config=config, verbose=verbose, json_output=json_output)

    if not json_output:
        sys.exit(report.exit_code)


if __name__ == "__main__":
    app()
