"""
MEMORA MCP Server

Exposes memory capabilities via Model Context Protocol (MCP).
Tools: memorize, search_memory, get_context, list_sources, reindex,
       list_lenses, find_contradictions, knowledge_diff, resurface_memories
       All search results carry provenance (source file, index time,
       embedding model, supersession lineage).
"""

import logging
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from mcp.server.mcpserver import MCPServer
from mcp.server.stdio import stdio_server
from mcp.types import TextContent
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from memora.memory.manager import MemoryManager
from memora.config import get_config


import sys
# Configure logging to stderr ONLY (stdout is strictly reserved for MCP JSON-RPC protocol)
logging.basicConfig(level=logging.INFO, stream=sys.stderr)
logger = logging.getLogger("memora.mcp")


class MemorizeParams(BaseModel):
    """Parameters for memorize tool."""
    content: str = Field(description="Text content to memorize")
    tags: Optional[List[str]] = Field(default=None, description="Optional tags")
    source: Optional[str] = Field(default=None, description="Source description")


class SearchMemoryParams(BaseModel):
    """Parameters for search_memory tool."""
    query: str = Field(description="Search query")
    k: int = Field(default=10, description="Number of results", ge=1, le=50)
    mode: str = Field(default="hybrid", description="Search mode: hybrid, keyword, or vector")
    file_paths: Optional[List[str]] = Field(default=None, description="Filter by file paths")
    tags: Optional[List[str]] = Field(default=None, description="Filter by tags")
    lens: Optional[str] = Field(default=None, description="Search lens: all, code-review, research, journaling, decision-log")
    rerank: Optional[str] = Field(default=None, description="Reranker: lexical, cross-encoder, or none")


class GetContextParams(BaseModel):
    """Parameters for get_context tool."""
    topic: str = Field(description="Topic to retrieve context for")
    k: int = Field(default=5, description="Number of chunks", ge=1, le=20)
    mode: str = Field(default="hybrid", description="Search mode")
    max_chars: int = Field(default=3000, description="Maximum context characters", ge=500, le=10000)
    lens: Optional[str] = Field(default=None, description="Search lens: all, code-review, research, journaling, decision-log")
    rerank: Optional[str] = Field(default=None, description="Reranker: lexical, cross-encoder, or none")


class ListSourcesParams(BaseModel):
    """Parameters for list_sources tool."""
    limit: Optional[int] = Field(default=None, description="Maximum sources to list (default: None for all)", ge=1)


class ReindexParams(BaseModel):
    """Parameters for reindex tool."""
    full: bool = Field(default=False, description="Full re-index (ignore change detection)")


class MemoraMCPServer:
    """
    MEMORA MCP Server implementation.

    Exposes memory tools via MCP protocol.
    """

    def __init__(self, memory_manager: Optional["MemoryManager"] = None):
        self.config = get_config()
        self._memory_manager = memory_manager
        self.server = MCPServer("memora")
        self._register_tools()

    @property
    def memory_manager(self) -> "MemoryManager":
        """Lazy-loaded MemoryManager to ensure instant MCP startup and tool listing."""
        if self._memory_manager is None:
            logger.info("Initializing MemoryManager (lazy load)...")
            from memora.memory.manager import MemoryManager
            self._memory_manager = MemoryManager()
        return self._memory_manager

    @property
    def _memora_version(self) -> str:
        try:
            from memora import __version__
            return __version__
        except Exception:
            return "unknown"

    def _enrich_with_provenance(self, results) -> None:
        """Best-effort provenance attachment (never breaks a search)."""
        try:
            from memora.retrieval.provenance import ProvenanceEnricher
            store = self.memory_manager.indexer.metadata_store
            ProvenanceEnricher(
                metadata_store=store,
                memora_version=self._memora_version,
            ).enrich(results)
        except Exception as e:
            logger.debug(f"Provenance enrichment skipped: {e}")

    def _register_tools(self) -> None:
        """Register all MCP tools using MCP 2.3.0 API."""

        # memorize tool
        @self.server.tool()
        async def memorize(
            content: str,
            tags: Optional[List[str]] = None,
            source: Optional[str] = None,
        ) -> str:
            """Capture knowledge into memory."""
            try:
                result = self.memory_manager.memorize(
                    content=content,
                    tags=tags,
                    source=source,
                )

                if result.success:
                    return f"✅ Memorized {result.chunk_count} chunks\nChunk IDs: {', '.join(result.chunk_ids)}"
                else:
                    raise ValueError(f"Failed to memorize: {result.message}")
            except Exception as e:
                logger.error(f"Memorize error: {e}")
                raise ValueError(f"Error: {e}")

        # search_memory tool
        @self.server.tool()
        async def search_memory(
            query: str,
            k: int = 10,
            mode: str = "hybrid",
            file_paths: Optional[List[str]] = None,
            tags: Optional[List[str]] = None,
            lens: Optional[str] = None,
            rerank: Optional[str] = None,
        ) -> str:
            """Search memory using hybrid search.

            Use `lens` to view results through a workflow preset
            (all, code-review, research, journaling, decision-log) and
            `rerank` ("lexical") to boost results whose content matches
            the query terms.
            """
            try:
                results = self.memory_manager.search(
                    query=query,
                    k=k,
                    mode=mode,
                    file_paths=file_paths,
                    tags=tags,
                    lens=lens,
                    rerank=rerank,
                )

                if not results:
                    return "No results found"

                # Attach full provenance (source, index time, model, lineage)
                self._enrich_with_provenance(results)

                # Format results
                lines = [f"Found {len(results)} results for: '{query}'\n"]
                for i, r in enumerate(results, 1):
                    source_info = r.file_path
                    if r.heading_path:
                        source_info += f" > {r.heading_path}"

                    score_info = f"RRF: {r.rrf_score:.3f}"
                    if r.keyword_score is not None:
                        score_info += f" | KW: {r.keyword_score:.3f}"
                    if r.vector_score is not None:
                        score_info += f" | Vec: {r.vector_score:.3f}"

                    # Temporal lineage marker
                    lineage = ""
                    if getattr(r, "superseded_by", None):
                        lineage = (f" | ⏳ **SUPERSEDED by {', '.join(r.superseded_by)}** "
                                   "(information below may be outdated)")

                    # Truncate content for display
                    content_preview = r.content[:200] + "..." if len(r.content) > 200 else r.content

                    lines.append(f"**{i}.** [{source_info}] ({score_info}){lineage}")
                    lines.append(f"    {content_preview}")

                    prov = getattr(r, "provenance", None)
                    if prov:
                        from memora.retrieval.provenance import ProvenanceEnricher
                        lines.append(f"    [provenance] {ProvenanceEnricher.format_line(prov)}")
                    lines.append("")

                return "\n".join(lines)
            except Exception as e:
                logger.error(f"Search error: {e}")
                raise ValueError(f"Error: {e}")

        # get_context tool
        @self.server.tool()
        async def get_context(
            topic: str,
            k: int = 5,
            mode: str = "hybrid",
            max_chars: int = 3000,
            lens: Optional[str] = None,
            rerank: Optional[str] = None,
        ) -> str:
            """Get formatted context for a topic.

            Supports the same `lens` and `rerank` options as search_memory.
            """
            try:
                result = self.memory_manager.get_context(
                    topic=topic,
                    k=k,
                    mode=mode,
                    max_chars=max_chars,
                    lens=lens,
                    rerank=rerank,
                )

                if not result["context"]:
                    return result["message"]

                # Provenance footer: one trust line per source chunk
                chunks = result.get("chunks") or []
                if chunks and isinstance(chunks[0], dict) and "result" not in chunks[0]:
                    # manager returns dicts with SearchResult payloads under key
                    pass
                try:
                    raw_results = result.get("_results") or []
                    if raw_results:
                        self._enrich_with_provenance(raw_results)
                except Exception:
                    raw_results = []

                response = (
                    f"Context for: '{topic}'\n"
                    f"{result['message']}\n"
                    f"Total: {result['total_chars']} chars from {result['chunk_count']} chunks\n\n"
                    f"---\n\n"
                    f"{result['context']}"
                )

                if raw_results:
                    from memora.retrieval.provenance import ProvenanceEnricher
                    prov_lines = [ProvenanceEnricher.format_line(r.provenance)
                                  for r in raw_results if getattr(r, "provenance", None)]
                    if prov_lines:
                        response += ("\n\n---\nProvenance:\n"
                                     + "\n".join(f"- {p}" for p in prov_lines))

                return response
            except Exception as e:
                logger.error(f"Get context error: {e}")
                raise ValueError(f"Error: {e}")

        # list_sources tool
        @self.server.tool()
        async def list_sources(limit: Optional[int] = None) -> str:
            """List indexed source files."""
            try:
                sources = self.memory_manager.list_sources(limit=limit)

                if not sources:
                    return "No sources indexed"

                lines = [f"Indexed Sources ({len(sources)} shown):\n"]
                for s in sources:
                    status_emoji = "✅" if s["status"] == "indexed" else "⚠️" if s["status"] == "modified" else "🗑️"
                    lines.append(
                        f"{status_emoji} **{s['path']}**\n"
                        f"   Status: {s['status']} | Chunks: {s['chunk_count']} | "
                        f"Size: {s['size']} bytes | Indexed: {s['indexed_at']}"
                    )

                return "\n\n".join(lines)
            except Exception as e:
                logger.error(f"List sources error: {e}")
                raise ValueError(f"Error: {e}")

        # reindex tool
        @self.server.tool()
        async def reindex(full: bool = False) -> str:
            """Trigger vault re-indexing."""
            try:
                result = self.memory_manager.reindex(full=full)

                response = (
                    f"Re-indexing {'complete' if not result['errors'] else 'completed with errors'}\n\n"
                    f"Files processed: {result['files_processed']}\n"
                    f"Files indexed: {result['files_indexed']}\n"
                    f"Files skipped: {result['files_skipped']}\n"
                    f"Files deleted: {result['files_deleted']}\n"
                    f"Chunks created: {result['chunks_created']}\n"
                    f"Chunks deleted: {result['chunks_deleted']}\n"
                    f"Duration: {result['duration_seconds']:.2f}s\n"
                )

                if result['errors']:
                    response += f"\nErrors ({len(result['errors'])}):\n"
                    for err in result['errors'][:5]:
                        response += f"  - {err}\n"
                    if len(result['errors']) > 5:
                        response += f"  ... and {len(result['errors']) - 5} more\n"

                return response
            except Exception as e:
                logger.error(f"Reindex error: {e}")
                raise ValueError(f"Error: {e}")

        # list_lenses tool
        @self.server.tool()
        async def list_lenses() -> str:
            """List available search lenses that can be passed to search_memory."""
            try:
                from memora.retrieval.lenses import list_lenses as _lenses

                listing = _lenses()
                lines = ["Available lenses (pass as `lens` to search_memory):\n"]
                for name, desc in listing.items():
                    lines.append(f"- **{name}**: {desc}")
                return "\n".join(lines)
            except Exception as e:
                logger.error(f"List lenses error: {e}")
                raise ValueError(f"Error: {e}")

        # find_contradictions tool
        @self.server.tool()
        async def find_contradictions(
            max_pairs: int = 10,
        ) -> str:
            """Scan the vault for notes that likely contradict each other.

            Returns pairs of chunks with a confidence score and the signals
            detected (negation flips, opposing terms, numeric mismatches).
            """
            try:
                from memora.memory.contradiction import ContradictionDetector

                mm = self.memory_manager
                detector = ContradictionDetector(
                    vector_search=getattr(mm.hybrid_search, "vector_search", None),
                    keyword_search=mm.hybrid_search.keyword_search,
                )
                all_pairs = detector.detect()
                pairs = all_pairs[:max(1, min(max_pairs, 50))]

                # Record sightings so knowledge_diff can report "new since X"
                try:
                    from memora.memory.contradiction import pair_key as _pk
                    store = mm.indexer.metadata_store
                    store.record_sightings([
                        {"pair_key": _pk(p.chunk_id_a, p.chunk_id_b),
                         "file_a": p.file_path_a, "file_b": p.file_path_b,
                         "confidence": p.confidence}
                        for p in all_pairs
                    ])
                except Exception:
                    pass

                if not pairs:
                    return "No contradictions detected."

                lines = [f"Found {len(pairs)} potential contradiction(s):\n"]
                for i, p in enumerate(pairs, 1):
                    lines.append(f"**{i}.** confidence {p.confidence:.0%}"
                                 + (f" | similarity {p.similarity:.2f}" if p.similarity else ""))
                    lines.append(f"  A [{p.file_path_a}]: {p.content_a[:150]}...")
                    lines.append(f"  B [{p.file_path_b}]: {p.content_b[:150]}...")
                    lines.append(f"  signals: {', '.join(p.signals)}\n")
                return "\n".join(lines)
            except Exception as e:
                logger.error(f"Find contradictions error: {e}")
                raise ValueError(f"Error: {e}")

        # resolve_contradiction tool
        @self.server.tool()
        async def resolve_contradiction(
            chunk_id_a: str,
            chunk_id_b: str,
            resolution: str,
        ) -> str:
            """Resolve a contradiction pair found by find_contradictions.

            resolution must be one of:
              - "a_over_b": A supersedes B (B demoted in future searches)
              - "b_over_a": B supersedes A (A demoted)
              - "dismiss": reviewed, not a real contradiction (never re-reported)
            """
            try:
                from memora.memory.contradiction import ContradictionDetector, pair_key

                if resolution not in ("a_over_b", "b_over_a", "dismiss"):
                    raise ValueError(f"Invalid resolution: {resolution}. "
                                     "Use a_over_b, b_over_a, or dismiss")

                mm = self.memory_manager
                store = mm.indexer.metadata_store

                # Pull the pair's file paths from the FTS index
                paths: Dict[str, str] = {}
                for cid in (chunk_id_a, chunk_id_b):
                    chunks = store.get_chunks_by_id(cid)
                    if chunks:
                        paths[cid] = chunks[0]["file_path"]
                if len(paths) < 2:
                    raise ValueError("One or both chunk ids not found in the index")

                from memora.memory.contradiction import ContradictionPair
                pair = ContradictionPair(
                    chunk_id_a=chunk_id_a, chunk_id_b=chunk_id_b,
                    file_path_a=paths[chunk_id_a], file_path_b=paths[chunk_id_b],
                    content_a="", content_b="",
                    signals=["resolved-by-agent"],
                )
                detector = ContradictionDetector(
                    vector_search=getattr(mm.hybrid_search, "vector_search", None),
                    keyword_search=mm.hybrid_search.keyword_search,
                    store=store,
                )
                detector.resolve(pair, resolution)
                key = pair_key(chunk_id_a, chunk_id_b)

                if resolution == "dismiss":
                    return f"Pair {key} dismissed — will not be re-reported."
                winner = paths[chunk_id_a] if resolution == "a_over_b" else paths[chunk_id_b]
                loser = paths[chunk_id_b] if resolution == "a_over_b" else paths[chunk_id_a]
                return (f"Resolved: '{loser}' superseded by '{winner}'. "
                        "Future searches prefer the surviving note.")
            except Exception as e:
                logger.error(f"Resolve contradiction error: {e}")
                raise ValueError(f"Error: {e}")

        # supersede_note tool
        @self.server.tool()
        async def supersede_note(
            new_path: str,
            old_path: str,
            reason: Optional[str] = None,
        ) -> str:
            """Record that one note replaces another (temporal memory lineage).

            The old note is demoted in future searches and annotated with
            'superseded by' lineage, so queries return current truth first.
            """
            try:
                store = self.memory_manager.indexer.metadata_store
                if new_path == old_path:
                    raise ValueError("A note cannot supersede itself")
                created = store.add_supersession(new_path, old_path, reason=reason)
                if created:
                    return (f"Recorded: '{old_path}' superseded by '{new_path}'"
                            + (f" ({reason})" if reason else "")
                            + "\nSearches now demote the old note and show lineage.")
                existing = store.get_superseded_by(old_path)
                return (f"Link already exists. '{old_path}' is superseded by: "
                        + ", ".join(s["new_path"] for s in existing))
            except Exception as e:
                logger.error(f"Supersede error: {e}")
                raise ValueError(f"Error: {e}")

        # list_supersessions tool
        @self.server.tool()
        async def list_supersessions() -> str:
            """List all supersession lineage links (which notes replaced which)."""
            try:
                store = self.memory_manager.indexer.metadata_store
                rows = store.get_supersessions()
                if not rows:
                    return "No supersession links recorded."
                import time as _time
                lines = [f"Supersession lineage ({len(rows)} links, newest first):\n"]
                for r in rows:
                    when = _time.strftime("%Y-%m-%d", _time.localtime(r["created_at"] / 1000))
                    lines.append(f"- ~~{r['old_path']}~~ → **{r['new_path']}** ({when})"
                                 + (f" — {r['reason']}" if r["reason"] else ""))
                return "\n".join(lines)
            except Exception as e:
                logger.error(f"List supersessions error: {e}")
                raise ValueError(f"Error: {e}")

        # knowledge_diff tool
        @self.server.tool()
        async def knowledge_diff(
            since: Optional[str] = None,
        ) -> str:
            """Report how the vault's knowledge changed.

            With `since` (e.g. "2w", "7d", "12h"): everything recorded in that
            window. Without: diff against the last stored snapshot (first run
            creates the baseline). Covers new/changed/vanished notes, new and
            resolved contradictions, and supersession lineage events.
            """
            try:
                from memora.knowledge_diff import KnowledgeDiffEngine

                store = self.memory_manager.indexer.metadata_store
                engine = KnowledgeDiffEngine(metadata_store=store)
                report = (engine.diff_since(since) if since
                          else engine.diff_against_snapshot(update=True))

                if report.is_baseline:
                    return ("Baseline snapshot created. Ask me again after more "
                            "notes are ingested and I can report what changed.")

                lines = [f"Knowledge diff ({report.mode} mode"
                         + (f", since {report.since_iso}" if report.since_iso else "")
                         + f") — {report.total_changes} change(s):\n"]

                if report.new_files:
                    lines.append(f"**New knowledge ({len(report.new_files)}):**")
                    lines += [f"- {p}" for p in report.new_files[:10]]
                if report.changed_files:
                    lines.append(f"**Changed ({len(report.changed_files)}):**")
                    lines += [f"- {p}" for p in report.changed_files[:10]]
                if report.vanished_files:
                    lines.append(f"**Vanished ({len(report.vanished_files)}):**")
                    lines += [f"- {p}" for p in report.vanished_files[:10]]
                for c in report.new_contradictions[:5]:
                    lines.append(f"- New contradiction: {c.get('file_a', '?')} <-> "
                                 f"{c.get('file_b', '?')}")
                for r in report.resolved_contradictions[:5]:
                    lines.append(f"- Resolved: {r.get('resolution')} "
                                 f"({r.get('pair_key', '')[:50]})")
                for s in report.new_supersessions[:5]:
                    lines.append(f"- '{s.get('old_path', '?')}' superseded by "
                                 f"'{s.get('new_path', '?')}'")

                if report.total_changes == 0:
                    lines.append("No knowledge changes in this window.")
                return "\n".join(lines)
            except Exception as e:
                logger.error(f"Knowledge diff error: {e}")
                raise ValueError(f"Error: {e}")

        # resurface_memories tool
        @self.server.tool()
        async def resurface_memories(
            limit: int = 5,
            min_age_days: float = 60.0,
        ) -> str:
            """Surface stale but valuable notes the user hasn't touched lately.

            Memory strength decays with a 90-day half-life since the note was
            last indexed. Returns the highest-staleness × importance notes —
            good candidates to ask the user "is this still true?".
            """
            try:
                from memora.memory.resurfacing import ResurfacingEngine

                store = self.memory_manager.indexer.metadata_store
                engine = ResurfacingEngine(metadata_store=store)
                items = engine.resurface(
                    limit=max(1, min(limit, 25)),
                    min_age_days=max(1.0, float(min_age_days)))

                if not items:
                    return "Nothing stale enough to resurface — memory is fresh."

                lines = [f"{len(items)} note(s) worth revisiting "
                         "(low strength = untouched longer):\n"]
                for i, item in enumerate(items, 1):
                    lines.append(
                        f"**{i}.** {item.path}\n"
                        f"   strength {item.strength:.0%} | age {item.age_days:.0f}d | "
                        f"{item.chunk_count} chunks"
                        + (f" | sections: {', '.join(item.heading_sample)}"
                           if item.heading_sample else ""))
                lines.append("\nConsider asking the user whether these notes are still accurate.")
                return "\n".join(lines)
            except Exception as e:
                logger.error(f"Resurface error: {e}")
                raise ValueError(f"Error: {e}")

    async def run_stdio(self) -> None:
        """Run server with stdio transport (for Claude Desktop)."""
        async with stdio_server() as (read_stream, write_stream):
            await self.server._lowlevel_server.run(
                read_stream,
                write_stream,
                self.server._lowlevel_server.create_initialization_options(),
            )

    async def run_http(self, host: str = "127.0.0.1", port: int = 8080) -> None:
        """Run server with HTTP transport (streamable-http)."""
        from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
        from starlette.applications import Starlette
        from starlette.routing import Mount

        # Create session manager for streamable-http
        session_manager = StreamableHTTPSessionManager(
            self.server._lowlevel_server,
            event_store=None,  # In-memory by default
        )

        app = Starlette(routes=[
            Mount("/", app=session_manager.streamable_http_app()),
        ])

        import uvicorn
        config = uvicorn.Config(app, host=host, port=port, log_level="info")
        server = uvicorn.Server(config)
        await server.serve()


def create_server(memory_manager: Optional["MemoryManager"] = None) -> MemoraMCPServer:
    """Factory function to create MEMORA MCP server."""
    return MemoraMCPServer(memory_manager)


# =========================================================================
# CLI Entry Point
# =========================================================================

async def _async_main():
    """Async main entry point for running the MCP server."""
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(line_buffering=True)

    config = get_config()
    config.ensure_dirs()
    config.log_resolved_paths()

    server = create_server()

    if len(sys.argv) > 1 and sys.argv[1] == "http":
        host = sys.argv[2] if len(sys.argv) > 2 else config.mcp_host
        port = int(sys.argv[3]) if len(sys.argv) > 3 else config.mcp_port
        logger.info(f"Starting MEMORA MCP server on HTTP {host}:{port}")
        await server.run_http(host, port)
    else:
        logger.info("Starting MEMORA MCP server on stdio")
        await server.run_stdio()


def main():
    """Sync entry point for console scripts (e.g. memora-server.exe)."""
    import asyncio
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()