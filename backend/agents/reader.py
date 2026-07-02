"""Reader Agent — reads and processes uploaded PDFs.

Phase 5 change: chunk upsert loop was sequential.
Now all chunks are upserted concurrently under Semaphore(4).

Semaphore(4) chosen because ChromaDB's embedded PersistentClient uses SQLite
under the hood — high write concurrency does not improve throughput and can
cause lock contention. 4 concurrent upserts provides good parallelism without
hammering the single SQLite file.

The graph write (add_paper) is issued after all chunks are indexed, not because
of a real dependency but to avoid interleaving its Neo4j bolt connection with the
ChromaDB writes. The graph node stores paper-level metadata, not chunk data.
"""

import asyncio
import uuid
from typing import Dict
from loguru import logger
from utils.parsers import parse_pdf, chunk_text
from monitoring.telemetry import trace_agent

# Cap concurrent ChromaDB chunk upserts — embedded SQLite doesn't scale linearly
_CHUNK_SEM = asyncio.Semaphore(4)


class ReaderAgent:
    def __init__(self, vector_store, graph_store):
        self.vector_store = vector_store
        self.graph_store = graph_store

    @trace_agent("reader")
    async def process_pdf(self, file_path: str, metadata: Dict = None) -> Dict:
        """Parse PDF, index all chunks concurrently, then write graph node."""
        metadata = metadata or {}
        parsed = await asyncio.to_thread(parse_pdf, file_path)

        paper_id = metadata.get("id") or str(uuid.uuid4())[:8]
        title = parsed.get("title") or metadata.get("title", "Unknown")
        full_text = parsed.get("full_text", "")

        # ── Parallel chunk upserts (Phase 5) ──────────────────────────────────
        # Previously a sequential loop: 20 chunks × ~500ms each = up to 10s.
        # Now all chunks submitted concurrently under Semaphore(4): ~2–3s total.
        chunks = chunk_text(full_text, chunk_size=800, overlap=150)

        base_metadata = {
            "paper_id": paper_id,
            "title": title,
            "source": "upload",
            **{k: str(v)[:200] for k, v in metadata.items()},
        }

        async def _upsert_chunk(i: int, chunk: str) -> None:
            async with _CHUNK_SEM:
                await self.vector_store.upsert_paper(
                    paper_id=f"{paper_id}_chunk{i}",
                    text=chunk,
                    metadata={**base_metadata, "chunk": i},
                )

        chunk_results = await asyncio.gather(
            *[_upsert_chunk(i, chunk) for i, chunk in enumerate(chunks[:20])],
            return_exceptions=True,
        )
        failures = [r for r in chunk_results if isinstance(r, BaseException)]
        if failures:
            logger.warning(
                f"[reader] {len(failures)}/{len(chunk_results)} chunk upserts failed "
                f"for '{title}': {failures[0]}"
            )
        chunks_ok = len(chunk_results) - len(failures)

        # Graph node is paper-level, not chunk-level — issue after chunks are done.
        await self.graph_store.add_paper(
            paper_id=paper_id,
            title=title,
            year=metadata.get("year", 0),
            authors=metadata.get("authors", []),
            concepts=[],
            methods=[],
        )

        return {
            "id": paper_id,
            "title": title,
            "abstract": parsed.get("abstract", ""),
            "page_count": parsed.get("page_count", 0),
            "sections": parsed.get("sections", []),
            "reference_count": len(parsed.get("references", [])),
            "full_text": full_text[:5000],
            "indexed": chunks_ok > 0,
            "chunks_indexed": chunks_ok,
            "chunks_failed": len(failures),
        }
