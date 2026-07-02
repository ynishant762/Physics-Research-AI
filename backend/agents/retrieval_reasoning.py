"""Retrieval and Reasoning Agent — hybrid RAG + graph traversal."""

from typing import List, Dict
from loguru import logger
from utils.llm import ollama_chat, PRIMARY_MODEL
from monitoring.telemetry import trace_agent


class RetrievalReasoningAgent:
    def __init__(self, vector_store, graph_store):
        self.vector_store = vector_store
        self.graph_store = graph_store

    @trace_agent("retrieval_reasoning")
    async def retrieve_and_reason(self, query: str, papers: List[Dict]) -> Dict:
        """Build an evidence package from vector search + graph traversal."""
        # Semantic search in vector store
        semantic_results = await self.vector_store.search_papers(query, n_results=8)

        # Graph traversal for related concepts
        graph_papers = await self.graph_store.find_papers_by_concept(query.split()[0])

        # Build context for reasoning
        context_parts = []
        for i, r in enumerate(semantic_results[:5]):
            meta = r.get("metadata", {})
            context_parts.append(
                f"[{i+1}] {meta.get('title', 'Unknown')} ({meta.get('year', '')})\n"
                f"Source: {meta.get('source', '')}\n"
                f"Excerpt: {r.get('text', '')[:300]}"
            )

        for paper in papers[:5]:
            context_parts.append(
                f"• {paper.get('title', '')} ({paper.get('year', '')})\n"
                f"  {paper.get('abstract', '')[:300]}"
            )

        context = "\n\n".join(context_parts)

        synthesis = await ollama_chat(
            prompt=f"""
Query: {query}

Available Evidence:
{context}

Synthesize the key insights from this evidence relevant to the query.
Focus on:
1. Main findings and consensus
2. Key methodologies used
3. Remaining open questions
4. How results relate to each other
""",
            system="You are a physics research synthesis expert. Be precise and cite paper numbers like [1], [2] etc.",
            model=PRIMARY_MODEL,
        )

        return {
            "semantic_matches": semantic_results[:5],
            "graph_matches": graph_papers[:5],
            "synthesis": synthesis,
            "evidence_count": len(semantic_results) + len(graph_papers),
        }
