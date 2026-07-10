"""ReasoningAgent — multi-hop reasoning with knowledge-base grounding.

Pipeline for complex queries (HYPOTHESIS, EXPLANATION, ANALOGY intents):

  Step 1 — Decompose
    LLM breaks the query into 2-4 sub-questions, each answerable independently.

  Step 2 — Retrieve & ground (per sub-question)
    For each sub-question: vector KB lookup + world model lookup.
    Extracted facts are accumulated into a growing context.

  Step 3 — Synthesise
    LLM synthesises a final answer from all accumulated sub-answers and
    the original structured context.

Simple queries (FACTUAL, EQUATION, COMPUTATION, LITERATURE) bypass this agent
and go directly to standard RAG + context builder.

LLM budget: decomposition (1 call) + grounding (1 call/sub-q, max 3) +
            synthesis (1 call) = at most 5 Ollama calls.
"""

import asyncio
import json
import re
from typing import Dict, List, Optional, Tuple

from loguru import logger

from utils.llm import ollama_chat


_DECOMPOSE_SYSTEM = """You are a physics research assistant decomposing a complex question.
Break the question into 2-4 focused sub-questions that together cover the full answer.
Each sub-question should be independently answerable from physics papers or knowledge.

Return ONLY valid JSON:
{"sub_questions": ["sub-question 1", "sub-question 2", ...]}

Keep sub-questions specific and short. No more than 4."""

_GROUND_SYSTEM = """You are a physics expert answering a specific sub-question.
Use ONLY the provided context to answer. Be concise (2-4 sentences).
If the context is insufficient, say "Insufficient context for this sub-question."
Do not speculate beyond what the evidence supports."""

_SYNTHESISE_SYSTEM = """You are a physics research expert synthesising a comprehensive answer.
You have already answered each sub-question with supporting evidence.
Now synthesise a single coherent answer to the original question.

Guidelines:
- Integrate all sub-answers into a flowing, precise response
- Cite paper titles when making specific claims
- Acknowledge unresolved debates or gaps in knowledge
- Use equations where relevant (LaTeX notation)
- Be authoritative but appropriately uncertain where evidence is mixed"""


async def _decompose(query: str) -> List[str]:
    """Break a complex query into sub-questions. Returns 2-4 sub-questions."""
    try:
        resp = await ollama_chat(
            prompt=f"Complex physics question: {query}",
            system=_DECOMPOSE_SYSTEM,
            temperature=0.2,
            task_type="analysis",
        )
        clean = resp.strip().strip("```json").strip("```").strip()
        data = json.loads(clean)
        subs = data.get("sub_questions", [])
        if not subs or not isinstance(subs, list):
            return [query]
        return [str(s) for s in subs[:4] if str(s).strip()]
    except Exception as e:
        logger.debug(f"[reasoning] decompose failed: {e}")
        return [query]


async def _ground_sub_question(
    sub_question: str,
    vector_store,
    sem: asyncio.Semaphore,
) -> Tuple[str, str, List[Dict]]:
    """
    Retrieve papers for a sub-question and generate a grounded sub-answer.
    Returns (sub_question, sub_answer, papers_used).
    """
    async with sem:
        papers: List[Dict] = []
        if vector_store:
            try:
                raw = await vector_store.hybrid_search(sub_question, n_results=5)
                papers = raw[:5]
            except Exception as e:
                logger.debug(f"[reasoning] hybrid search failed: {e}")

        # Build mini-context for grounding
        mini_ctx_parts = []
        for p in papers:
            title = p.get("title", "Untitled")[:60]
            abstract = (p.get("abstract", "")[:200]).strip()
            mini_ctx_parts.append(f"[{title}]: {abstract}")

        mini_ctx = "\n".join(mini_ctx_parts) or "No supporting papers found."

        prompt = (
            f"Sub-question: {sub_question}\n\n"
            f"Available evidence:\n{mini_ctx}"
        )
        try:
            sub_answer = await ollama_chat(
                prompt=prompt,
                system=_GROUND_SYSTEM,
                temperature=0.15,
                task_type="analysis",
            )
        except Exception as e:
            logger.debug(f"[reasoning] grounding call failed: {e}")
            sub_answer = "Could not retrieve a grounded answer for this sub-question."

        return sub_question, sub_answer.strip(), papers


async def _synthesise(
    original_query: str,
    structured_context: str,
    sub_qa_pairs: List[Tuple[str, str]],
) -> str:
    """Synthesise all sub-answers + structured context into a final answer."""
    sub_qa_text = "\n\n".join(
        f"Sub-question: {sq}\nSub-answer: {sa}"
        for sq, sa in sub_qa_pairs
    )
    prompt = (
        f"Original question: {original_query}\n\n"
        f"--- Structured knowledge context ---\n{structured_context[:3000]}\n\n"
        f"--- Sub-question analysis ---\n{sub_qa_text}\n\n"
        f"Now synthesise a complete, authoritative answer to the original question."
    )
    try:
        return await ollama_chat(
            prompt=prompt,
            system=_SYNTHESISE_SYSTEM,
            temperature=0.2,
            task_type="synthesis",
        )
    except Exception as e:
        logger.debug(f"[reasoning] synthesis failed: {e}")
        # Fall back: concatenate sub-answers
        return "\n\n".join(f"**{sq}**\n{sa}" for sq, sa in sub_qa_pairs)


class ReasoningAgent:
    """
    Multi-hop reasoning agent.

    Call `run()` for complex queries; it decomposes, retrieves, grounds,
    and synthesises.  For simple queries use a single-pass LLM call instead.
    """

    def __init__(self, vector_store=None):
        self.vector_store = vector_store

    async def run(
        self,
        query: str,
        structured_context: str,
        papers: Optional[List[Dict]] = None,
    ) -> Dict:
        """
        Full multi-hop reasoning pipeline.

        Returns:
            {
                "answer": str,
                "sub_questions": [str],
                "sub_answers": [{question, answer, papers}],
                "hops": int,
            }
        """
        papers = papers or []

        # Step 1: Decompose
        sub_questions = await _decompose(query)
        if len(sub_questions) <= 1 and sub_questions[0] == query:
            # Could not decompose — single-pass answer
            return await self._single_pass(query, structured_context, papers)

        # Step 2: Retrieve & ground (max 3 concurrent sub-question lookups)
        sem = asyncio.Semaphore(3)
        grounding_results = await asyncio.gather(
            *[_ground_sub_question(sq, self.vector_store, sem) for sq in sub_questions],
            return_exceptions=True,
        )

        sub_qa_pairs: List[Tuple[str, str]] = []
        sub_answers_detail: List[Dict] = []
        all_papers_used: List[Dict] = list(papers)

        for result in grounding_results:
            if isinstance(result, Exception):
                continue
            sq, sa, used_papers = result
            sub_qa_pairs.append((sq, sa))
            sub_answers_detail.append({"question": sq, "answer": sa, "papers": len(used_papers)})
            # Merge unique papers
            existing_ids = {p.get("id", "") for p in all_papers_used}
            for p in used_papers:
                if p.get("id", "") not in existing_ids:
                    all_papers_used.append(p)
                    existing_ids.add(p.get("id", ""))

        # Step 3: Synthesise
        final_answer = await _synthesise(query, structured_context, sub_qa_pairs)

        logger.debug(
            f"[reasoning] query='{query[:60]}' "
            f"hops={len(sub_qa_pairs)} papers_used={len(all_papers_used)}"
        )

        return {
            "answer": final_answer,
            "sub_questions": sub_questions,
            "sub_answers": sub_answers_detail,
            "hops": len(sub_qa_pairs),
            "papers": all_papers_used[:10],
        }

    async def _single_pass(
        self, query: str, structured_context: str, papers: List[Dict]
    ) -> Dict:
        """Fall-back single-pass for queries that don't decompose."""
        prompt = (
            f"{structured_context}\n\n"
            "Answer the [QUERY] above using the structured knowledge provided."
        )
        try:
            answer = await ollama_chat(
                prompt=prompt,
                system=_SYNTHESISE_SYSTEM,
                temperature=0.2,
                task_type="synthesis",
            )
        except Exception as e:
            answer = f"Error generating answer: {e}"

        return {
            "answer": answer,
            "sub_questions": [query],
            "sub_answers": [],
            "hops": 1,
            "papers": papers[:10],
        }


_agent: Optional[ReasoningAgent] = None


def get_reasoning_agent(vector_store=None) -> ReasoningAgent:
    global _agent
    if _agent is None:
        _agent = ReasoningAgent(vector_store=vector_store)
    elif vector_store is not None and _agent.vector_store is None:
        _agent.vector_store = vector_store
    return _agent
