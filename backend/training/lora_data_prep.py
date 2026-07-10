"""LoRA fine-tuning data preparation — export instruction-following pairs.

Exports training data from the indexed corpus into Alpaca-format JSONL
(instruction, input, output triples) suitable for LoRA fine-tuning of
qwen2.5 or any other Ollama-compatible model via llama.cpp / Unsloth.

Data sources (all local, no external calls):
  1. ChromaDB papers → paper summarisation instruction pairs
  2. equations table → LaTeX interpretation pairs
  3. claims table → claim → supporting paper pairs
  4. wm_hypotheses → hypothesis explanation pairs
  5. contradictions table → debate analysis pairs
  6. knowledge_evolution → temporal reasoning pairs
  7. Physics StackExchange (if indexed) → Q&A pairs

Output format (Alpaca):
  {"instruction": "...", "input": "...", "output": "..."}

Run from CLI:
  python -m training.lora_data_prep --output physics_lora.jsonl --limit 5000

Or import and call export_all() programmatically.
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import AsyncIterator, Dict, List, Optional

from loguru import logger

from db.database import AsyncSessionLocal
from sqlalchemy import text as sa_text


_DEFAULT_OUTPUT = "physics_lora.jsonl"
_SYSTEM_PROMPT = (
    "You are PhysicsAI, an expert physics research assistant. "
    "Answer questions precisely, using equations in LaTeX notation and citing evidence."
)


# ── Data generators ────────────────────────────────────────────────────────────

async def _papers_pairs(limit: int = 2000) -> AsyncIterator[Dict]:
    """Generate instruction pairs from indexed paper abstracts."""
    try:
        # Pull from ChromaDB via VectorStore list_papers
        from memory.vector_store import VectorStore
        vs = VectorStore()
        await vs.initialize()
        offset = 0
        batch = 100
        while offset < limit:
            papers = await vs.list_papers(limit=batch, offset=offset)
            if not papers:
                break
            for p in papers:
                title    = p.get("title", "")
                abstract = p.get("document", "")
                if not title or not abstract or len(abstract) < 100:
                    continue
                yield {
                    "instruction": "Summarize the key findings and contributions of this physics paper.",
                    "input": f"Title: {title}\n\nAbstract: {abstract[:600]}",
                    "output": f"This paper '{title}' presents: {abstract[:400]}",
                    "source": "paper_summary",
                }
                yield {
                    "instruction": "What physics concepts and methods does this paper use?",
                    "input": f"Title: {title}\n\nAbstract: {abstract[:600]}",
                    "output": (
                        f"Based on the abstract of '{title}', the paper employs "
                        f"concepts and methods described in: {abstract[:300]}"
                    ),
                    "source": "paper_concepts",
                }
            offset += batch
    except Exception as e:
        logger.debug(f"[lora_prep] papers pairs failed: {e}")


async def _equations_pairs(limit: int = 1000) -> AsyncIterator[Dict]:
    """Generate equation interpretation pairs from the equations table."""
    try:
        async with AsyncSessionLocal() as session:
            rows = (await session.execute(
                sa_text("""
                    SELECT latex, physical_domain, equation_type, context, variables
                    FROM equations
                    WHERE context IS NOT NULL AND LENGTH(context) > 20
                    LIMIT :lim
                """),
                {"lim": limit},
            )).fetchall()

        for row in rows:
            latex, domain, etype, context, variables = row
            if not latex or not context:
                continue

            var_str = ""
            if variables:
                try:
                    vd = variables if isinstance(variables, dict) else json.loads(variables)
                    var_str = ", ".join(f"{k}: {v}" for k, v in list(vd.items())[:5])
                except Exception:
                    pass

            yield {
                "instruction": f"Explain this physics equation from the domain of {domain or 'physics'}.",
                "input": f"Equation: ${latex}$",
                "output": (
                    f"This is a {etype or 'physics'} equation in {domain or 'physics'}. "
                    f"{context}"
                    + (f" Variables: {var_str}." if var_str else "")
                ),
                "source": "equation_explanation",
            }

            if var_str:
                yield {
                    "instruction": "What are the physical variables and their meanings in this equation?",
                    "input": f"Equation: ${latex}$",
                    "output": f"In the equation ${latex}$, the variables are: {var_str}.",
                    "source": "equation_variables",
                }
    except Exception as e:
        logger.debug(f"[lora_prep] equations pairs failed: {e}")


async def _claims_pairs(limit: int = 1000) -> AsyncIterator[Dict]:
    """Generate claim validation pairs from the claims table."""
    try:
        async with AsyncSessionLocal() as session:
            rows = (await session.execute(
                sa_text("""
                    SELECT claim_text, claim_type, paper_title, year, confidence
                    FROM claims
                    WHERE LENGTH(claim_text) > 50
                    ORDER BY confidence DESC NULLS LAST
                    LIMIT :lim
                """),
                {"lim": limit},
            )).fetchall()

        for row in rows:
            claim_text, claim_type, paper_title, year, confidence = row
            if not claim_text:
                continue
            yield {
                "instruction": "Is this a well-established scientific finding or a hypothesis?",
                "input": f"Claim: {claim_text}",
                "output": (
                    f"This is a {claim_type or 'scientific'} claim from "
                    f"'{paper_title or 'a physics paper'}' ({year or 'unknown year'}). "
                    f"Confidence level: {confidence or 'moderate'}."
                ),
                "source": "claim_classification",
            }
    except Exception as e:
        logger.debug(f"[lora_prep] claims pairs failed: {e}")


async def _hypotheses_pairs(limit: int = 500) -> AsyncIterator[Dict]:
    """Generate hypothesis discussion pairs from wm_hypotheses."""
    try:
        async with AsyncSessionLocal() as session:
            rows = (await session.execute(
                sa_text("""
                    SELECT title, hypothesis, concepts, plausibility, novelty_score, status
                    FROM wm_hypotheses
                    WHERE LENGTH(hypothesis) > 50
                    LIMIT :lim
                """),
                {"lim": limit},
            )).fetchall()

        for row in rows:
            title, hypothesis, concepts, plausibility, novelty, status = row
            concepts_str = ", ".join(concepts[:4]) if isinstance(concepts, list) else str(concepts or "")
            yield {
                "instruction": "Evaluate this physics research hypothesis.",
                "input": f"Hypothesis: {hypothesis}",
                "output": (
                    f"This hypothesis titled '{title}' connects {concepts_str}. "
                    f"Assessed plausibility: {plausibility or 'unknown'}. "
                    f"Novelty score: {novelty or 'unknown'}. Status: {status}."
                ),
                "source": "hypothesis_evaluation",
            }
    except Exception as e:
        logger.debug(f"[lora_prep] hypotheses pairs failed: {e}")


async def _contradictions_pairs(limit: int = 300) -> AsyncIterator[Dict]:
    """Generate scientific debate pairs from the contradictions table."""
    try:
        async with AsyncSessionLocal() as session:
            rows = (await session.execute(
                sa_text("""
                    SELECT topic, claim_a_text, claim_b_text, severity, context
                    FROM contradictions
                    WHERE claim_a_text IS NOT NULL AND claim_b_text IS NOT NULL
                    LIMIT :lim
                """),
                {"lim": limit},
            )).fetchall()

        for row in rows:
            topic, claim_a, claim_b, severity, context = row
            if not claim_a or not claim_b:
                continue
            yield {
                "instruction": f"Explain the scientific debate on the topic: {topic or 'this physics topic'}.",
                "input": (
                    f"Claim A: {claim_a[:200]}\n"
                    f"Claim B: {claim_b[:200]}"
                ),
                "output": (
                    f"There is a {('high' if (severity or 0) > 0.6 else 'moderate')} "
                    f"tension on '{topic}'. "
                    f"One perspective holds that {claim_a[:150]}, while another "
                    f"argues that {claim_b[:150]}. "
                    + (f"Context: {context[:150]}" if context else "")
                ),
                "source": "contradiction_debate",
            }
    except Exception as e:
        logger.debug(f"[lora_prep] contradictions pairs failed: {e}")


async def _stackexchange_pairs(limit: int = 1000) -> AsyncIterator[Dict]:
    """Extract Q&A pairs from indexed StackExchange content."""
    try:
        from memory.vector_store import VectorStore
        vs = VectorStore()
        await vs.initialize()
        items = await vs.list_papers(limit=limit)
        for item in items:
            if item.get("source") != "physics_stackexchange":
                continue
            doc = item.get("document", "")
            if "Q:" not in doc or "A:" not in doc:
                continue
            # Parse Q/A
            q_part = doc.split("A:")[0].replace("Q:", "").strip()
            a_part = doc.split("A:", 1)[-1].strip() if "A:" in doc else ""
            if not q_part or not a_part or len(a_part) < 50:
                continue
            yield {
                "instruction": q_part[:300],
                "input": "",
                "output": a_part[:600],
                "source": "stackexchange_qa",
            }
    except Exception as e:
        logger.debug(f"[lora_prep] stackexchange pairs failed: {e}")


# ── Main export ────────────────────────────────────────────────────────────────

async def export_all(
    output_path: str = _DEFAULT_OUTPUT,
    limit: int = 5000,
    include_system: bool = True,
) -> int:
    """
    Export all training pairs to a JSONL file.

    Args:
        output_path: Output file path (.jsonl)
        limit: Maximum total training examples
        include_system: If True, wrap each pair with the system prompt (chat format)
    Returns:
        Number of examples written
    """
    out = Path(output_path)
    count = 0
    per_limit = limit // 6  # distribute across sources

    generators = [
        _papers_pairs(per_limit),
        _equations_pairs(per_limit),
        _claims_pairs(per_limit),
        _hypotheses_pairs(per_limit // 2),
        _contradictions_pairs(per_limit // 3),
        _stackexchange_pairs(per_limit),
    ]

    with out.open("w", encoding="utf-8") as f:
        for gen in generators:
            async for item in gen:
                if count >= limit:
                    break
                if include_system:
                    # Alpaca format with system prompt
                    record = {
                        "system":      _SYSTEM_PROMPT,
                        "instruction": item["instruction"],
                        "input":       item["input"],
                        "output":      item["output"],
                        "source":      item.get("source", "unknown"),
                    }
                else:
                    record = item
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1

    logger.info(f"[lora_prep] Exported {count} training examples to {out}")
    return count


def main():
    parser = argparse.ArgumentParser(description="Export LoRA fine-tuning data")
    parser.add_argument("--output", default=_DEFAULT_OUTPUT, help="Output JSONL file path")
    parser.add_argument("--limit",  type=int, default=5000,  help="Max training examples")
    parser.add_argument("--no-system", action="store_true", help="Omit system prompt wrapper")
    args = parser.parse_args()

    n = asyncio.run(export_all(
        output_path=args.output,
        limit=args.limit,
        include_system=not args.no_system,
    ))
    print(f"Exported {n} examples to {args.output}")


if __name__ == "__main__":
    main()
