"""Hypothesis Agent — generates and ranks testable hypotheses."""

import json
from typing import List, Dict
from utils.llm import ollama_chat
from monitoring.telemetry import trace_agent


class HypothesisAgent:

    @trace_agent("hypothesis")
    async def generate(self, topic: str, gaps: List[Dict]) -> List[Dict]:
        gap_text = "\n".join(
            f"- {g.get('gap', '')} (Priority: {g.get('priority', '')})"
            for g in gaps[:5]
        )

        response = await ollama_chat(
            prompt=f"""Research topic: {topic}

Identified research gaps:
{gap_text}

Generate 5 specific, testable hypotheses. Return JSON:
[{{
  "hypothesis": "If X then Y because Z",
  "rationale": "Why this is worth testing",
  "testability": "How this can be experimentally verified",
  "novelty_score": 0.0-1.0,
  "feasibility_score": 0.0-1.0,
  "impact_score": 0.0-1.0,
  "required_methods": ["method1", "method2"]
}}]""",
            system="You are a creative but rigorous physics researcher. Generate hypotheses that are specific, falsifiable, and novel.",
            task_type="hypothesis",
            temperature=0.6,
        )
        try:
            clean = response.strip().strip("```json").strip("```").strip()
            hypotheses = json.loads(clean)
            hypotheses.sort(
                key=lambda h: (h.get("novelty_score", 0) + h.get("impact_score", 0)) / 2,
                reverse=True,
            )
            return hypotheses
        except Exception:
            return []
