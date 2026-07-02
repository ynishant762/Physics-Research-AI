"""Extract falsifiable scientific claims from physics text."""

import json
import re
from typing import Any, Dict, List, Optional

from loguru import logger
from utils.llm import ollama_chat

_CLAIM_SYSTEM = """\
You are a scientific claim analyst specialising in physics.
Extract all falsifiable scientific claims from the given text.

A falsifiable claim is a specific, testable assertion — not a vague statement.
Examples of claims: "the transition temperature is 42 K", "friction increases linearly with load",
"method A outperforms B by 15% in accuracy."
NOT claims: "physics is interesting", "we present a new approach."

Respond ONLY with valid JSON:
{
  "claims": [
    {
      "id": 1,
      "claim": "exact claim text, concise",
      "type": "quantitative|qualitative|causal|comparative",
      "confidence_expressed": "high|medium|low|speculative",
      "context": "1-2 sentence surrounding context",
      "testable": true
    }
  ],
  "total_claims": 5
}\
"""

_SUMMARY_SYSTEM = """\
You are a scientific editor. Given a list of verified and unverified physics claims,
produce a concise verification summary suitable for a researcher.

Respond ONLY with valid JSON:
{
  "overall_verdict": "well-supported|mixed|questionable|unverified",
  "confidence_score": 0.75,
  "summary": "2-3 sentence overall assessment",
  "key_supported_claims": ["claim 1"],
  "key_concerns": ["concern 1"],
  "recommendation": "brief advice for the reader"
}\
"""


def _parse_json(raw: str, fallback: Dict) -> Dict:
    text = raw.strip()
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
    if text.endswith("```"):
        text = text[:-3]
    try:
        return json.loads(text.strip())
    except Exception:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    logger.warning("[verification] Could not parse LLM JSON response")
    return fallback


class ClaimExtractor:

    async def extract(
        self,
        text: str,
        max_claims: int = 20,
        task_type: str = "balanced",
    ) -> List[Dict[str, Any]]:
        """Extract falsifiable claims from physics text. Returns list of claim dicts."""
        truncated = text[:3000]
        raw = await ollama_chat(
            [{"role": "user", "content": f"Physics text:\n{truncated}"}],
            system=_CLAIM_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {"claims": [], "total_claims": 0})
        claims = result.get("claims", [])
        # Filter to testable claims only and cap
        return [c for c in claims if c.get("testable", True)][:max_claims]

    async def generate_summary(
        self,
        verified_results: List[Dict[str, Any]],
        task_type: str = "balanced",
    ) -> Dict[str, Any]:
        """Produce a human-readable verification summary from a list of per-claim results."""
        payload = json.dumps(verified_results[:15], indent=2)
        raw = await ollama_chat(
            [{"role": "user", "content": f"Verification results:\n{payload}"}],
            system=_SUMMARY_SYSTEM,
            task_type=task_type,
        )
        return _parse_json(raw, {
            "overall_verdict": "unverified",
            "confidence_score": 0.0,
            "summary": "Could not generate summary.",
            "key_supported_claims": [],
            "key_concerns": [],
            "recommendation": "",
        })


_extractor: Optional[ClaimExtractor] = None


def get_extractor() -> ClaimExtractor:
    global _extractor
    if _extractor is None:
        _extractor = ClaimExtractor()
    return _extractor
