"""Stage 3 — Parameter Extraction.

Given PaperAnalysis + list of extracted equations, extracts every
numerical parameter the simulation needs.

Each Parameter has: name, symbol, value, units, confidence, location,
context, param_type, is_missing, missing_reason.

Never fabricates values. If a parameter appears named but without a value,
marks it is_missing=True.

Uses two LLM passes:
  1. Extract all parameters from methodology + results text
  2. Cross-check against equations to find any symbol without a definition
"""

import asyncio
import json
import re
import uuid
from typing import Dict, List, Optional

from loguru import logger

from utils.llm import ollama_chat
from .schema import ExtractedEquation, PaperAnalysis, Parameter, ParameterType


# ── system prompts ────────────────────────────────────────────────────────────

_EXTRACT_SYSTEM = (
    "You are a physics parameter extractor. Extract ALL numerical parameters, constants, "
    "initial conditions, boundary conditions, solver settings, and grid parameters from the text.\n"
    "Return ONLY valid JSON array:\n"
    '[{\n'
    '  "name": "mass",\n'
    '  "symbol": "m",\n'
    '  "value": 1.0,\n'
    '  "units": "kg",\n'
    '  "confidence": 0.95,\n'
    '  "location": "Section 2.1",\n'
    '  "context": "the mass m = 1.0 kg is used",\n'
    '  "param_type": "model_parameter"\n'
    '}]\n'
    "param_type must be one of: physical_constant, model_parameter, initial_condition, "
    "boundary_condition, solver_setting, grid_parameter, hyperparameter, other\n"
    "If a symbol appears but its value is not given, include it with value: null."
)

_MISSING_SYMBOL_REASON = "Symbol appears in equations but value not stated in text"


# ── helpers ───────────────────────────────────────────────────────────────────

def _map_param_type(s: str) -> ParameterType:
    """Map a raw string from the LLM to the ParameterType enum."""
    mapping: Dict[str, ParameterType] = {
        "physical_constant":  ParameterType.PHYSICAL_CONSTANT,
        "model_parameter":    ParameterType.MODEL_PARAMETER,
        "initial_condition":  ParameterType.INITIAL_CONDITION,
        "boundary_condition": ParameterType.BOUNDARY_CONDITION,
        "solver_setting":     ParameterType.SOLVER_SETTING,
        "grid_parameter":     ParameterType.GRID_PARAMETER,
        "hyperparameter":     ParameterType.HYPERPARAMETER,
    }
    normalised = s.strip().lower().replace(" ", "_").replace("-", "_") if s else ""
    return mapping.get(normalised, ParameterType.OTHER)


def _parse_llm_json_array(raw: str) -> List[Dict]:
    """Extract a JSON array from LLM output, tolerating markdown fences."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        result = json.loads(raw)
        if isinstance(result, list):
            return result
        # LLM might return {"parameters": [...]}
        if isinstance(result, dict):
            for v in result.values():
                if isinstance(v, list):
                    return v
    except json.JSONDecodeError:
        pass
    # Try to extract the first [...] block
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if m:
        try:
            result = json.loads(m.group(0))
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass
    logger.warning("Could not parse LLM response as JSON array")
    return []


def _coerce_value(raw_value):
    """Convert a raw LLM value to float / list / str or None."""
    if raw_value is None:
        return None
    if isinstance(raw_value, (int, float)):
        return raw_value
    if isinstance(raw_value, list):
        return raw_value
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            return None
        try:
            return float(stripped)
        except ValueError:
            return stripped
    return raw_value


def _build_parameter(item: Dict) -> Optional[Parameter]:
    """Build a Parameter from a single LLM-returned dict; return None on bad data."""
    try:
        raw_value = _coerce_value(item.get("value"))
        is_missing = raw_value is None
        return Parameter(
            param_id=str(uuid.uuid4())[:12],
            name=str(item.get("name", "") or ""),
            symbol=str(item.get("symbol", "") or ""),
            value=raw_value,
            units=str(item.get("units", "") or ""),
            confidence=float(item.get("confidence", 0.5)),
            location=str(item.get("location", "") or ""),
            context=str(item.get("context", "") or ""),
            param_type=_map_param_type(str(item.get("param_type", "") or "")),
            is_missing=is_missing,
            missing_reason="" if not is_missing else "Value not stated in text",
        )
    except Exception as exc:
        logger.warning("Skipping malformed parameter item {}: {}", item, exc)
        return None


# ── main class ────────────────────────────────────────────────────────────────


class ParameterExtractor:
    """Stage 3 of the ARE pipeline."""

    async def extract(
        self,
        analysis: PaperAnalysis,
        equations: List[ExtractedEquation],
    ) -> List[Parameter]:
        # ── Step 1: build context text ─────────────────────────────────────
        context_text = (
            analysis.methodology_text[:3000]
            + "\n\n"
            + analysis.results_text[:2000]
        )
        logger.debug(
            "ParameterExtractor: context text {} chars, {} equations",
            len(context_text),
            len(equations),
        )

        # ── Step 2: first LLM pass — extract parameters ────────────────────
        extracted: List[Parameter] = []
        try:
            raw_llm = await ollama_chat(
                prompt=(
                    "Extract all numerical parameters from the following physics paper text:\n\n"
                    + context_text
                ),
                system=_EXTRACT_SYSTEM,
                temperature=0.1,
                task_type="extraction",
            )
            items = _parse_llm_json_array(raw_llm)
            logger.debug("LLM returned {} parameter candidates", len(items))
            for item in items:
                param = _build_parameter(item)
                if param is not None:
                    extracted.append(param)
        except Exception as exc:
            logger.warning("First LLM pass failed: {}", exc)

        # ── Step 3: cross-check symbols from equations ─────────────────────
        extracted_symbols = {p.symbol for p in extracted if p.symbol}
        all_eq_symbols: List[str] = [
            sym
            for eq in equations
            for sym in eq.variables.keys()
        ]
        unique_missing_symbols = {
            sym for sym in all_eq_symbols
            if sym and sym not in extracted_symbols
        }
        logger.debug(
            "{} equation symbols not covered by extracted parameters",
            len(unique_missing_symbols),
        )
        for sym in sorted(unique_missing_symbols):
            extracted.append(
                Parameter(
                    param_id=str(uuid.uuid4())[:12],
                    name=sym,
                    symbol=sym,
                    value=None,
                    units="",
                    confidence=0.0,
                    location="equation",
                    context="",
                    param_type=ParameterType.OTHER,
                    is_missing=True,
                    missing_reason=_MISSING_SYMBOL_REASON,
                )
            )

        # ── Step 4: de-duplicate by symbol (keep highest confidence) ───────
        best: Dict[str, Parameter] = {}
        for p in extracted:
            key = p.symbol or p.name
            if key not in best or p.confidence > best[key].confidence:
                best[key] = p
        deduped = list(best.values())
        logger.debug(
            "{} unique parameters after dedup ({} missing)",
            len(deduped),
            sum(1 for p in deduped if p.is_missing),
        )

        # ── Step 5: sort — present parameters first, missing last ──────────
        deduped.sort(key=lambda p: (p.is_missing, -p.confidence))
        return deduped
