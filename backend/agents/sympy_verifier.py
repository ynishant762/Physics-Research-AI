"""SymPy Derivation Verifier — symbolic algebra checking for physics derivations.

Checks:
  1. Equation validity: does LHS == RHS symbolically?
  2. Step-by-step derivation: is each algebraic step correct?
  3. Known physics identity recognition.

Input: LaTeX string or plain-text equation / derivation.
Output: SymPyVerificationResult with verdict, confidence, per-step details.

Falls back gracefully to LLM when SymPy parsing fails.
Never crashes — always returns a result.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from loguru import logger
from utils.llm import ollama_chat

try:
    import sympy
    from sympy import simplify, symbols
    from sympy.parsing.latex import parse_latex as _parse_latex
    _HAS_SYMPY = True
except ImportError:
    _HAS_SYMPY = False
    logger.warning("[sympy_verifier] SymPy not installed — LLM fallback only")


# ── Result type ───────────────────────────────────────────────────────────────

@dataclass
class SymPyVerificationResult:
    valid: bool               = False
    confidence: float         = 0.0
    verdict: str              = "unknown"   # correct|incorrect|ambiguous|unsupported|unknown
    method: str               = ""          # symbolic|llm_fallback|pattern_match
    steps: List[Dict]         = field(default_factory=list)
    errors: List[str]         = field(default_factory=list)
    simplified_lhs: str       = ""
    simplified_rhs: str       = ""
    is_identity: bool         = False
    known_identity_name: str  = ""
    warnings: List[str]       = field(default_factory=list)


# ── Known physics identities ──────────────────────────────────────────────────

_KNOWN_IDENTITIES: Dict[str, str] = {
    r"E\s*=\s*m\s*c[\^2²]":                    "Einstein mass-energy equivalence (E=mc²)",
    r"E\s*=\s*h\s*[νvf]":                       "Planck energy-frequency relation (E=hν)",
    r"F\s*=\s*m\s*a":                            "Newton's second law (F=ma)",
    r"PV\s*=\s*nRT":                             "Ideal gas law",
    r"\\nabla\s*\\times\s*[BE]":                 "Maxwell curl equation",
    r"i\\hbar.*\\partial.*\\psi":                "Schrödinger equation",
    r"S\s*=\s*k.*\\ln.*W":                       "Boltzmann entropy (S=k ln W)",
    r"F\s*=\s*G.*m.*m.*r":                       "Newton's law of gravitation",
    r"\\Delta x.*\\Delta p.*hbar":               "Heisenberg uncertainty principle",
    r"E\s*=\s*\\frac\{1\}\{2\}.*m.*v[\^2²]":    "Kinetic energy formula",
}


def _check_known_identities(expr_str: str) -> Optional[str]:
    """Return identity name if matched, else None."""
    for pattern, name in _KNOWN_IDENTITIES.items():
        if re.search(pattern, expr_str, re.IGNORECASE):
            return name
    return None


# ── LaTeX pre-processing ──────────────────────────────────────────────────────

def _clean_latex(tex: str) -> str:
    """Strip dollar signs and display math delimiters."""
    tex = tex.strip()
    for wrapper in [r"\[", r"\]", "$$", "$"]:
        tex = tex.replace(wrapper, "")
    return tex.strip()


def _split_equation(expr: str) -> tuple[str, str]:
    """Split 'LHS = RHS' on first '=' not preceded by '<', '>', '!'."""
    parts = re.split(r"(?<![<>!])=(?!=)", expr, maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return expr.strip(), ""


# ── Core verifier ─────────────────────────────────────────────────────────────

class SymPyVerifier:

    async def verify(self, text: str) -> SymPyVerificationResult:
        """Main entry point. Auto-detects single equation vs multi-step derivation."""
        text = text.strip()
        if not text:
            return SymPyVerificationResult(verdict="unknown", errors=["Empty input"])

        # Check identity first (fast, no parsing needed)
        identity = _check_known_identities(text)
        if identity:
            return SymPyVerificationResult(
                valid=True,
                confidence=0.99,
                verdict="correct",
                method="pattern_match",
                is_identity=True,
                known_identity_name=identity,
            )

        # Multi-step derivation: newline-separated steps or numbered lines
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        lines = [re.sub(r"^\d+[\.\)]\s*", "", l) for l in lines]  # strip numbering
        equations = [l for l in lines if "=" in l]

        if len(equations) >= 2:
            return await self.verify_derivation(equations)
        return await self.verify_equation(_clean_latex(text))

    async def verify_equation(self, expression: str) -> SymPyVerificationResult:
        """Check a single equation LHS == RHS symbolically."""
        expression = _clean_latex(expression)
        lhs_str, rhs_str = _split_equation(expression)

        if not lhs_str or not rhs_str:
            return SymPyVerificationResult(
                verdict="ambiguous",
                confidence=0.3,
                method="symbolic",
                warnings=["Could not split into LHS and RHS — no '=' found"],
            )

        if _HAS_SYMPY:
            try:
                lhs = _parse_latex(lhs_str)
                rhs = _parse_latex(rhs_str)
                diff = simplify(lhs - rhs)
                is_zero = diff == 0

                slhs = str(lhs)
                srhs = str(rhs)

                if is_zero:
                    return SymPyVerificationResult(
                        valid=True,
                        confidence=0.95,
                        verdict="correct",
                        method="symbolic",
                        simplified_lhs=slhs,
                        simplified_rhs=srhs,
                    )
                else:
                    return SymPyVerificationResult(
                        valid=False,
                        confidence=0.90,
                        verdict="incorrect",
                        method="symbolic",
                        simplified_lhs=slhs,
                        simplified_rhs=srhs,
                        errors=[f"LHS - RHS = {diff} ≠ 0"],
                    )
            except Exception as exc:
                logger.debug(f"[sympy_verifier] parse failed: {exc}")
                result = await self._llm_verify(expression)
                result.warnings.append(f"SymPy parse failed: {exc!s:.80}")
                return result

        return await self._llm_verify(expression)

    async def verify_derivation(self, steps: List[str]) -> SymPyVerificationResult:
        """Check each consecutive pair of derivation steps for algebraic equivalence."""
        step_results: List[Dict] = []
        all_valid = True

        for i in range(len(steps) - 1):
            lhs_eq = _clean_latex(steps[i])
            rhs_eq = _clean_latex(steps[i + 1])

            # Extract RHS of step i and LHS of step i+1
            _, rhs_i   = _split_equation(lhs_eq)
            lhs_i1, _  = _split_equation(rhs_eq)
            check_expr = f"{rhs_i} = {lhs_i1}" if rhs_i and lhs_i1 else f"{lhs_eq} = {rhs_eq}"

            step_result = await self.verify_equation(check_expr)
            step_results.append({
                "step": i + 1,
                "from": steps[i],
                "to":   steps[i + 1],
                "valid": step_result.valid,
                "verdict": step_result.verdict,
                "confidence": step_result.confidence,
            })
            if not step_result.valid:
                all_valid = False

        overall_conf = (
            sum(s["confidence"] for s in step_results) / len(step_results)
            if step_results else 0.0
        )

        return SymPyVerificationResult(
            valid=all_valid,
            confidence=overall_conf,
            verdict="correct" if all_valid else "incorrect",
            method="symbolic",
            steps=step_results,
            errors=[] if all_valid else [
                f"Step {s['step']} invalid: {s['from']} → {s['to']}"
                for s in step_results if not s["valid"]
            ],
        )

    async def _llm_verify(self, expression: str) -> SymPyVerificationResult:
        """LLM fallback when SymPy parsing is unavailable or fails."""
        system = (
            "You are a physics equation verifier. "
            "Check if the given equation is mathematically correct. "
            "Return ONLY valid JSON: "
            '{"valid": true|false, "reasoning": "...", '
            '"confidence": 0.0-1.0, "issues": ["..."]}'
        )
        try:
            resp = await ollama_chat(
                prompt=f"Verify this equation: {expression[:400]}",
                system=system,
                temperature=0.05,
                task_type="verification",
            )
            clean = resp.strip().strip("```json").strip("```").strip()
            data = json.loads(clean)
            return SymPyVerificationResult(
                valid=bool(data.get("valid", False)),
                confidence=float(data.get("confidence", 0.5)),
                verdict="correct" if data.get("valid") else "incorrect",
                method="llm_fallback",
                errors=data.get("issues", []),
            )
        except Exception as exc:
            logger.debug(f"[sympy_verifier] LLM fallback failed: {exc}")
            return SymPyVerificationResult(
                verdict="unknown",
                confidence=0.0,
                method="llm_fallback",
                errors=[f"LLM verification failed: {exc!s:.80}"],
            )


# ── Module-level singleton ────────────────────────────────────────────────────

_verifier: Optional[SymPyVerifier] = None


def get_sympy_verifier() -> SymPyVerifier:
    global _verifier
    if _verifier is None:
        _verifier = SymPyVerifier()
    return _verifier
