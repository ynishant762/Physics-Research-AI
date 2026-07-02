"""Physics consistency checker — constant validation, physical bounds, unit sanity."""

import re
from typing import Any, Dict, List, Optional, Tuple

# ── Known physics constants (value, relative tolerance) ───────────────────────
_CONSTANTS: Dict[str, Tuple[float, float, str]] = {
    # (value, rel_tolerance, description)
    "speed_of_light":          (2.99792458e8,   1e-6,  "c  [m/s]"),
    "planck_constant":         (6.62607015e-34, 1e-5,  "h  [J·s]"),
    "reduced_planck":          (1.054571817e-34,1e-5,  "ℏ  [J·s]"),
    "boltzmann_constant":      (1.380649e-23,   1e-5,  "k_B [J/K]"),
    "avogadro_number":         (6.02214076e23,  1e-5,  "N_A [mol⁻¹]"),
    "elementary_charge":       (1.602176634e-19,1e-5,  "e  [C]"),
    "electron_mass":           (9.1093837015e-31,1e-4, "m_e [kg]"),
    "proton_mass":             (1.67262192369e-27,1e-4,"m_p [kg]"),
    "gravitational_constant":  (6.67430e-11,    1e-3,  "G  [m³/kg·s²]"),
    "gas_constant":            (8.314462618,    1e-5,  "R  [J/mol·K]"),
    "vacuum_permittivity":     (8.8541878128e-12,1e-4, "ε₀ [F/m]"),
    "vacuum_permeability":     (1.25663706212e-6,1e-4, "μ₀ [H/m]"),
    "stefan_boltzmann":        (5.670374419e-8, 1e-4,  "σ  [W/m²K⁴]"),
    "fine_structure_constant": (7.2973525693e-3,1e-5,  "α  [dimensionless]"),
}

# ── Physical bounds (quantity, min, max, unit) ─────────────────────────────────
_BOUNDS: List[Tuple[str, Optional[float], Optional[float], str]] = [
    ("temperature",      0.0,    None,        "K"),
    ("velocity",         None,   2.99792458e8,"m/s"),
    ("probability",      0.0,    1.0,         "dimensionless"),
    ("mass",             0.0,    None,        "kg"),
    ("energy",           None,   None,        "J"),   # no absolute bound
    ("pressure",         0.0,    None,        "Pa"),
    ("density",          0.0,    None,        "kg/m³"),
    ("entropy",          0.0,    None,        "J/K"),
]

# Regex to extract (number, unit) pairs from a claim string
_NUM_RE = re.compile(
    r"([\-+]?\d+(?:\.\d+)?(?:[eE][\-+]?\d+)?)"   # number
    r"\s*"
    r"([a-zA-Z°μΩ%/·⁻²³]+)?",                     # optional unit
    re.UNICODE,
)


class ConsistencyChecker:

    def check_constants(self, text: str) -> List[Dict[str, Any]]:
        """
        Scan text for numerical values that might be physics constants and flag
        any that differ from CODATA values by more than the allowed tolerance.
        """
        results: List[Dict[str, Any]] = []
        numbers = [float(m.group(1)) for m in _NUM_RE.finditer(text) if m.group(1)]

        for label, (ref, tol, description) in _CONSTANTS.items():
            for num in numbers:
                if ref == 0:
                    continue
                rel_diff = abs(num - ref) / abs(ref)
                if rel_diff < 0.5:      # only flag if in the right ballpark
                    ok = rel_diff <= tol
                    results.append({
                        "constant": label,
                        "description": description,
                        "found_value": num,
                        "reference_value": ref,
                        "relative_error": round(rel_diff, 6),
                        "status": "ok" if ok else "mismatch",
                        "note": (
                            "Within tolerance" if ok
                            else f"Differs from CODATA by {rel_diff:.2%}"
                        ),
                    })
        return results

    def check_physical_bounds(self, claims: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Look for obvious physical violations (T < 0 K, v > c, etc.)
        by scanning claim text for numeric values paired with keywords.
        """
        violations: List[Dict[str, Any]] = []

        bound_map = {
            "temperature": ("temperature|temp|kelvin|\\bT\\b", 0.0, None, "K"),
            "velocity":    ("velocity|speed|\\bv\\b|m/s",      None, 2.99792458e8, "m/s"),
            "probability": ("probability|\\bP\\b",             0.0,  1.0, "dimensionless"),
            "mass":        ("mass|\\bm\\b",                    0.0,  None, "kg"),
            "pressure":    ("pressure|\\bP\\b|pascal|Pa",      0.0,  None, "Pa"),
        }

        for claim in claims:
            text = claim.get("claim", "") + " " + claim.get("context", "")
            for qty, (pattern, lo, hi, unit) in bound_map.items():
                if not re.search(pattern, text, re.IGNORECASE):
                    continue
                for m in _NUM_RE.finditer(text):
                    try:
                        val = float(m.group(1))
                    except (TypeError, ValueError):
                        continue
                    if lo is not None and val < lo:
                        violations.append({
                            "claim_id": claim.get("id"),
                            "claim": claim.get("claim"),
                            "violation": f"{qty} value {val} is below minimum {lo} {unit}",
                            "severity": "critical",
                        })
                    if hi is not None and val > hi:
                        violations.append({
                            "claim_id": claim.get("id"),
                            "claim": claim.get("claim"),
                            "violation": f"{qty} value {val} exceeds maximum {hi} {unit}",
                            "severity": "critical",
                        })
        return violations

    def check_order_of_magnitude(self, text: str) -> List[Dict[str, Any]]:
        """
        Flag any number that is many orders of magnitude away from typical
        values for well-known physics quantities.
        """
        # Typical-scale pairs: (keyword regex, expected order-of-magnitude exponent)
        typical_scales = [
            (r"\belectron[\s_-]?mass\b",         -30),
            (r"\bboltzmann\b|\bk_?[Bb]\b",        -23),
            (r"\bplanck\b|\bh[\s·]",              -34),
            (r"\bspeed[\s_]of[\s_]light\b|\b[cC]\s*=", 8),
            (r"\belementary[\s_]charge\b|\belectron[\s_]charge\b", -19),
        ]
        warnings: List[Dict[str, Any]] = []
        for pattern, expected_exp in typical_scales:
            if not re.search(pattern, text, re.IGNORECASE):
                continue
            for m in _NUM_RE.finditer(text):
                try:
                    val = abs(float(m.group(1)))
                except (TypeError, ValueError):
                    continue
                if val == 0:
                    continue
                import math
                actual_exp = math.floor(math.log10(val))
                if abs(actual_exp - expected_exp) > 3:
                    warnings.append({
                        "pattern": pattern,
                        "found": val,
                        "expected_order": f"10^{expected_exp}",
                        "note": f"Value magnitude (10^{actual_exp}) seems unusual",
                    })
        return warnings

    def run_all(
        self,
        text: str,
        claims: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        constant_checks  = self.check_constants(text)
        bound_violations = self.check_physical_bounds(claims or [])
        oom_warnings     = self.check_order_of_magnitude(text)

        mismatches = [c for c in constant_checks if c["status"] == "mismatch"]
        score = 1.0
        score -= 0.2 * len(mismatches)
        score -= 0.3 * len(bound_violations)
        score -= 0.05 * len(oom_warnings)
        score = round(max(0.0, min(1.0, score)), 3)

        return {
            "consistency_score": score,
            "constant_checks":   constant_checks,
            "bound_violations":  bound_violations,
            "oom_warnings":      oom_warnings,
            "issues_found":      len(mismatches) + len(bound_violations),
        }


_checker: Optional[ConsistencyChecker] = None


def get_checker() -> ConsistencyChecker:
    global _checker
    if _checker is None:
        _checker = ConsistencyChecker()
    return _checker
