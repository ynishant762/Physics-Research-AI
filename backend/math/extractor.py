"""LaTeX equation extractor for physics paper text.

Extracts mathematical expressions using regex patterns that cover the full
range of LaTeX math modes used in arxiv physics papers:

  Inline:      $...$   and  \(...\)
  Display:     $$...$$ and  \[...\]
  Environments: equation, equation*, align, align*, eqnarray, multline, gather

Each extracted equation is classified into one of seven physics-relevant
categories and has its mathematical symbols parsed out for downstream
analysis (similarity search, knowledge graph enrichment, etc.).

No external dependencies — pure stdlib + re.
"""

import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

# ── Physics constants lookup ───────────────────────────────────────────────────

PHYSICS_CONSTANTS: Dict[str, str] = {
    r"\hbar":        "reduced_planck_constant",
    r"\hslash":      "reduced_planck_constant",
    r"\epsilon_0":   "vacuum_permittivity",
    r"\varepsilon_0":"vacuum_permittivity",
    r"\mu_0":        "vacuum_permeability",
    r"k_B":          "boltzmann_constant",
    r"k_{B}":        "boltzmann_constant",
    r"N_A":          "avogadro_number",
    r"N_{A}":        "avogadro_number",
    r"m_e":          "electron_mass",
    r"m_{e}":        "electron_mass",
    r"m_p":          "proton_mass",
    r"m_{p}":        "proton_mass",
    r"m_n":          "neutron_mass",
    r"m_{n}":        "neutron_mass",
}

# Ambiguous single-letter constants — only flagged when found in an equation context
_AMBIGUOUS_CONSTANTS: Dict[str, str] = {
    "c":  "speed_of_light",
    "G":  "gravitational_constant",
    "e":  "elementary_charge",
    "h":  "planck_constant",
}

_GREEK_LETTERS = frozenset({
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta",
    "eta", "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu",
    "xi", "pi", "varpi", "rho", "varrho", "sigma", "varsigma", "tau",
    "upsilon", "phi", "varphi", "chi", "psi", "omega",
    "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma",
    "Upsilon", "Phi", "Psi", "Omega",
})

# ── Compiled regex patterns ────────────────────────────────────────────────────

# Math environment names we care about
_ENV_NAMES = (
    "equation", "equation*", "align", "align*",
    "eqnarray", "eqnarray*", "multline", "multline*", "gather", "gather*",
)
_ENV_NAMES_PAT = "|".join(re.escape(n) for n in _ENV_NAMES)

# Master extraction pattern — tried in left-to-right priority order so
# $$...$$ is matched before $...$ and environments win over display math.
_MATH_RE = re.compile(
    r"\\begin\{(?P<env_name>" + _ENV_NAMES_PAT + r")\}"
    r"(?P<env_content>.*?)"
    r"\\end\{(?P=env_name)\}"
    r"|(?P<display2>\$\$(?P<d2_content>.+?)\$\$)"
    r"|(?P<bracket>\\\[(?P<br_content>.+?)\\\])"
    r"|(?P<paren>\\\((?P<pa_content>.+?)\\\))"
    r"|(?P<inline>(?<!\$)\$(?!\$)(?P<in_content>[^\n$]{1,300}?)\$(?!\$))",
    re.DOTALL,
)

# Symbol extraction: Greek letters and standalone single/multi-char variables
_GREEK_CMD_RE  = re.compile(r"\\([A-Za-z]+)")
_SUBSCRIPT_RE  = re.compile(r"([A-Za-z])_\{?([A-Za-z0-9]+)\}?")
_STANDALONE_RE = re.compile(r"(?<![\\A-Za-z])([A-Za-z])(?![A-Za-z])")

# Classification signals
_DIFF_SIGNALS  = re.compile(r"\\partial|\\nabla|\\dot\{|\\ddot\{|\\dddot\{|"
                             r"\\frac\{d[^}]*\}\{d|d/dt|d/dx")
_INT_SIGNALS   = re.compile(r"\\int|\\oint|\\iint|\\iiint|\\idotsint")
_SUM_SIGNALS   = re.compile(r"\\sum|\\prod")
_DEF_SIGNALS   = re.compile(r":=|\\equiv|\\triangleq|\\coloneq|\\doteq|\\overset\{\\triangle\}")
_TENSOR_SIGNALS = re.compile(r"[A-Z][_^]\{[A-Za-z]+\}|"
                              r"\\mu\\nu|\\alpha\\beta|g_\{\\mu")
_CONSERV_SIGNALS = re.compile(r"=\s*0|\\nabla\s*\\cdot|\\partial_\{?\\mu")


# ── Data class ─────────────────────────────────────────────────────────────────

@dataclass
class Equation:
    latex: str
    eq_type: str          # "inline" | "display" | "environment"
    env_name: Optional[str]
    classification: str   # see _classify()
    symbols: List[str]
    position: int         # character offset in source text

    def to_dict(self) -> Dict:
        return asdict(self)


# ── Core extractor class ───────────────────────────────────────────────────────

class EquationExtractor:
    """
    Extract and classify LaTeX equations from raw paper text.

    Usage::

        extractor = EquationExtractor()
        equations = extractor.extract(paper_text)
        constants = extractor.find_constants(paper_text)
    """

    def extract(self, text: str, max_equations: int = 50) -> List[Equation]:
        """
        Return a list of Equation objects found in `text`, ordered by position.

        Overlapping matches are prevented: once a span is consumed by a
        higher-priority pattern (environment > display > inline), it is not
        re-matched by lower-priority patterns.
        """
        equations: List[Equation] = []
        covered: List[Tuple[int, int]] = []  # (start, end) of already-matched spans

        for m in _MATH_RE.finditer(text):
            start, end = m.span()

            # Skip if this span overlaps any already-consumed region
            if any(s <= start < e or s < end <= e for s, e in covered):
                continue
            covered.append((start, end))

            # Determine type and content
            if m.group("env_name"):
                latex   = (m.group("env_content") or "").strip()
                eq_type = "environment"
                env     = m.group("env_name")
            elif m.group("display2"):
                latex   = (m.group("d2_content") or "").strip()
                eq_type = "display"
                env     = None
            elif m.group("bracket"):
                latex   = (m.group("br_content") or "").strip()
                eq_type = "display"
                env     = None
            elif m.group("paren"):
                latex   = (m.group("pa_content") or "").strip()
                eq_type = "inline"
                env     = None
            else:
                latex   = (m.group("in_content") or "").strip()
                eq_type = "inline"
                env     = None

            # Skip empty or trivially short matches (e.g. lone "$x$" labels)
            if len(latex) < 2:
                continue

            equations.append(Equation(
                latex          = latex,
                eq_type        = eq_type,
                env_name       = env,
                classification = self._classify(latex),
                symbols        = self._extract_symbols(latex),
                position       = start,
            ))

            if len(equations) >= max_equations:
                break

        return equations

    def find_constants(self, text: str) -> Dict[str, List[str]]:
        """
        Scan text for known physics constants (both in and outside math mode).

        Returns a dict mapping canonical constant name → list of LaTeX forms found.
        """
        found: Dict[str, List[str]] = {}
        for latex_form, canonical in PHYSICS_CONSTANTS.items():
            if latex_form in text:
                found.setdefault(canonical, []).append(latex_form)
        return found

    # ── Private helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _classify(latex: str) -> str:
        """Heuristic classification of a LaTeX expression into a physics category."""
        if _DEF_SIGNALS.search(latex):
            return "definition"
        if _DIFF_SIGNALS.search(latex):
            return "differential"
        if _INT_SIGNALS.search(latex):
            return "integral"
        if _SUM_SIGNALS.search(latex):
            return "summation"
        if _CONSERV_SIGNALS.search(latex):
            return "conservation"
        if _TENSOR_SIGNALS.search(latex):
            return "tensor"
        return "algebraic"

    @staticmethod
    def _extract_symbols(latex: str) -> List[str]:
        """Return a deduplicated list of mathematical symbols in the expression."""
        symbols: List[str] = []
        seen: set = set()

        def _add(sym: str):
            if sym not in seen:
                seen.add(sym)
                symbols.append(sym)

        # Greek letters from LaTeX commands
        for cmd in _GREEK_CMD_RE.findall(latex):
            if cmd in _GREEK_LETTERS:
                _add(cmd)

        # Subscripted variables: x_i, T_{ij}, p_{mu}
        for base, sub in _SUBSCRIPT_RE.findall(latex):
            _add(f"{base}_{sub}")

        # Standalone single letters (not part of a LaTeX command or word)
        clean = _GREEK_CMD_RE.sub(" ", latex)   # strip \commands
        for ch in _STANDALONE_RE.findall(clean):
            if ch.isalpha():
                _add(ch)

        return symbols[:30]  # cap to keep payloads manageable


# ── Module-level convenience function ─────────────────────────────────────────

_extractor = EquationExtractor()


def extract_equations(text: str, max_equations: int = 50) -> List[Equation]:
    """Module-level shortcut — uses a shared EquationExtractor instance."""
    return _extractor.extract(text, max_equations=max_equations)


def find_physics_constants(text: str) -> Dict[str, List[str]]:
    """Module-level shortcut for constant detection."""
    return _extractor.find_constants(text)
