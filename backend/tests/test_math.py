"""Tests for EquationExtractor, ConsistencyChecker, and _parse_json."""

import pytest

from phys_math.extractor import EquationExtractor, extract_equations, find_physics_constants
from verification.consistency_checker import ConsistencyChecker, get_checker
from teaching.explainer import _parse_json


# ── EquationExtractor ──────────────────────────────────────────────────────────

class TestEquationExtractor:

    def setup_method(self):
        self.ex = EquationExtractor()

    def test_inline_equation_extracted(self):
        eqs = self.ex.extract("Energy is given by $E = mc^2$ in special relativity.")
        assert len(eqs) >= 1
        assert any("E = mc" in eq.latex or "mc^2" in eq.latex for eq in eqs)

    def test_display_equation_extracted(self):
        text = r"The equation is $$F = ma$$ as stated by Newton."
        eqs = self.ex.extract(text)
        assert len(eqs) >= 1

    def test_environment_equation_extracted(self):
        text = r"\begin{equation} E = h\nu \end{equation}"
        eqs = self.ex.extract(text)
        assert len(eqs) >= 1

    def test_no_math_returns_empty(self):
        eqs = self.ex.extract("This text has no mathematical equations at all.")
        assert len(eqs) == 0

    def test_max_equations_cap(self):
        # Generate many inline equations
        text = " ".join(f"$x_{i} = {i}$" for i in range(30))
        eqs = self.ex.extract(text, max_equations=10)
        assert len(eqs) <= 10

    def test_equation_has_required_fields(self):
        eqs = self.ex.extract("$F = ma$")
        assert len(eqs) >= 1
        eq = eqs[0]
        assert hasattr(eq, "latex")
        assert hasattr(eq, "eq_type")
        assert hasattr(eq, "classification")
        assert hasattr(eq, "symbols")

    def test_differential_equation_classified(self):
        text = r"$\frac{d^2x}{dt^2} + \omega^2 x = 0$"
        eqs = self.ex.extract(text)
        assert len(eqs) >= 1
        classifications = [eq.classification for eq in eqs]
        assert "differential" in classifications

    def test_integral_classified(self):
        text = r"$\int_0^\infty f(x) dx = 1$"
        eqs = self.ex.extract(text)
        assert any(eq.classification == "integral" for eq in eqs)

    def test_symbols_extracted(self):
        eqs = self.ex.extract(r"$E = \hbar \omega$")
        assert len(eqs) >= 1
        all_symbols = set()
        for eq in eqs:
            all_symbols.update(eq.symbols)
        # Should pick up at least some symbols
        assert len(all_symbols) >= 1

    def test_extract_equations_helper(self):
        text = "$a = b + c$ and $$d = e \\times f$$"
        eqs = extract_equations(text)
        assert len(eqs) >= 2


class TestFindPhysicsConstants:
    def test_finds_known_constant(self):
        text = r"The Boltzmann constant $k_B$ appears here."
        found = find_physics_constants(text)
        assert "boltzmann" in found or any("boltzmann" in k for k in found)

    def test_empty_text(self):
        result = find_physics_constants("")
        assert isinstance(result, dict)


# ── ConsistencyChecker ─────────────────────────────────────────────────────────

class TestConsistencyChecker:

    def setup_method(self):
        self.checker = ConsistencyChecker()

    # ── check_constants ────────────────────────────────────────────────────────

    def test_correct_speed_of_light_no_mismatch(self):
        text = "The speed of light c = 2.998e8 m/s"
        results = self.checker.check_constants(text)
        c_results = [r for r in results if r["constant"] == "speed_of_light"]
        assert any(r["status"] == "ok" for r in c_results)

    def test_wrong_boltzmann_detected(self):
        # Wrong by factor of 10
        text = "Boltzmann constant k_B = 1.38e-22 J/K"
        results = self.checker.check_constants(text)
        kb_results = [r for r in results if r["constant"] == "boltzmann_constant"]
        assert any(r["status"] == "mismatch" for r in kb_results)

    def test_no_numbers_returns_empty(self):
        results = self.checker.check_constants("no numbers here whatsoever")
        assert isinstance(results, list)

    # ── check_physical_bounds ──────────────────────────────────────────────────

    def test_negative_temperature_flagged(self):
        claims = [{"id": 1, "claim": "temperature = -5 kelvin", "context": ""}]
        violations = self.checker.check_physical_bounds(claims)
        assert len(violations) > 0
        assert any("temperature" in v["violation"].lower() or
                   "below minimum" in v["violation"].lower()
                   for v in violations)

    def test_superluminal_speed_flagged(self):
        claims = [{"id": 1, "claim": "velocity = 4e8 m/s was measured", "context": ""}]
        violations = self.checker.check_physical_bounds(claims)
        assert len(violations) > 0

    def test_valid_temperature_not_flagged(self):
        claims = [{"id": 1, "claim": "the temperature is 300 K", "context": ""}]
        violations = self.checker.check_physical_bounds(claims)
        temp_violations = [v for v in violations
                           if "temperature" in v.get("violation", "").lower()]
        assert len(temp_violations) == 0

    def test_empty_claims_returns_empty(self):
        assert self.checker.check_physical_bounds([]) == []

    # ── run_all ───────────────────────────────────────────────────────────────

    def test_run_all_returns_score(self):
        result = self.checker.run_all("The speed of light c = 3e8 m/s")
        assert "consistency_score" in result
        assert 0.0 <= result["consistency_score"] <= 1.0

    def test_run_all_perfect_text_high_score(self):
        result = self.checker.run_all("Friction is proportional to normal force.")
        # No violations in plain text → score should be 1.0
        assert result["consistency_score"] == pytest.approx(1.0)

    def test_run_all_issue_count(self):
        result = self.checker.run_all("Text with no physics violations.")
        assert result["issues_found"] == 0

    # ── singleton ─────────────────────────────────────────────────────────────

    def test_get_checker_singleton(self):
        c1 = get_checker()
        c2 = get_checker()
        assert c1 is c2


# ── _parse_json helper ─────────────────────────────────────────────────────────

class TestParseJson:

    def test_valid_json_parsed(self):
        result = _parse_json('{"key": "value"}', {})
        assert result == {"key": "value"}

    def test_json_with_code_fence(self):
        raw = '```json\n{"key": "fenced"}\n```'
        result = _parse_json(raw, {})
        assert result["key"] == "fenced"

    def test_json_embedded_in_prose(self):
        raw = 'Here is the result: {"score": 0.9} end of text'
        result = _parse_json(raw, {"score": 0.0})
        assert result["score"] == pytest.approx(0.9)

    def test_invalid_json_returns_fallback(self):
        fallback = {"default": True}
        result = _parse_json("this is not json at all !!!!", fallback)
        assert result == fallback

    def test_empty_string_returns_fallback(self):
        fallback = {"x": 1}
        result = _parse_json("", fallback)
        assert result == fallback

    def test_nested_json_preserved(self):
        raw = '{"outer": {"inner": [1, 2, 3]}}'
        result = _parse_json(raw, {})
        assert result["outer"]["inner"] == [1, 2, 3]
