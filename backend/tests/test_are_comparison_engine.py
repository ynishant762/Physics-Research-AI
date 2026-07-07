"""Tests for ARE ComparisonEngine (Stage 8) — pure Python, no mocks needed."""
import math
import pytest

from agents.reproducibility.comparison_engine import ComparisonEngine
from agents.reproducibility.schema import (
    Comparison,
    PublishedResult,
    SimResult,
)


def _sim(value, success=True):
    return SimResult(success=success, numerical_result=value)


def _pub(values, identifier="fig1"):
    pr = PublishedResult(identifier=identifier)
    pr.values = values
    return pr


@pytest.fixture
def engine():
    return ComparisonEngine()


# ── Failed simulation ─────────────────────────────────────────────────────────

def test_failed_sim_returns_empty(engine):
    sr = _sim(42.0, success=False)
    assert engine.compare(sr, [_pub([42.0])]) == []


# ── Scalar comparison ─────────────────────────────────────────────────────────

def test_scalar_exact_match(engine):
    sr = _sim(9.81)
    [cmp] = engine.compare(sr, [_pub([9.81])])
    assert cmp.absolute_error == pytest.approx(0.0)
    assert cmp.within_tolerance is True
    assert cmp.match_quality == "excellent"

def test_scalar_small_error_good(engine):
    # 3% relative error → "good"
    sr = _sim(100.0)
    [cmp] = engine.compare(sr, [_pub([103.0])])
    assert cmp.match_quality == "good"
    assert cmp.within_tolerance is False  # > 5% tolerance → False? No: 3% < 5%
    # Actually 3/103 ≈ 0.029 < 0.05 → within tolerance
    assert cmp.within_tolerance is True

def test_scalar_large_error_no_match(engine):
    sr = _sim(10.0)
    [cmp] = engine.compare(sr, [_pub([100.0])])
    assert cmp.match_quality == "no_match"
    assert cmp.within_tolerance is False

def test_scalar_zero_published(engine):
    sr = _sim(1.0)
    [cmp] = engine.compare(sr, [_pub([0.0])])
    assert cmp.relative_error is None  # division by zero avoided

def test_scalar_percentage_deviation(engine):
    sr = _sim(110.0)
    [cmp] = engine.compare(sr, [_pub([100.0])])
    assert cmp.percentage_deviation == pytest.approx(10.0, abs=0.01)


# ── Array comparison ──────────────────────────────────────────────────────────

def test_array_same_length(engine):
    sr = _sim([1.0, 2.0, 3.0])
    [cmp] = engine.compare(sr, [_pub([1.0, 2.0, 3.0])])
    assert cmp.rmse == pytest.approx(0.0, abs=1e-10)
    assert cmp.mae == pytest.approx(0.0, abs=1e-10)
    assert cmp.within_tolerance is True

def test_array_different_length_uses_means(engine):
    # Statistical comparison path
    sr = _sim([10.0, 20.0])
    [cmp] = engine.compare(sr, [_pub([15.0, 15.0, 15.0])])
    # sim mean=15, pub mean=15 → abs_err=0
    assert cmp.absolute_error == pytest.approx(0.0, abs=1e-9)

def test_rmse_non_zero(engine):
    sr = _sim([1.0, 2.0, 3.0])
    [cmp] = engine.compare(sr, [_pub([1.1, 2.1, 3.1])])
    assert cmp.rmse == pytest.approx(0.1, abs=0.001)


# ── No comparable output ──────────────────────────────────────────────────────

def test_no_comparable_output_when_pub_empty(engine):
    sr = _sim(42.0)
    result = engine.compare(sr, [_pub([])])
    assert result == []


# ── Multiple published results ────────────────────────────────────────────────

def test_multiple_pub_results(engine):
    sr = _sim(5.0)
    pubs = [_pub([5.0], "fig1"), _pub([10.0], "fig2")]
    cmps = engine.compare(sr, pubs)
    assert len(cmps) == 2
    assert cmps[0].published_identifier == "fig1"
    assert cmps[1].published_identifier == "fig2"


# ── Quality classification ────────────────────────────────────────────────────

def test_quality_excellent():
    assert ComparisonEngine._quality_from_rel_error(0.005) == "excellent"

def test_quality_good():
    assert ComparisonEngine._quality_from_rel_error(0.03) == "good"

def test_quality_partial():
    assert ComparisonEngine._quality_from_rel_error(0.10) == "partial"

def test_quality_poor():
    assert ComparisonEngine._quality_from_rel_error(0.30) == "poor"

def test_quality_no_match_large():
    assert ComparisonEngine._quality_from_rel_error(0.80) == "no_match"

def test_quality_none():
    assert ComparisonEngine._quality_from_rel_error(None) == "no_match"
