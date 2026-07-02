"""SLO definitions and violation detection from the in-process MetricsRegistry."""

from typing import Any, Dict, List

from monitoring.telemetry import get_metrics

# ── SLO table ──────────────────────────────────────────────────────────────────
# (metric_key_prefix, budget_type, threshold, description)
#
# budget_type:
#   "p95_ms"     — 95th-percentile latency must be ≤ threshold milliseconds
#   "error_rate" — errors / calls must be ≤ threshold  (0–1 fraction)

_SLO_DEFINITIONS = [
    # HTTP request latency SLOs
    ("http.request_duration_ms{method=GET,path=/api/health",
     "p95_ms", 500,   "Health endpoint p95 latency"),
    ("http.request_duration_ms{method=POST,path=/api/research",
     "p95_ms", 10_000, "Research endpoint p95 latency"),
    ("http.request_duration_ms{method=POST,path=/api/simulation",
     "p95_ms", 35_000, "Simulation run p95 latency"),
    ("http.request_duration_ms{method=POST,path=/api/teaching",
     "p95_ms", 20_000, "Teaching endpoint p95 latency"),
    ("http.request_duration_ms{method=POST,path=/api/verification",
     "p95_ms", 35_000, "Verification endpoint p95 latency"),
    ("http.request_duration_ms",
     "p95_ms", 5_000,  "Global HTTP p95 latency (all endpoints)"),

    # LLM latency SLOs
    ("llm.duration_ms",
     "p95_ms", 30_000, "LLM call p95 latency"),

    # Agent error-rate SLOs
    ("agent.errors", "error_rate", 0.05, "Agent error rate ≤ 5%"),
    ("llm.errors",   "error_rate", 0.05, "LLM error rate ≤ 5%"),
    ("db.errors",    "error_rate", 0.02, "DB error rate ≤ 2%"),
]


def evaluate_slos() -> Dict[str, Any]:
    """
    Scan the MetricsRegistry snapshot against SLO definitions.

    Returns a summary dict with:
      - slos_met: int
      - slos_violated: int
      - violations: list of violation details
      - all_slos: list of full per-SLO status
    """
    registry  = get_metrics()
    snap      = registry.snapshot()
    counters  = snap.get("counters", {})
    histos    = snap.get("histograms", {})

    all_slos:   List[Dict[str, Any]] = []
    violations: List[Dict[str, Any]] = []

    for key_prefix, budget_type, threshold, description in _SLO_DEFINITIONS:
        if budget_type == "p95_ms":
            # Find the best matching histogram key
            matching = [
                (k, v) for k, v in histos.items()
                if k.startswith(key_prefix)
            ]
            if not matching:
                all_slos.append({
                    "description": description,
                    "type": budget_type,
                    "threshold": threshold,
                    "current": None,
                    "status": "no_data",
                })
                continue

            # Use the histogram with most observations for best accuracy
            best_key, best_histo = max(matching, key=lambda t: t[1].get("count", 0))
            p95 = best_histo.get("p95")
            met = p95 is not None and p95 <= threshold
            entry = {
                "description": description,
                "type":        budget_type,
                "threshold":   threshold,
                "current":     p95,
                "status":      "met" if met else "violated",
                "metric_key":  best_key,
            }
            all_slos.append(entry)
            if not met and p95 is not None:
                violations.append(entry)

        elif budget_type == "error_rate":
            # Find error count + call count for this prefix
            error_keys = [k for k in counters if key_prefix in k and "error" in k]
            call_keys  = [k for k in counters if key_prefix.replace(".errors", ".calls") in k
                          or key_prefix.replace("errors", "calls") in k]

            total_errors = sum(counters.get(k, 0) for k in error_keys)
            total_calls  = sum(counters.get(k, 0) for k in call_keys)

            if total_calls == 0:
                all_slos.append({
                    "description": description,
                    "type": budget_type,
                    "threshold": threshold,
                    "current": None,
                    "status": "no_data",
                })
                continue

            rate = total_errors / total_calls
            met  = rate <= threshold
            entry = {
                "description":  description,
                "type":         budget_type,
                "threshold":    threshold,
                "current":      round(rate, 4),
                "total_errors": total_errors,
                "total_calls":  total_calls,
                "status":       "met" if met else "violated",
            }
            all_slos.append(entry)
            if not met:
                violations.append(entry)

    met_count = sum(1 for s in all_slos if s["status"] == "met")
    return {
        "slos_defined":  len(_SLO_DEFINITIONS),
        "slos_with_data": sum(1 for s in all_slos if s["status"] != "no_data"),
        "slos_met":      met_count,
        "slos_violated": len(violations),
        "overall":       "green" if not violations else ("amber" if len(violations) <= 2 else "red"),
        "violations":    violations,
        "all_slos":      all_slos,
    }
