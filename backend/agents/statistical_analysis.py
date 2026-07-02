"""Statistical Analysis Agent — analyzes experimental data."""

import numpy as np
from typing import Dict
from loguru import logger
from monitoring.telemetry import trace_agent


def safe_float(val):
    try:
        return float(val)
    except Exception:
        return None


class StatisticalAnalysisAgent:

    @trace_agent("statistical_analysis")
    async def analyze(self, data: Dict) -> Dict:
        """Analyze experimental data dict."""
        results = {
            "summary": {},
            "tests": [],
            "visualizations": [],
            "interpretation": "",
        }

        try:
            if isinstance(data, dict) and "columns" in data and "data" in data:
                rows = data["data"]
                if not rows:
                    return results

                columns = data.get("columns", [])
                numeric_data = {}
                for col in columns:
                    vals = [safe_float(r.get(col)) for r in rows if safe_float(r.get(col)) is not None]
                    if vals:
                        numeric_data[col] = vals

                stats_summary = {}
                for col, vals in numeric_data.items():
                    arr = np.array(vals)
                    stats_summary[col] = {
                        "mean": float(np.mean(arr)),
                        "std": float(np.std(arr)),
                        "min": float(np.min(arr)),
                        "max": float(np.max(arr)),
                        "median": float(np.median(arr)),
                        "n": len(arr),
                    }
                results["summary"] = stats_summary

                cols = list(numeric_data.keys())
                if len(cols) >= 2:
                    try:
                        from scipy import stats
                        x = np.array(numeric_data[cols[0]])
                        y = np.array(numeric_data[cols[1]])
                        min_len = min(len(x), len(y))
                        corr, pval = stats.pearsonr(x[:min_len], y[:min_len])
                        results["tests"].append({
                            "test": "Pearson Correlation",
                            "variables": [cols[0], cols[1]],
                            "correlation": round(float(corr), 4),
                            "p_value": round(float(pval), 6),
                            "significant": pval < 0.05,
                        })
                    except Exception as e:
                        logger.warning(f"Correlation failed: {e}")

                for col, vals in list(numeric_data.items())[:2]:
                    if len(vals) >= 8:
                        try:
                            from scipy import stats
                            stat, pval = stats.shapiro(vals[:50])
                            results["tests"].append({
                                "test": "Shapiro-Wilk Normality",
                                "variable": col,
                                "statistic": round(float(stat), 4),
                                "p_value": round(float(pval), 6),
                                "is_normal": pval > 0.05,
                            })
                        except Exception:
                            pass

            elif isinstance(data, dict) and "parsed_data" in data:
                return await self.analyze(data["parsed_data"] or {})

        except Exception as e:
            logger.error(f"Statistical analysis failed: {e}")
            results["error"] = str(e)

        return results
