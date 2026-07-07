"""Stage 6 — Simulation Execution.

Wraps PhysicsSimulationAgent to execute the planned simulation.
Captures: execution time, warnings, convergence info, all outputs.
Never propagates exceptions — always returns a SimResult.
"""

from __future__ import annotations

import time
from typing import Any, Dict

from loguru import logger

from .schema import SimConfig, SimResult, SimulationPlan, _new_id


class SimulationExecutor:
    """Execute a physics simulation via PhysicsSimulationAgent and return a SimResult."""

    async def execute(self, config: SimConfig, plan: SimulationPlan) -> SimResult:
        if not plan.is_supported:
            return SimResult(
                success=False,
                error=f"Simulation type not supported: {plan.unsupported_reason}",
                function_called="",
                execution_time_s=0.0,
            )

        from agents.physics_simulation_agent import PhysicsSimulationAgent

        agent = PhysicsSimulationAgent()
        merged_params = self._build_params(config)

        t_start = time.perf_counter()
        try:
            result: Dict[str, Any] = await agent.run(
                query=config.query_string,
                parameters=merged_params,
            )
            elapsed = time.perf_counter() - t_start
            sim_result = self._parse_result(result, elapsed)
        except Exception as exc:
            elapsed = time.perf_counter() - t_start
            logger.info(
                "SimulationExecutor: execution failed after {:.3f}s — {}",
                elapsed,
                exc,
            )
            return SimResult(
                success=False,
                error=str(exc),
                function_called="",
                execution_time_s=elapsed,
            )

        logger.info(
            "SimulationExecutor: '{}' finished in {:.3f}s (success={})",
            sim_result.function_called,
            sim_result.execution_time_s,
            sim_result.success,
        )
        return sim_result

    # ── Private helpers ────────────────────────────────────────────────────────

    def _build_params(self, config: SimConfig) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            k: v["value"]
            for k, v in config.parameters.items()
            if isinstance(v, dict) and v.get("value") is not None
        }
        params.update(config.initial_conditions)
        params.update(config.time_config)
        return params

    def _parse_result(self, result: Dict[str, Any], elapsed: float) -> SimResult:
        raw_error: str | None = result.get("error") or None

        warnings: list[str] = []
        for assumption in result.get("assumptions", []):
            if isinstance(assumption, str):
                warnings.append(assumption)

        convergence_info: Dict[str, Any] = {}
        err_vs_analytical = result.get("error_vs_analytical")
        if err_vs_analytical is not None:
            convergence_info["error_vs_analytical"] = err_vs_analytical

        return SimResult(
            success=(raw_error is None),
            function_called=result.get("function_called", ""),
            numerical_result=result.get("numerical_result"),
            outputs=result.get("full_result") or {},
            execution_time_s=elapsed,
            warnings=warnings,
            error=raw_error,
            convergence_info=convergence_info,
            plot_path=result.get("plot_path"),
            csv_path=result.get("csv_path"),
        )
