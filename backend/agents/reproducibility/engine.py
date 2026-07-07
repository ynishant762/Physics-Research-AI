"""Automated Reproducibility Engine (ARE) — pipeline orchestrator.

Runs all 10 stages sequentially, persisting state to PostgreSQL after each.
Progress is broadcast via WebSocket when ws_manager is provided.

Usage:
    engine = AREngine(ws_manager=ws_manager)
    report = await engine.run(run_id, paper_id, pdf_path, metadata)
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy import text as sa_text

from db.database import AsyncSessionLocal
from .schema import (
    AREStage,
    ExtractedEquation,
    PaperAnalysis,
    Parameter,
    ReproducibilityReport,
    SimConfig,
    SimResult,
    SimulationPlan,
)
from .paper_analyzer      import PaperAnalyzer
from .equation_extractor  import EquationExtractorStage
from .parameter_extractor import ParameterExtractor
from .simulation_planner  import SimulationPlanner
from .config_generator    import ConfigGenerator
from .simulation_executor import SimulationExecutor
from .result_extractor    import ResultExtractor
from .comparison_engine   import ComparisonEngine
from .discrepancy_analyzer import DiscrepancyAnalyzer
from .report_generator    import ReportGenerator


# ── DB helpers ────────────────────────────────────────────────────────────────

_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS reproducibility_runs (
    run_id       TEXT PRIMARY KEY,
    paper_id     TEXT NOT NULL,
    paper_title  TEXT NOT NULL DEFAULT '',
    status       TEXT NOT NULL DEFAULT 'pending',
    stage        TEXT NOT NULL DEFAULT 'pending',
    score        DOUBLE PRECISION,
    overall_status TEXT NOT NULL DEFAULT '',
    report       JSONB,
    error        TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
"""

_TABLE_READY = False


async def _ensure_table() -> None:
    global _TABLE_READY
    if _TABLE_READY:
        return
    async with AsyncSessionLocal() as session:
        await session.execute(sa_text(_TABLE_DDL))
        await session.commit()
    _TABLE_READY = True


async def _upsert_run(run_id: str, **fields) -> None:
    fields["updated_at"] = datetime.now(timezone.utc).isoformat()
    set_clause = ", ".join(f"{k} = :{k}" for k in fields)
    params = {"run_id": run_id, **fields}
    async with AsyncSessionLocal() as session:
        await session.execute(
            sa_text(f"""
                INSERT INTO reproducibility_runs (run_id, {', '.join(fields)})
                VALUES (:run_id, {', '.join(':' + k for k in fields)})
                ON CONFLICT (run_id) DO UPDATE SET {set_clause}
            """),
            params,
        )
        await session.commit()


def _dc_to_dict(obj: Any) -> Any:
    """Recursively convert dataclasses to dicts for JSON serialisation."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _dc_to_dict(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, list):
        return [_dc_to_dict(i) for i in obj]
    if isinstance(obj, dict):
        return {k: _dc_to_dict(v) for k, v in obj.items()}
    return obj


# ── Engine ────────────────────────────────────────────────────────────────────

class AREngine:
    """
    Orchestrates the 10-stage ARE pipeline for a single paper.

    Instantiate once per server; call run() per paper.
    """

    def __init__(self, ws_manager=None, graph_store=None):
        self.ws_manager         = ws_manager
        self.graph_store        = graph_store
        self.paper_analyzer     = PaperAnalyzer()
        self.eq_extractor       = EquationExtractorStage()
        self.param_extractor    = ParameterExtractor()
        self.sim_planner        = SimulationPlanner()
        self.config_gen         = ConfigGenerator()
        self.sim_executor       = SimulationExecutor()
        self.result_extractor   = ResultExtractor()
        self.comparison_engine  = ComparisonEngine()
        self.discrepancy_analyzer = DiscrepancyAnalyzer()
        self.report_gen         = ReportGenerator()

    # ── Public entry point ────────────────────────────────────────────────────

    async def run(
        self,
        run_id: str,
        paper_id: str,
        pdf_path: str,
        metadata: Optional[Dict] = None,
    ) -> ReproducibilityReport:
        """Execute the full ARE pipeline and return the final report."""
        await _ensure_table()
        metadata = metadata or {}
        t_start = time.perf_counter()

        await _upsert_run(run_id,
            paper_id=paper_id,
            paper_title=metadata.get("title", ""),
            status="running",
            stage=AREStage.PENDING.value,
        )
        await self._broadcast(run_id, AREStage.PENDING, {"message": "Run started"})

        # Accumulate stage outputs — each stage gets what it needs from prior stages
        analysis: PaperAnalysis                 = PaperAnalysis(paper_id=paper_id, title="")
        equations: List[ExtractedEquation]      = []
        parameters: List[Parameter]             = []
        plan: SimulationPlan                    = SimulationPlan()
        config: SimConfig                       = SimConfig()
        sim_result: SimResult                   = SimResult()
        published_results                       = []
        comparisons                             = []
        discrepancies                           = []

        try:
            # ── Stage 1: Paper Analysis ───────────────────────────────────────
            analysis = await self._run_stage(
                run_id, AREStage.PAPER_ANALYSIS,
                self.paper_analyzer.analyze(pdf_path, metadata),
                fallback=analysis,
            )

            # ── Stage 2: Equation Extraction ─────────────────────────────────
            equations = await self._run_stage(
                run_id, AREStage.EQUATION_EXTRACTION,
                self.eq_extractor.extract(analysis),
                fallback=equations,
            )

            # ── Stage 3: Parameter Extraction ────────────────────────────────
            parameters = await self._run_stage(
                run_id, AREStage.PARAMETER_EXTRACTION,
                self.param_extractor.extract(analysis, equations),
                fallback=parameters,
            )

            # ── Stage 4: Simulation Planning ─────────────────────────────────
            plan = await self._run_stage(
                run_id, AREStage.SIMULATION_PLANNING,
                self.sim_planner.plan(analysis, equations, parameters),
                fallback=plan,
            )

            # ── Stage 5: Config Generation ────────────────────────────────────
            config = await self._run_stage(
                run_id, AREStage.CONFIG_GENERATION,
                asyncio.to_thread(self.config_gen.generate, plan, parameters),
                fallback=config,
            )

            # ── Stage 6: Simulation Execution ─────────────────────────────────
            sim_result = await self._run_stage(
                run_id, AREStage.SIMULATION_EXECUTION,
                self.sim_executor.execute(config, plan),
                fallback=sim_result,
            )

            # ── Stage 7: Published Result Extraction ──────────────────────────
            published_results = await self._run_stage(
                run_id, AREStage.RESULT_EXTRACTION,
                self.result_extractor.extract(analysis),
                fallback=published_results,
            )

            # ── Stage 8: Comparison ───────────────────────────────────────────
            comparisons = await self._run_stage(
                run_id, AREStage.COMPARISON,
                asyncio.to_thread(
                    self.comparison_engine.compare, sim_result, published_results
                ),
                fallback=comparisons,
            )

            # ── Stage 9: Discrepancy Analysis ─────────────────────────────────
            analysis_context = {
                "methodology_text":    analysis.methodology_text,
                "missing_params_count": sum(1 for p in parameters if p.is_missing),
                "solver_used":         config.solver,
                "sim_type":            plan.sim_type.value,
            }
            discrepancies = await self._run_stage(
                run_id, AREStage.DISCREPANCY_ANALYSIS,
                self.discrepancy_analyzer.analyze(
                    comparisons, parameters, config, analysis_context
                ),
                fallback=discrepancies,
            )

            # ── Stage 10: Report Generation ───────────────────────────────────
            report: ReproducibilityReport = await self._run_stage(
                run_id, AREStage.REPORT_GENERATION,
                asyncio.to_thread(
                    self.report_gen.generate,
                    run_id, paper_id, analysis, equations, parameters,
                    plan, config, sim_result, published_results,
                    comparisons, discrepancies,
                ),
                fallback=ReproducibilityReport(run_id=run_id, paper_id=paper_id),
            )

        except Exception as exc:
            logger.error(f"[ARE] run {run_id} fatal error: {exc}")
            await _upsert_run(run_id, status="failed", stage=AREStage.FAILED.value,
                              error=str(exc))
            await self._broadcast(run_id, AREStage.FAILED, {"error": str(exc)})
            return ReproducibilityReport(
                run_id=run_id, paper_id=paper_id,
                overall_status="Simulation Failed",
                diagnostic_message=str(exc),
            )

        # Persist Neo4j graph nodes for queryable reproducibility history
        await self._write_graph_nodes(
            run_id, paper_id, parameters, plan, sim_result, report
        )

        # Persist final report
        elapsed = round(time.perf_counter() - t_start, 2)
        report_json = json.dumps(_dc_to_dict(report), default=str)
        await _upsert_run(run_id,
            paper_title=report.paper_title,
            status="completed",
            stage=AREStage.COMPLETED.value,
            score=report.score,
            overall_status=report.overall_status,
            report=report_json,
        )
        await self._broadcast(run_id, AREStage.COMPLETED, {
            "score": report.score,
            "status": report.overall_status,
            "elapsed_s": elapsed,
        })
        logger.info(
            f"[ARE] run {run_id} completed in {elapsed}s — "
            f"score={report.score:.1f} status={report.overall_status}"
        )
        return report

    # ── Helpers ───────────────────────────────────────────────────────────────

    async def _run_stage(
        self,
        run_id: str,
        stage: AREStage,
        coro,
        fallback: Any,
    ) -> Any:
        """Await a stage coroutine, update DB, broadcast progress. Never raises."""
        await _upsert_run(run_id, stage=stage.value)
        await self._broadcast(run_id, stage, {"message": f"Starting {stage.value}"})
        try:
            result = await coro
            await self._broadcast(run_id, stage, {"message": f"Completed {stage.value}"})
            return result
        except Exception as exc:
            logger.warning(f"[ARE] stage {stage.value} failed for {run_id}: {exc}")
            await self._broadcast(run_id, stage, {
                "message": f"Stage {stage.value} failed — continuing",
                "error": str(exc),
            })
            return fallback

    async def _write_graph_nodes(
        self,
        run_id: str,
        paper_id: str,
        parameters: List,
        plan: "SimulationPlan",
        sim_result: "SimResult",
        report: "ReproducibilityReport",
    ) -> None:
        """Write ARE results into Neo4j for cross-paper querying."""
        if not self.graph_store or not getattr(self.graph_store, "driver", None):
            return
        try:
            async with self.graph_store.driver.session() as session:
                # ReproducibilityRun node linked to Paper
                await session.run("""
                    MERGE (p:Paper {id: $paper_id})
                    MERGE (r:ReproducibilityRun {run_id: $run_id})
                    SET r.score         = $score,
                        r.status        = $status,
                        r.sim_type      = $sim_type,
                        r.sim_success   = $sim_success,
                        r.created_at    = $created_at
                    MERGE (p)-[:HAS_REPRODUCIBILITY_RUN]->(r)
                """, {
                    "paper_id":   paper_id,
                    "run_id":     run_id,
                    "score":      report.score,
                    "status":     report.overall_status,
                    "sim_type":   plan.sim_type.value,
                    "sim_success": sim_result.success,
                    "created_at": report.created_at,
                })

                # Parameter nodes (first 20, skip missing ones)
                for param in [p for p in parameters if not p.is_missing][:20]:
                    await session.run("""
                        MERGE (p:Paper {id: $paper_id})
                        MERGE (pm:Parameter {symbol: $symbol, paper_id: $paper_id})
                        SET pm.name       = $name,
                            pm.value      = $value,
                            pm.units      = $units,
                            pm.param_type = $ptype
                        MERGE (p)-[:USES_PARAMETER]->(pm)
                    """, {
                        "paper_id": paper_id,
                        "symbol":   param.symbol or param.name,
                        "name":     param.name,
                        "value":    str(param.value) if param.value is not None else "",
                        "units":    param.units,
                        "ptype":    param.param_type.value,
                    })

                # Simulation node
                if sim_result.function_called:
                    await session.run("""
                        MERGE (r:ReproducibilityRun {run_id: $run_id})
                        MERGE (s:Simulation {run_id: $run_id})
                        SET s.function    = $fn,
                            s.success     = $success,
                            s.exec_time_s = $exec_time
                        MERGE (r)-[:EXECUTED]->(s)
                    """, {
                        "run_id":    run_id,
                        "fn":        sim_result.function_called,
                        "success":   sim_result.success,
                        "exec_time": sim_result.execution_time_s,
                    })

            logger.debug(f"[ARE] Neo4j graph nodes written for run {run_id}")
        except Exception as exc:
            logger.warning(f"[ARE] Neo4j graph write failed for {run_id}: {exc}")

    async def _broadcast(self, run_id: str, stage: AREStage, data: Dict) -> None:
        if not self.ws_manager:
            return
        try:
            await self.ws_manager.broadcast({
                "type":    "are_progress",
                "run_id":  run_id,
                "stage":   stage.value,
                "data":    data,
                "ts":      datetime.now(timezone.utc).isoformat(),
            })
        except Exception:
            pass


# ── Module-level singleton ────────────────────────────────────────────────────

_engine: Optional[AREngine] = None


def get_are_engine(ws_manager=None, graph_store=None) -> AREngine:
    global _engine
    if _engine is None:
        _engine = AREngine(ws_manager=ws_manager, graph_store=graph_store)
    else:
        if ws_manager is not None and _engine.ws_manager is None:
            _engine.ws_manager = ws_manager
        if graph_store is not None and _engine.graph_store is None:
            _engine.graph_store = graph_store
    return _engine
