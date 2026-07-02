"""Dynamic DAG-based workflow engine with checkpoints and resumable execution (Phase 21)."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from loguru import logger

from execution.dag import Scheduler, Task, TaskGraph, TaskStatus


class WorkflowStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class WorkflowStep:
    step_id: str
    name: str
    agent: str
    fn: Callable
    deps: List[str] = field(default_factory=list)
    condition: Optional[Callable[[Dict], bool]] = None
    max_retries: int = 2
    timeout_secs: float = 300.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkflowCheckpoint:
    workflow_id: str
    step_id: str
    status: str
    output: Any
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    attempt: int = 1


@dataclass
class WorkflowPlan:
    workflow_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    description: str = ""
    steps: List[WorkflowStep] = field(default_factory=list)
    status: WorkflowStatus = WorkflowStatus.PENDING
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    results: Dict[str, Any] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "name": self.name,
            "description": self.description,
            "step_count": len(self.steps),
            "status": self.status.value,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "metadata": self.metadata,
            "results": self.results,
            "errors": self.errors,
        }


class CheckpointStore:
    """In-memory checkpoint store."""

    def __init__(self) -> None:
        self._store: Dict[str, List[WorkflowCheckpoint]] = {}

    def save(self, checkpoint: WorkflowCheckpoint) -> None:
        wid = checkpoint.workflow_id
        if wid not in self._store:
            self._store[wid] = []
        existing = {c.step_id for c in self._store[wid]}
        if checkpoint.step_id in existing:
            self._store[wid] = [
                c if c.step_id != checkpoint.step_id else checkpoint
                for c in self._store[wid]
            ]
        else:
            self._store[wid].append(checkpoint)

    def get(self, workflow_id: str, step_id: str) -> Optional[WorkflowCheckpoint]:
        for c in self._store.get(workflow_id, []):
            if c.step_id == step_id:
                return c
        return None

    def get_all(self, workflow_id: str) -> List[WorkflowCheckpoint]:
        return list(self._store.get(workflow_id, []))

    def clear(self, workflow_id: str) -> None:
        self._store.pop(workflow_id, None)


class WorkflowEngine:
    """
    Dynamic workflow engine.

    - Builds TaskGraph from WorkflowPlan steps
    - Evaluates step conditions before executing
    - Saves checkpoints after each step
    - Can resume from last checkpoint on retry
    - Tracks all active workflows in memory
    """

    def __init__(self, checkpoint_store: Optional[CheckpointStore] = None) -> None:
        self._checkpoints = checkpoint_store or CheckpointStore()
        self._active: Dict[str, WorkflowPlan] = {}
        self._cancel_flags: Dict[str, bool] = {}

    async def execute(
        self,
        plan: WorkflowPlan,
        context: Optional[Dict[str, Any]] = None,
        on_progress: Optional[Callable[[str, str, Any], None]] = None,
        resume: bool = False,
    ) -> WorkflowPlan:
        ctx = context or {}
        plan.status = WorkflowStatus.RUNNING
        plan.started_at = datetime.now(timezone.utc).isoformat()
        self._active[plan.workflow_id] = plan
        self._cancel_flags[plan.workflow_id] = False

        try:
            graph = TaskGraph()
            for step in plan.steps:
                # Skip already completed steps on resume
                if resume:
                    cp = self._checkpoints.get(plan.workflow_id, step.step_id)
                    if cp and cp.status == "done":
                        plan.results[step.step_id] = cp.output
                        continue

                # Build a closure capturing step
                step_ctx = step

                async def _run_step(s: WorkflowStep = step_ctx, **_) -> Any:
                    if self._cancel_flags.get(plan.workflow_id):
                        raise asyncio.CancelledError()
                    # Evaluate condition
                    if s.condition is not None and not s.condition({**ctx, **plan.results}):
                        logger.info(f"[workflow] Skipping step {s.step_id} (condition=False)")
                        return None
                    logger.info(f"[workflow] Executing step {s.step_id} ({s.name})")
                    result = await asyncio.wait_for(
                        s.fn({**ctx, **plan.results}), timeout=s.timeout_secs
                    )
                    plan.results[s.step_id] = result
                    cp = WorkflowCheckpoint(
                        workflow_id=plan.workflow_id,
                        step_id=s.step_id,
                        status="done",
                        output=result,
                    )
                    self._checkpoints.save(cp)
                    if on_progress:
                        on_progress(s.step_id, "done", result)
                    return result

                task = Task(
                    id=step.step_id,
                    fn=_run_step,
                    deps=step.deps,
                    max_retries=step.max_retries,
                    timeout_secs=step.timeout_secs,
                )
                graph.add(task)

            runner = Scheduler(graph)
            summary = await runner.run()
            failed = [
                tid for tid, r in runner._results.items()
                if r.status == TaskStatus.FAILED
            ]
            if failed:
                plan.status = WorkflowStatus.FAILED
                for tid in failed:
                    r = runner._results[tid]
                    plan.errors[tid] = r.error or "unknown error"
            else:
                plan.status = WorkflowStatus.COMPLETED

        except asyncio.CancelledError:
            plan.status = WorkflowStatus.CANCELLED
        except Exception as exc:
            plan.status = WorkflowStatus.FAILED
            logger.exception(f"[workflow] {plan.workflow_id} failed: {exc}")

        plan.completed_at = datetime.now(timezone.utc).isoformat()
        return plan

    async def cancel(self, workflow_id: str) -> bool:
        if workflow_id in self._cancel_flags:
            self._cancel_flags[workflow_id] = True
            if workflow_id in self._active:
                self._active[workflow_id].status = WorkflowStatus.CANCELLED
            return True
        return False

    def get_status(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        plan = self._active.get(workflow_id)
        if plan is None:
            return None
        return {
            **plan.to_dict(),
            "checkpoints": [
                {"step_id": c.step_id, "status": c.status, "timestamp": c.timestamp}
                for c in self._checkpoints.get_all(workflow_id)
            ],
        }

    def list_workflows(
        self, status: Optional[WorkflowStatus] = None
    ) -> List[Dict[str, Any]]:
        plans = list(self._active.values())
        if status:
            plans = [p for p in plans if p.status == status]
        return [p.to_dict() for p in plans]


_engine: Optional[WorkflowEngine] = None


def get_workflow_engine() -> WorkflowEngine:
    global _engine
    if _engine is None:
        _engine = WorkflowEngine(CheckpointStore())
    return _engine
