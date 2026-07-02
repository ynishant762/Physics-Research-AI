"""DAG-based task execution engine with parallel wave scheduling, retries, and cancellation."""

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set
from loguru import logger


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


@dataclass
class TaskResult:
    task_id: str
    status: TaskStatus
    output: Any = None
    error: Optional[str] = None
    duration_ms: float = 0.0
    attempts: int = 0


@dataclass
class Task:
    id: str
    fn: Callable
    deps: List[str] = field(default_factory=list)
    max_retries: int = 1
    timeout_secs: float = 120.0
    skip_on_dep_failure: bool = True


@dataclass
class ExecutionState:
    """Tracks overall pipeline progress: counts per status + elapsed time."""
    task_count: int
    start_time: float = field(default_factory=time.monotonic)
    completed: int = 0
    failed: int = 0
    skipped: int = 0
    cancelled: int = 0

    def record(self, result: TaskResult) -> None:
        if result.status == TaskStatus.DONE:
            self.completed += 1
        elif result.status == TaskStatus.FAILED:
            self.failed += 1
        elif result.status == TaskStatus.SKIPPED:
            self.skipped += 1
        elif result.status == TaskStatus.CANCELLED:
            self.cancelled += 1

    def summary(self) -> Dict[str, Any]:
        elapsed = (time.monotonic() - self.start_time) * 1000
        return {
            "total": self.task_count,
            "completed": self.completed,
            "failed": self.failed,
            "skipped": self.skipped,
            "cancelled": self.cancelled,
            "elapsed_ms": round(elapsed, 1),
        }


class TaskGraph:
    """Directed acyclic graph of tasks. Computes parallel execution waves."""

    def __init__(self):
        self._tasks: Dict[str, Task] = {}

    def add(self, task: Task) -> "TaskGraph":
        self._tasks[task.id] = task
        return self

    def _validate(self):
        ids = set(self._tasks)
        for task in self._tasks.values():
            for dep in task.deps:
                if dep not in ids:
                    raise ValueError(f"Task '{task.id}' depends on unknown task '{dep}'")
        # Cycle detection via DFS
        visited: Set[str] = set()
        path: Set[str] = set()

        def dfs(node: str):
            visited.add(node)
            path.add(node)
            for dep in self._tasks[node].deps:
                if dep not in visited:
                    dfs(dep)
                elif dep in path:
                    raise ValueError(f"Cycle detected involving '{node}' → '{dep}'")
            path.discard(node)

        for tid in self._tasks:
            if tid not in visited:
                dfs(tid)

    def waves(self) -> List[List[str]]:
        """Topological sort into parallel waves (Kahn's algorithm)."""
        self._validate()
        in_degree: Dict[str, int] = {tid: 0 for tid in self._tasks}
        dependents: Dict[str, List[str]] = {tid: [] for tid in self._tasks}

        for task in self._tasks.values():
            in_degree[task.id] = len(task.deps)
            for dep in task.deps:
                dependents[dep].append(task.id)

        result: List[List[str]] = []
        ready = [tid for tid, deg in in_degree.items() if deg == 0]

        while ready:
            result.append(sorted(ready))
            next_ready = []
            for tid in ready:
                for dependent in dependents[tid]:
                    in_degree[dependent] -= 1
                    if in_degree[dependent] == 0:
                        next_ready.append(dependent)
            ready = next_ready

        if sum(len(w) for w in result) != len(self._tasks):
            raise ValueError("Cycle detected in task graph")

        return result

    def get(self, task_id: str) -> Task:
        return self._tasks[task_id]


class Scheduler:
    """Executes a TaskGraph wave-by-wave with retries, cancellation, and progress reporting.

    on_event: optional async callable(event: str, task_id: str, result: Optional[TaskResult])
        event values: "running" (result=None), "done", "failed", "skipped", "cancelled"
    """

    def __init__(self, graph: TaskGraph, on_event: Optional[Callable] = None):
        self._graph = graph
        self._results: Dict[str, TaskResult] = {}
        self._cancel_event = asyncio.Event()
        self._on_event = on_event
        self._state = ExecutionState(task_count=len(graph._tasks))

    @property
    def state(self) -> ExecutionState:
        return self._state

    def cancel(self):
        self._cancel_event.set()

    async def _emit(self, event: str, task_id: str, result: Optional[TaskResult]) -> None:
        if self._on_event:
            try:
                await self._on_event(event, task_id, result)
            except Exception as exc:
                logger.warning(f"[scheduler] on_event callback raised: {exc}")

    async def run(self, context: Dict[str, Any] = None) -> Dict[str, TaskResult]:
        context = context or {}
        waves = self._graph.waves()
        logger.info(f"[scheduler] Starting {len(self._graph._tasks)} tasks in {len(waves)} waves")

        for wave_idx, wave in enumerate(waves):
            if self._cancel_event.is_set():
                logger.warning("[scheduler] Cancelled before wave %d", wave_idx)
                for tid in wave:
                    result = TaskResult(tid, TaskStatus.CANCELLED)
                    self._results[tid] = result
                    self._state.record(result)
                    await self._emit("cancelled", tid, result)
                continue

            runnable = [tid for tid in wave if self._should_run(tid)]
            skipped = [tid for tid in wave if tid not in runnable]
            for tid in skipped:
                result = TaskResult(tid, TaskStatus.SKIPPED)
                self._results[tid] = result
                self._state.record(result)
                await self._emit("skipped", tid, result)

            if runnable:
                logger.info(f"[scheduler] Wave {wave_idx}: {runnable}")
                aws = [self._run_task(tid, context) for tid in runnable]
                await asyncio.gather(*aws, return_exceptions=True)

        return self._results

    def _should_run(self, task_id: str) -> bool:
        task = self._graph.get(task_id)
        for dep in task.deps:
            dep_result = self._results.get(dep)
            if dep_result is None:
                return False
            if dep_result.status in (TaskStatus.FAILED, TaskStatus.CANCELLED):
                if task.skip_on_dep_failure:
                    return False
        return True

    async def _run_task(self, task_id: str, context: Dict[str, Any]):
        task = self._graph.get(task_id)
        completed_deps = {
            dep: self._results[dep].output
            for dep in task.deps
            if dep in self._results and self._results[dep].status == TaskStatus.DONE
        }

        await self._emit("running", task_id, None)

        for attempt in range(1, task.max_retries + 1):
            if self._cancel_event.is_set():
                result = TaskResult(task_id, TaskStatus.CANCELLED, attempts=attempt)
                self._results[task_id] = result
                self._state.record(result)
                await self._emit("cancelled", task_id, result)
                return

            start = time.monotonic()
            try:
                output = await asyncio.wait_for(
                    task.fn(context=context, deps=completed_deps),
                    timeout=task.timeout_secs,
                )
                duration_ms = (time.monotonic() - start) * 1000
                result = TaskResult(
                    task_id, TaskStatus.DONE,
                    output=output, duration_ms=duration_ms, attempts=attempt,
                )
                self._results[task_id] = result
                self._state.record(result)
                await self._emit("done", task_id, result)
                logger.debug(f"[scheduler] {task_id} done in {duration_ms:.0f}ms (attempt {attempt})")
                return
            except asyncio.TimeoutError:
                duration_ms = (time.monotonic() - start) * 1000
                logger.warning(f"[scheduler] {task_id} timed out after {duration_ms:.0f}ms (attempt {attempt})")
                if attempt == task.max_retries:
                    result = TaskResult(
                        task_id, TaskStatus.FAILED,
                        error="timeout", duration_ms=duration_ms, attempts=attempt,
                    )
                    self._results[task_id] = result
                    self._state.record(result)
                    await self._emit("failed", task_id, result)
            except Exception as exc:
                duration_ms = (time.monotonic() - start) * 1000
                logger.warning(f"[scheduler] {task_id} failed (attempt {attempt}): {exc}")
                if attempt == task.max_retries:
                    result = TaskResult(
                        task_id, TaskStatus.FAILED,
                        error=str(exc), duration_ms=duration_ms, attempts=attempt,
                    )
                    self._results[task_id] = result
                    self._state.record(result)
                    await self._emit("failed", task_id, result)
                else:
                    await asyncio.sleep(min(2 ** attempt, 8))
