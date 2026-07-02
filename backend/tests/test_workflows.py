"""Tests for Phase 21 — Dynamic Workflow Engine."""

import asyncio
import uuid

import pytest

from execution.workflow import (
    CheckpointStore, WorkflowCheckpoint, WorkflowEngine, WorkflowPlan,
    WorkflowStep, WorkflowStatus, get_workflow_engine,
)


# ──────────────────────────────────────────────
# WorkflowStatus
# ──────────────────────────────────────────────

class TestWorkflowStatus:
    def test_statuses_exist(self):
        for name in ["PENDING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"]:
            assert hasattr(WorkflowStatus, name)

    def test_string_values(self):
        assert WorkflowStatus.COMPLETED == "completed"
        assert WorkflowStatus.FAILED == "failed"


# ──────────────────────────────────────────────
# WorkflowStep
# ──────────────────────────────────────────────

class TestWorkflowStep:
    def test_basic_creation(self):
        step = WorkflowStep(
            step_id="step-1",
            name="FetchPapers",
            agent="SearchAgent",
            fn=lambda ctx: None,
            deps=[],
        )
        assert step.step_id == "step-1"
        assert step.max_retries == 2

    def test_default_deps(self):
        step = WorkflowStep(step_id="s", name="S", agent="A", fn=lambda c: None)
        assert step.deps == []


# ──────────────────────────────────────────────
# CheckpointStore
# ──────────────────────────────────────────────

class TestCheckpointStore:
    def setup_method(self):
        self.store = CheckpointStore()

    def test_save_and_get(self):
        cp = WorkflowCheckpoint(
            workflow_id="wf-1", step_id="step-1", status="done", output={"result": "ok"}
        )
        self.store.save(cp)
        result = self.store.get("wf-1", "step-1")
        assert result is not None
        assert result.output == {"result": "ok"}

    def test_get_nonexistent(self):
        assert self.store.get("wf-99", "s-99") is None

    def test_get_all_for_workflow(self):
        self.store.save(WorkflowCheckpoint(workflow_id="wf-2", step_id="s1", status="done", output={"x": 1}))
        self.store.save(WorkflowCheckpoint(workflow_id="wf-2", step_id="s2", status="done", output={"x": 2}))
        checkpoints = self.store.get_all("wf-2")
        assert len(checkpoints) == 2

    def test_update_existing_checkpoint(self):
        self.store.save(WorkflowCheckpoint(workflow_id="wf-3", step_id="s1", status="done", output={"v": 1}))
        self.store.save(WorkflowCheckpoint(workflow_id="wf-3", step_id="s1", status="done", output={"v": 2}))
        # Should update, not add duplicate
        checkpoints = self.store.get_all("wf-3")
        assert len(checkpoints) == 1
        assert checkpoints[0].output == {"v": 2}

    def test_clear(self):
        self.store.save(WorkflowCheckpoint(workflow_id="wf-4", step_id="s1", status="done", output={}))
        self.store.clear("wf-4")
        assert self.store.get_all("wf-4") == []


# ──────────────────────────────────────────────
# WorkflowPlan
# ──────────────────────────────────────────────

class TestWorkflowPlan:
    def test_to_dict(self):
        plan = WorkflowPlan(workflow_id="wf-x", name="Test")
        d = plan.to_dict()
        assert d["workflow_id"] == "wf-x"
        assert d["name"] == "Test"
        assert "status" in d

    def test_default_status(self):
        plan = WorkflowPlan()
        assert plan.status == WorkflowStatus.PENDING


# ──────────────────────────────────────────────
# WorkflowEngine — sequential execution
# ──────────────────────────────────────────────

class TestWorkflowEngine:
    def setup_method(self):
        self.engine = WorkflowEngine()

    def _linear_plan(self, wf_id=None) -> tuple:
        wf_id = wf_id or str(uuid.uuid4())
        results = {}

        async def step_a(ctx):
            results["a"] = True
            return {"a_done": True}

        async def step_b(ctx):
            results["b"] = True
            return {"b_done": True}

        plan = WorkflowPlan(
            workflow_id=wf_id,
            name="Linear Test",
            steps=[
                WorkflowStep(step_id="s-a", name="StepA", agent="AgentA", fn=step_a, deps=[]),
                WorkflowStep(step_id="s-b", name="StepB", agent="AgentB", fn=step_b, deps=["s-a"]),
            ],
        )
        return plan, results

    @pytest.mark.asyncio
    async def test_run_linear_workflow(self):
        plan, results = self._linear_plan()
        wf_id = plan.workflow_id
        await self.engine.execute(plan)
        wf = self.engine.get_status(wf_id)
        assert wf["status"] == WorkflowStatus.COMPLETED
        assert results.get("a") is True
        assert results.get("b") is True

    @pytest.mark.asyncio
    async def test_steps_execute_in_dependency_order(self):
        order = []

        async def step_a(ctx):
            order.append("a")
            return {}

        async def step_b(ctx):
            order.append("b")
            return {}

        plan = WorkflowPlan(
            workflow_id=str(uuid.uuid4()),
            name="Ordering Test",
            steps=[
                WorkflowStep(step_id="s-a", name="A", agent="A", fn=step_a, deps=[]),
                WorkflowStep(step_id="s-b", name="B", agent="B", fn=step_b, deps=["s-a"]),
            ],
        )
        await self.engine.execute(plan)
        assert order.index("a") < order.index("b")

    @pytest.mark.asyncio
    async def test_conditional_step_skipped(self):
        executed = []

        async def step_a(ctx):
            return {"flag": False}

        async def step_b(ctx):
            executed.append("b")
            return {}

        plan = WorkflowPlan(
            workflow_id=str(uuid.uuid4()),
            name="Conditional",
            steps=[
                WorkflowStep(step_id="s-a", name="A", agent="A", fn=step_a, deps=[]),
                WorkflowStep(
                    step_id="s-b", name="B", agent="B", fn=step_b, deps=["s-a"],
                    condition=lambda ctx: ctx.get("s-a", {}).get("flag", True) if isinstance(ctx.get("s-a"), dict) else True,
                ),
            ],
        )
        await self.engine.execute(plan)
        assert "b" not in executed

    @pytest.mark.asyncio
    async def test_workflow_retries_on_failure(self):
        call_count = [0]

        async def flaky(ctx):
            call_count[0] += 1
            if call_count[0] < 2:
                raise ValueError("Temporary failure")
            return {"ok": True}

        plan = WorkflowPlan(
            workflow_id=str(uuid.uuid4()),
            name="Retry Test",
            steps=[
                WorkflowStep(
                    step_id="s-flaky", name="Flaky", agent="A",
                    fn=flaky, deps=[], max_retries=3,
                ),
            ],
        )
        await self.engine.execute(plan)
        assert call_count[0] == 2
        status = self.engine.get_status(plan.workflow_id)
        assert status["status"] == WorkflowStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_workflow_fails_after_max_retries(self):
        async def always_fail(ctx):
            raise ValueError("Always fails")

        plan = WorkflowPlan(
            workflow_id=str(uuid.uuid4()),
            name="Always Fail",
            steps=[
                WorkflowStep(
                    step_id="s-fail", name="Fail", agent="A",
                    fn=always_fail, deps=[], max_retries=2,
                ),
            ],
        )
        await self.engine.execute(plan)
        wf = self.engine.get_status(plan.workflow_id)
        assert wf["status"] == WorkflowStatus.FAILED

    @pytest.mark.asyncio
    async def test_list_workflows(self):
        plan, _ = self._linear_plan()
        await self.engine.execute(plan)
        workflows = self.engine.list_workflows()
        ids = [w["workflow_id"] for w in workflows]
        assert plan.workflow_id in ids

    @pytest.mark.asyncio
    async def test_list_workflows_filter_status(self):
        plan, _ = self._linear_plan()
        await self.engine.execute(plan)
        completed = self.engine.list_workflows(status=WorkflowStatus.COMPLETED)
        assert all(w["status"] == WorkflowStatus.COMPLETED for w in completed)

    @pytest.mark.asyncio
    async def test_get_status_includes_checkpoints(self):
        plan, _ = self._linear_plan()
        await self.engine.execute(plan)
        status = self.engine.get_status(plan.workflow_id)
        assert "checkpoints" in status

    @pytest.mark.asyncio
    async def test_get_status_nonexistent(self):
        result = self.engine.get_status("does-not-exist")
        assert result is None

    @pytest.mark.asyncio
    async def test_parallel_steps(self):
        order = []

        async def step_a(ctx):
            await asyncio.sleep(0.01)
            order.append("a")
            return {}

        async def step_b(ctx):
            await asyncio.sleep(0.01)
            order.append("b")
            return {}

        async def step_c(ctx):
            order.append("c")
            return {}

        plan = WorkflowPlan(
            workflow_id=str(uuid.uuid4()),
            name="Parallel",
            steps=[
                WorkflowStep(step_id="s-a", name="A", agent="A", fn=step_a, deps=[]),
                WorkflowStep(step_id="s-b", name="B", agent="B", fn=step_b, deps=[]),
                WorkflowStep(step_id="s-c", name="C", agent="C", fn=step_c, deps=["s-a", "s-b"]),
            ],
        )
        await self.engine.execute(plan)
        assert "c" in order
        assert order.index("c") > max(order.index("a"), order.index("b"))

    @pytest.mark.asyncio
    async def test_cancel_workflow(self):
        engine = WorkflowEngine()
        slow_started = asyncio.Event()

        async def slow_step(ctx):
            slow_started.set()
            await asyncio.sleep(10)
            return {}

        plan = WorkflowPlan(
            workflow_id=str(uuid.uuid4()),
            name="Cancel Test",
            steps=[
                WorkflowStep(step_id="s-slow", name="Slow", agent="A", fn=slow_step, deps=[]),
            ],
        )
        task = asyncio.create_task(engine.execute(plan))
        await asyncio.wait_for(slow_started.wait(), timeout=2.0)
        await engine.cancel(plan.workflow_id)
        # Cancel the asyncio task directly to interrupt the running sleep
        task.cancel()
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            pass
        status = engine.get_status(plan.workflow_id)
        assert status["status"] in (WorkflowStatus.CANCELLED, WorkflowStatus.FAILED)

    def test_singleton(self):
        e1 = get_workflow_engine()
        e2 = get_workflow_engine()
        assert e1 is e2
