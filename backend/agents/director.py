"""
Research Director Agent — orchestrates all sub-agents.
Uses deterministic routing (no LLM for planning) and asyncio.gather for
independent agent pairs to cut wall-clock time by ~40%.

run_data_analysis() uses a deterministic stats formatter instead of a free-form
LLM interpretation call. The LLM added no information (it just rephrased numbers
from the stats dict) and introduced 5–30s latency. The formatter is always more
precise and runs in < 1ms.
"""

import asyncio
import json
from typing import Dict, Any, List, Optional
from loguru import logger
from utils.llm import ollama_chat
from agents.search import SearchAgent
from agents.reader import ReaderAgent
from agents.knowledge_extractor import KnowledgeExtractorAgent
from agents.retrieval_reasoning import RetrievalReasoningAgent
from agents.contradiction import ContradictionAgent
from agents.gap_discovery import GapDiscoveryAgent
from agents.hypothesis import HypothesisAgent
from agents.report_writer import ReportWriterAgent
from agents.reflection import ReflectionAgent
from agents.statistical_analysis import StatisticalAnalysisAgent
from execution.dag import Task, TaskGraph, Scheduler, TaskStatus, TaskResult
from memory.memory_manager import MemoryManager
from agents.reviewer import ReviewerAgent


def _format_stats_interpretation(context: str, results: Dict) -> str:
    """
    Build a structured statistical interpretation from the stats dict without
    an LLM call. Runs in < 1ms, produces more precise output than LLM rephrasing.

    The LLM call it replaces asked for: (1) what the data shows, (2) statistical
    significance, (3) relation to literature, (4) implications. Items 1 and 2 are
    fully deterministic from the numbers. Items 3 and 4 require literature context
    that run_data_analysis() doesn't have — the LLM was hallucinating generic
    physics platitudes. Users who need grounded interpretation should use the
    literature_review or write_paper flows.
    """
    lines: List[str] = []

    summary = results.get("summary", {})
    tests = results.get("tests", [])
    error = results.get("error")

    if error:
        return f"Statistical analysis encountered an error: {error}"

    if not summary and not tests:
        return "No numeric data found. Upload a CSV or structured data file to enable statistical analysis."

    if summary:
        lines.append("## Descriptive Statistics\n")
        for col, stats in summary.items():
            n = stats.get("n", 0)
            mean = stats.get("mean", 0)
            std = stats.get("std", 0)
            mn = stats.get("min", 0)
            mx = stats.get("max", 0)
            median = stats.get("median", 0)
            cv = (std / mean * 100) if mean != 0 else 0
            lines.append(
                f"**{col}** (n={n}): "
                f"mean={mean:.4g} ± {std:.4g} (CV={cv:.1f}%), "
                f"median={median:.4g}, "
                f"range=[{mn:.4g}, {mx:.4g}]"
            )

    if tests:
        lines.append("\n## Statistical Tests\n")
        for test in tests:
            name = test.get("test", "")
            if name == "Pearson Correlation":
                r = test.get("correlation", 0)
                p = test.get("p_value", 1)
                sig = "statistically significant" if test.get("significant") else "not statistically significant"
                strength = (
                    "strong" if abs(r) > 0.7
                    else "moderate" if abs(r) > 0.4
                    else "weak"
                )
                direction = "positive" if r > 0 else "negative"
                lines.append(
                    f"**{name}** — {test['variables'][0]} vs {test['variables'][1]}: "
                    f"r={r:.4f}, p={p:.4f} → {sig} at α=0.05. "
                    f"{strength.capitalize()} {direction} linear relationship."
                )
            elif name == "Shapiro-Wilk Normality":
                w = test.get("statistic", 0)
                p = test.get("p_value", 1)
                conclusion = "consistent with a normal distribution" if test.get("is_normal") else "deviates from normality"
                lines.append(
                    f"**{name}** — {test.get('variable', '')}: "
                    f"W={w:.4f}, p={p:.4f} → distribution {conclusion} (α=0.05)."
                )
            else:
                lines.append(f"**{name}**: {json.dumps(test, default=str)}")

    if context:
        lines.append(f"\n## Research Context\n\n{context}")

    lines.append(
        "\n_For interpretation in the context of existing literature, "
        "run a Literature Review or Write Paper with this data attached._"
    )

    return "\n".join(lines)


class ResearchDirector:
    def __init__(self, vector_store, graph_store, ws_manager, client_id: str):
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.ws_manager = ws_manager
        self.client_id = client_id
        self.memory: Dict[str, Any] = {}

    async def emit(self, agent: str, status: str, message: str, data: Any = None):
        await self.ws_manager.send_agent_update(
            self.client_id, agent, status, message, data
        )

    async def _save_to_memory(self, mm: MemoryManager, topic: str, final: Dict,
                              session_id: Optional[str] = None) -> None:
        """Persist research artifacts across all three memory systems (best-effort)."""
        try:
            papers = final.get("papers") or []
            knowledge = final.get("knowledge") or {}
            gaps = final.get("gaps") or []
            report = final.get("report") or {}
            reflection = final.get("reflection") or {}

            await asyncio.gather(
                mm.remember_search(topic, papers),
                mm.remember_gaps(topic, gaps),
                mm.remember_report(
                    topic,
                    "literature_review",
                    report.get("word_count", 0),
                    float(reflection.get("quality_score") or 0.0),
                ),
                mm.remember_concepts(
                    topic,
                    knowledge.get("concepts") or [],
                    knowledge.get("methods") or [],
                ),
                mm.record_event("report_generated", {
                    "topic": topic,
                    "word_count": report.get("word_count", 0),
                    "quality_score": float(reflection.get("quality_score") or 0.0),
                    "paper_count": len(papers),
                    "gap_count": len(gaps),
                }, session_id=session_id),
                return_exceptions=True,
            )
            logger.debug(f"[director] memory saved for: {topic[:60]}")
        except Exception as e:
            logger.debug(f"[director] memory save failed (non-critical): {e}")

    async def handle(self, message: Dict[str, Any]):
        action = message.get("action", "research")
        payload = message.get("payload", {})
        logger.info(f"Director received action={action}")

        if action == "literature_review":
            await self.run_literature_review(payload)
        elif action == "write_paper":
            await self.run_paper_writing(payload)
        elif action == "analyze_data":
            await self.run_data_analysis(payload)
        elif action == "generate_hypotheses":
            await self.run_hypothesis_generation(payload)
        elif action == "research":
            await self.run_free_research(payload)
        else:
            await self.emit("director", "error", f"Unknown action: {action}")

    def _route(self, request: str) -> Dict:
        """Deterministic routing based on keywords — no LLM needed."""
        req_lower = request.lower()

        if any(w in req_lower for w in ("review", "survey", "literature", "overview")):
            plan = ["search_literature", "extract_knowledge", "contradiction_check",
                    "gap_discovery", "write_report", "reflection"]
            objective = "literature_review"
        elif any(w in req_lower for w in ("hypothesis", "hypothes", "predict")):
            plan = ["gap_discovery", "hypothesis_generation"]
            objective = "hypothesis_generation"
        elif any(w in req_lower for w in ("data", "experiment", "analys", "statistic")):
            plan = ["statistical_analysis", "retrieve_reasoning"]
            objective = "data_analysis"
        elif any(w in req_lower for w in ("write", "paper", "draft", "manuscript")):
            plan = ["search_literature", "statistical_analysis", "retrieve_reasoning",
                    "write_report", "reflection"]
            objective = "paper_writing"
        else:
            plan = ["search_literature", "extract_knowledge", "contradiction_check",
                    "gap_discovery", "write_report", "reflection"]
            objective = "general_research"

        words = request.split()
        topic = " ".join(words[:8]) if len(words) > 8 else request

        return {"plan": plan, "objective": objective, "topic": topic, "context": ""}

    async def run_literature_review(self, payload: Dict):
        topic = payload.get("topic", "")
        project_id = payload.get("project_id")

        await self.emit("director", "running", f"Planning literature review on: {topic}")

        vs = self.vector_store
        gs = self.graph_store

        # ── Recall prior research across all memory systems (5s timeout) ─────────
        mm = MemoryManager(vector_store=vs, project_id=project_id)
        try:
            memory_ctx = await asyncio.wait_for(
                mm.recall_for_topic(topic), timeout=5.0
            )
        except Exception:
            memory_ctx = {"episodic": [], "semantic": [], "procedural": []}

        prior = memory_ctx.get("semantic") or []
        # Surface search-type semantic memories as prior searches
        prior_searches = [m for m in prior if m.get("memory_type") == "prior_search"]
        if prior_searches:
            summaries = [f"'{s['key']}'" for s in prior_searches[:3]]
            await self.emit(
                "director", "running",
                f"Prior research found: {', '.join(summaries)}",
                {"prior_searches": prior_searches},
            )

        # Surface recommended strategies
        strategies = memory_ctx.get("procedural") or []
        if strategies:
            strategy_names = [s["name"] for s in strategies[:2]]
            await self.emit(
                "director", "running",
                f"Applying strategies: {', '.join(strategy_names)}",
                {"strategies": strategies},
            )

        # ── Task definitions (closures over topic / stores / ws) ────────────────
        async def _search(context, deps):
            results = await SearchAgent(vs, gs).search(topic, project_id=project_id)
            asyncio.create_task(mm.record_event("search", {
                "query": topic,
                "result_count": len(results),
            }))
            return results

        async def _extract(context, deps):
            return await KnowledgeExtractorAgent(vs, gs).extract_from_papers(
                deps.get("search") or []
            )

        async def _contradiction(context, deps):
            return await ContradictionAgent().check(deps.get("search") or [])

        async def _gap(context, deps):
            return await GapDiscoveryAgent(gs).find_gaps(topic, deps.get("search") or [])

        async def _report(context, deps):
            return await ReportWriterAgent(vs).write_literature_review(
                topic=topic,
                papers=deps.get("search") or [],
                contradictions=deps.get("contradiction") or [],
                gaps=deps.get("gap_discovery") or [],
                ws_manager=self.ws_manager,
                client_id=self.client_id,
            )

        async def _plagiarism(context, deps):
            content = (deps.get("report") or {}).get("content", "")
            return await vs.plagiarism_check(content[:3000])

        async def _reflection(context, deps):
            return await ReflectionAgent().evaluate("literature_review", {
                "papers": deps.get("search") or [],
                "contradictions": deps.get("contradiction") or [],
                "gaps": deps.get("gap_discovery") or [],
                "report": deps.get("report") or {},
                "plagiarism": deps.get("plagiarism") or {},
            })

        # ── Agent name + label for each DAG task ────────────────────────────────
        _LABELS: Dict[str, tuple] = {
            "search":           ("search",             f"Searching for papers on: {topic}"),
            "extract_knowledge": ("knowledge_extraction", "Extracting concepts and claims..."),
            "contradiction":    ("contradiction",       "Checking for conflicting findings..."),
            "gap_discovery":    ("gap_discovery",       "Identifying research gaps..."),
            "report":           ("report_writer",       "Writing literature review..."),
            "plagiarism":       ("plagiarism",          "Checking for plagiarism..."),
            "reflection":       ("reflection",          "Self-evaluating output quality..."),
        }

        async def _on_event(event: str, task_id: str, result: Optional[TaskResult]):
            agent, label = _LABELS.get(task_id, (task_id, task_id))
            if event == "running":
                await self.emit(agent, "running", label)
            elif event == "done":
                out = result.output
                if task_id == "search":
                    await self.emit(agent, "done",
                                    f"Found {len(out or [])} papers",
                                    {"count": len(out or [])})
                elif task_id == "extract_knowledge":
                    await self.emit(agent, "done",
                                    f"Extracted {len((out or {}).get('concepts', []))} concepts", out)
                elif task_id == "contradiction":
                    await self.emit(agent, "done",
                                    f"Found {len(out or [])} contradictions",
                                    {"contradictions": out or []})
                elif task_id == "gap_discovery":
                    await self.emit(agent, "done",
                                    f"Found {len(out or [])} gaps",
                                    {"gaps": out or []})
                elif task_id == "report":
                    pass  # report_writer streams tokens directly; no extra emit needed
                elif task_id == "plagiarism":
                    score = (out or {}).get("overall_score", 0)
                    await self.emit(agent, "done", f"Similarity score: {score:.1%}", out)
                elif task_id == "reflection":
                    score = (out or {}).get("quality_score", 0)
                    await self.emit(agent, "done", f"Quality score: {score:.1f}/10", out)
            elif event == "failed":
                await self.emit(agent, "error", f"{label} failed: {result.error}")
            elif event == "skipped":
                await self.emit(agent, "skipped", f"{label} skipped (dependency failed)")

        # ── DAG definition ───────────────────────────────────────────────────────
        # Wave 0: search
        # Wave 1: extract_knowledge, contradiction, gap_discovery  (all depend on search)
        # Wave 2: report  (depends on all wave-1 results + search for papers)
        # Wave 3: plagiarism, reflection  (both depend on report; reflection also needs wave-1)
        graph = (
            TaskGraph()
            .add(Task("search",           _search,       max_retries=2, timeout_secs=60.0))
            .add(Task("extract_knowledge", _extract,     deps=["search"],              max_retries=1, timeout_secs=120.0))
            .add(Task("contradiction",    _contradiction, deps=["search"],              max_retries=1, timeout_secs=60.0))
            .add(Task("gap_discovery",    _gap,           deps=["search"],              max_retries=1, timeout_secs=60.0))
            .add(Task("report",           _report,        deps=["search", "extract_knowledge", "contradiction", "gap_discovery"], max_retries=1, timeout_secs=600.0))
            .add(Task("plagiarism",       _plagiarism,    deps=["report"],              max_retries=1, timeout_secs=30.0))
            .add(Task("reflection",       _reflection,    deps=["report", "plagiarism", "contradiction", "gap_discovery"], max_retries=1, timeout_secs=30.0))
        )

        scheduler = Scheduler(graph, on_event=_on_event)
        dag_results = await scheduler.run()

        def _out(tid, default=None):
            r = dag_results.get(tid)
            return r.output if r and r.status == TaskStatus.DONE else default

        final = {
            "papers":        _out("search", []),
            "knowledge":     _out("extract_knowledge", {}),
            "contradictions": _out("contradiction", []),
            "gaps":          _out("gap_discovery", []),
            "report":        _out("report", {}),
            "plagiarism":    _out("plagiarism", {}),
            "reflection":    _out("reflection", {}),
            "dag_summary":   scheduler.state.summary(),
        }

        # Persist to all memory systems in the background — does not delay response
        asyncio.create_task(self._save_to_memory(mm, topic, final))

        await self.emit("director", "done", "Literature review complete!", final)

    async def run_paper_writing(self, payload: Dict):
        topic = payload.get("topic", "")
        experimental_data = payload.get("experimental_data", {})
        project_id = payload.get("project_id")

        await self.emit("director", "running", f"Starting research paper on: {topic}")

        # Search + stats analysis — independent, run in parallel
        await self.emit("search", "running", "Gathering supporting literature...")
        search_task = SearchAgent(self.vector_store, self.graph_store).search(
            topic, project_id=project_id, max_results=15
        )

        if experimental_data:
            await self.emit("statistical_analysis", "running", "Analyzing your experimental data...")
            stats_task = StatisticalAnalysisAgent().analyze(experimental_data)
            papers, stats_results = await asyncio.gather(search_task, stats_task)
            await self.emit("statistical_analysis", "done", "Data analysis complete", stats_results)
        else:
            papers = await search_task
            stats_results = {}

        await self.emit("search", "done", f"Found {len(papers)} relevant papers")

        # Retrieve + reason
        await self.emit("retrieval_reasoning", "running", "Building evidence package...")
        rr_agent = RetrievalReasoningAgent(self.vector_store, self.graph_store)
        evidence = await rr_agent.retrieve_and_reason(topic, papers)
        await self.emit("retrieval_reasoning", "done", "Evidence package ready")

        # ── First draft ───────────────────────────────────────────────────────
        await self.emit("report_writer", "running", "Writing research paper (first draft)...")
        writer = ReportWriterAgent(self.vector_store)
        report = await writer.write_full_paper(
            topic=topic,
            papers=papers,
            experimental_data=experimental_data,
            stats_results=stats_results,
            evidence=evidence,
            ws_manager=self.ws_manager,
            client_id=self.client_id,
        )

        # ── Self-critique loop: Writer → Reviewer → Rewriter (max 1 revision) ─
        await self.emit("reviewer", "running", "Reviewing first draft for quality...")
        review = await ReviewerAgent().review(
            content=report.get("content", ""),
            topic=topic,
            papers=papers,
        )
        await self.emit(
            "reviewer", "done",
            f"Review score: {review.get('score', 0):.1f}/10 "
            f"({'rewriting' if review.get('needs_rewrite') else 'accepted'})",
            review,
        )

        if review.get("needs_rewrite") or review.get("score", 10.0) < 7.0:
            await self.emit("report_writer", "running",
                            "Rewriting to address reviewer feedback...")
            report = await writer.rewrite(
                topic=topic,
                original_content=report.get("content", ""),
                reviewer_comments=review,
                papers=papers,
                ws_manager=self.ws_manager,
                client_id=self.client_id,
            )
            await self.emit("report_writer", "done",
                            f"Revision complete ({report.get('word_count', 0)} words)")
        else:
            await self.emit("report_writer", "done",
                            f"First draft accepted ({report.get('word_count', 0)} words)")

        # ── Plagiarism check + LLM peer-review summary (parallel) ─────────────
        word_count = report.get("word_count", 0)
        await self.emit("plagiarism", "running", "Running plagiarism check...")

        if word_count > 500:
            await self.emit("reviewer", "running", "Generating peer-review summary...")
            plag, reviewer_comments = await asyncio.gather(
                self.vector_store.plagiarism_check(report.get("content", "")[:3000]),
                self._simulate_peer_review(report.get("content", ""), topic),
            )
        else:
            plag = await self.vector_store.plagiarism_check(
                report.get("content", "")[:3000]
            )
            reviewer_comments = ["Report too short for full peer-review simulation."]

        await self.emit("plagiarism", "done", f"Similarity: {plag['overall_score']:.1%}", plag)
        await self.emit("reviewer", "done", "Peer review complete",
                        {"comments": reviewer_comments})

        await self.emit("director", "done", "Research paper ready!", {
            "report": report,
            "review": review,
            "plagiarism": plag,
            "reviewer_comments": reviewer_comments,
            "stats": stats_results,
        })

    async def run_data_analysis(self, payload: Dict):
        data = payload.get("data", {})
        context = payload.get("context", "")

        await self.emit("statistical_analysis", "running", "Analyzing experimental data...")
        agent = StatisticalAnalysisAgent()
        results = await agent.analyze(data)
        await self.emit("statistical_analysis", "done", "Analysis complete", results)

        # Deterministic formatter — replaces the previous free-form LLM call.
        # The LLM was rephrasing numbers already in the dict (items 1+2) and
        # hallucinating "literature context" it didn't have (items 3+4).
        # The formatter is always more precise and runs in < 1ms.
        await self.emit("retrieval_reasoning", "running", "Formatting statistical interpretation...")
        interpretation = _format_stats_interpretation(context, results)
        await self.emit("retrieval_reasoning", "done", "Interpretation ready",
                        {"interpretation": interpretation})
        await self.emit("director", "done", "Data analysis complete!",
                        {"analysis": results, "interpretation": interpretation})

    async def run_hypothesis_generation(self, payload: Dict):
        topic = payload.get("topic", "")

        await self.emit("gap_discovery", "running", "Discovering research gaps...")
        gap_agent = GapDiscoveryAgent(self.graph_store)
        gaps = await gap_agent.find_gaps(topic, [])
        await self.emit("gap_discovery", "done", f"{len(gaps)} gaps found")

        await self.emit("hypothesis", "running", "Generating hypotheses...")
        hypo_agent = HypothesisAgent()
        hypotheses = await hypo_agent.generate(topic, gaps)
        await self.emit("hypothesis", "done", f"Generated {len(hypotheses)} hypotheses",
                        {"hypotheses": hypotheses})

        await self.emit("director", "done", "Hypotheses ready!",
                        {"hypotheses": hypotheses, "gaps": gaps})

    async def run_free_research(self, payload: Dict):
        query = payload.get("query", "")
        plan = self._route(query)
        await self.emit("director", "running", f"Research plan: {' → '.join(plan['plan'])}")
        await self.run_literature_review({"topic": plan["topic"], **payload})

    async def _simulate_peer_review(self, content: str, topic: str) -> List[str]:
        if len(content.split()) <= 500:
            return ["Report is too short for a meaningful peer-review simulation."]
        response = await ollama_chat(
            prompt=f"""Review this research paper excerpt on {topic}:
{content[:3000]}

Provide 3-5 peer reviewer comments covering novelty, methodology, evidence quality,
clarity, and suggestions. Format as a JSON array of strings.""",
            system="You are a senior peer reviewer for a top physics journal. Be constructive but rigorous.",
            task_type="review",
        )
        try:
            clean = response.strip().strip("```json").strip("```").strip()
            return json.loads(clean)
        except Exception:
            return [response]
