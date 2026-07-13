"""PhysicsQAAgent — unified intelligent Q&A orchestrator.

This is the top-level agent that routes queries, assembles structured context,
applies the appropriate reasoning strategy, and verifies the answer.

Pipeline (all stages optional/conditional):

  ┌─────────────────────────────────────────────────────────────┐
  │ 1. QueryRouter → RoutingDecision (intent + pipeline flags)  │
  │ 2. Retrieval                                                │
  │    ├── GraphRAG (always, with graceful Neo4j fallback)      │
  │    └── External search (LITERATURE / HYPOTHESIS only)      │
  │ 3. Physics Engine (COMPUTATION intent only)                 │
  │ 4. ContextBuilder → structured prompt sections             │
  │ 5. Answer generation                                        │
  │    ├── SpeculativeRAG × 3 candidates (HYPOTHESIS/EXPLAIN)  │
  │    ├── ReasoningAgent multi-hop   (HYPOTHESIS/EXPLAIN/ANALOGY)│
  │    └── Single-pass LLM           (FACTUAL/EQUATION/LITERATURE)│
  │ 6. AnswerVerifier → confidence + flags                     │
  └─────────────────────────────────────────────────────────────┘

Response envelope:
  {
    "answer": str,
    "intent": str,
    "confidence": float,
    "trustworthiness": str,
    "flags": [str],
    "papers": [paper_dict, ...],
    "sources": {equations, contradictions, hypotheses},
    "reasoning": {hops, sub_questions},
    "pipeline": [stage_names_used],
  }
"""

import asyncio
import re
from typing import Dict, List, Optional

from loguru import logger

from agents.query_router import QueryIntent, get_query_router
from retrieval.context_builder import get_context_builder
from utils.llm import ollama_chat


_SIMPLE_SYSTEM = """You are PhysicsAI, an expert physics research assistant.
You have access to a structured knowledge base of physics papers, equations,
laws, and verified facts. Answer questions precisely and accurately.
- Use LaTeX notation for equations (e.g. $E = mc^2$)
- Cite papers by title when making specific factual claims
- Acknowledge unresolved debates and knowledge gaps
- Prefer equations and numbers over vague qualitative statements
- If the knowledge base is insufficient, say so explicitly"""


class PhysicsQAAgent:
    """
    Top-level physics Q&A orchestrator.

    Args:
        vector_store: VectorStore for retrieval
        graph_store: GraphStore for graph-augmented retrieval
    """

    def __init__(self, vector_store=None, graph_store=None):
        self.vs = vector_store
        self.gs = graph_store

    async def ask(self, query: str, project_id: Optional[str] = None) -> Dict:
        """
        Answer a physics question using the full pipeline.

        Args:
            query: The user's question.
            project_id: Optional project filter for retrieval.

        Returns:
            Full response envelope (see module docstring).
        """
        pipeline_stages: List[str] = []
        papers: List[Dict] = []
        physics_engine_result: Optional[Dict] = None

        # ── Stage 1: Route ───────────────────────────────────────────────────
        router = get_query_router()
        decision = router.route(query)
        pipeline_stages.append(f"route:{decision.intent.value}")
        logger.info(
            f"[qa] query='{query[:60]}' intent={decision.intent.value} "
            f"conf={decision.confidence:.2f}"
        )

        where_filter: Optional[Dict] = None
        if project_id:
            where_filter = {"project_id": project_id}

        # ── Stage 2a: Physics engine (COMPUTATION) ───────────────────────────
        if decision.use_physics_engine:
            physics_engine_result = await self._run_physics_engine(query)
            if physics_engine_result and physics_engine_result.get("success"):
                pipeline_stages.append("physics_engine")
                # If the engine fully solved it, we can return early with high confidence
                if physics_engine_result.get("exact"):
                    return self._wrap_engine_result(query, decision, physics_engine_result)

        # ── Stage 2b: Retrieval ──────────────────────────────────────────────
        papers = await self._retrieve(query, decision, where_filter)
        pipeline_stages.append(f"retrieve:{len(papers)}papers")

        # ── Stage 3: Context assembly ────────────────────────────────────────
        builder = get_context_builder()
        structured_context = await builder.build(query=query, papers=papers)
        pipeline_stages.append("context_builder")

        # ── Stage 4: Answer generation ───────────────────────────────────────
        answer_data = await self._generate_answer(
            query=query,
            decision=decision,
            structured_context=structured_context,
            papers=papers,
        )
        pipeline_stages.append(f"generate:{answer_data.get('method', '?')}")

        answer_text = answer_data.get("answer", "")
        if not answer_text.strip():
            answer_text = "Insufficient knowledge base coverage to answer this question confidently."

        # ── Stage 5: Verification ────────────────────────────────────────────
        verification: Dict = {}
        if len(answer_text.split()) >= 80:
            try:
                from agents.answer_verifier import get_answer_verifier
                verifier = get_answer_verifier()
                verification = await verifier.verify(answer_text, query=query)
                pipeline_stages.append("verify")
            except Exception as e:
                logger.debug(f"[qa] verification failed: {e}")

        # ── Build response envelope ──────────────────────────────────────────
        return {
            "answer":          answer_text,
            "intent":          decision.intent.value,
            "confidence":      verification.get("overall_confidence", decision.confidence),
            "trustworthiness": verification.get("trustworthiness", "uncertain"),
            "flags":           verification.get("flags", []),
            "papers":          papers[:8],
            "sources": {
                "equations":    verification.get("equation_checks", []),
                "claims_checked": verification.get("claims_checked", 0),
                "verdicts":     verification.get("verdicts", {}),
            },
            "reasoning": {
                "hops":          answer_data.get("hops", 1),
                "sub_questions": answer_data.get("sub_questions", []),
                "consistency":   answer_data.get("consistency"),
            },
            "pipeline": pipeline_stages,
            "physics_engine": physics_engine_result,
        }

    # ── Retrieval ──────────────────────────────────────────────────────────────

    async def _retrieve(
        self,
        query: str,
        decision,
        where_filter: Optional[Dict],
    ) -> List[Dict]:
        """Run GraphRAG retrieval, optionally augmented with external search."""
        papers: List[Dict] = []

        # Internal knowledge base (GraphRAG → OKF)
        if self.vs:
            try:
                from retrieval.graph_rag import get_graph_rag_retriever
                retriever = get_graph_rag_retriever(
                    vector_store=self.vs,
                    graph_store=self.gs,
                )
                kb_papers = await retriever.search(
                    query, n=decision.max_results, where=where_filter
                )
                papers.extend(kb_papers)
            except Exception as e:
                logger.debug(f"[qa] GraphRAG retrieval failed: {e}")

        # External search for LITERATURE / HYPOTHESIS
        if decision.search_external and len(papers) < 10:
            try:
                from agents.search import SearchAgent
                agent = SearchAgent(self.vs, self.gs)
                ext_papers = await agent.search(query, max_results=10)
                existing_ids = {p.get("id", "") for p in papers}
                for ep in ext_papers:
                    if ep.get("id", ep.get("title", ""))[:50] not in existing_ids:
                        papers.append(ep)
                        existing_ids.add(ep.get("id", ep.get("title", ""))[:50])
            except Exception as e:
                logger.debug(f"[qa] external search failed: {e}")

        return papers[:decision.max_results]

    # ── Answer generation ──────────────────────────────────────────────────────

    async def _generate_answer(
        self,
        query: str,
        decision,
        structured_context: str,
        papers: List[Dict],
    ) -> Dict:
        """Choose and execute the right generation strategy."""

        # ── SpeculativeRAG for hypothesis / explanation ──────────────────────
        if decision.use_speculative_rag:
            try:
                from retrieval.speculative_rag import get_speculative_rag
                spec = get_speculative_rag(n_candidates=3)
                result = await spec.generate_and_select(
                    query=query,
                    structured_context=structured_context,
                    papers=papers,
                    llm_score_top=False,   # keep cost down; enable for premium
                )
                if result.get("answer"):
                    return {**result, "method": "speculative_rag", "hops": 1, "sub_questions": []}
            except Exception as e:
                logger.debug(f"[qa] speculative RAG failed, falling back: {e}")

        # ── Multi-hop reasoning for complex queries ──────────────────────────
        if decision.use_multi_hop:
            try:
                from agents.reasoning_agent import get_reasoning_agent
                reasoner = get_reasoning_agent(vector_store=self.vs)
                result = await reasoner.run(
                    query=query,
                    structured_context=structured_context,
                    papers=papers,
                )
                if result.get("answer"):
                    return {**result, "method": "multi_hop"}
            except Exception as e:
                logger.debug(f"[qa] multi-hop reasoning failed, falling back: {e}")

        # ── Single-pass LLM (default fallback) ──────────────────────────────
        prompt = (
            f"{structured_context}\n\n"
            "Answer the [QUERY] above using the structured knowledge provided."
        )
        try:
            answer = await ollama_chat(
                prompt=prompt,
                system=_SIMPLE_SYSTEM,
                temperature=0.15,
                task_type="synthesis",
            )
        except Exception as e:
            answer = f"Generation error: {e}"

        return {
            "answer": answer,
            "method": "single_pass",
            "hops": 1,
            "sub_questions": [],
        }

    # ── Physics engine integration ─────────────────────────────────────────────

    async def _run_physics_engine(self, query: str) -> Optional[Dict]:
        """Try to solve a computation query using math solver, simulation agent, or symbolic engine."""

        # 1. Try PhysicsSimulationAgent (keyword-based tool dispatch)
        try:
            from agents.physics_simulation_agent import PhysicsSimulationAgent
            sim_agent = PhysicsSimulationAgent()
            sim_result = await sim_agent.run({"query": query})
            if sim_result and sim_result.get("success"):
                return {
                    "success": True,
                    "exact": False,
                    "source": "simulation_agent",
                    "result": sim_result,
                }
        except Exception as e:
            logger.debug(f"[qa] simulation agent failed: {e}")

        # 2. Try MathSolverAgent for equation-solving (ODE / root / eigenvalue / integral)
        try:
            from agents.math_solver_agent import MathSolverAgent
            solver = MathSolverAgent()
            math_result = await solver.run({"query": query})
            if math_result and math_result.get("success"):
                return {
                    "success": True,
                    "exact": True,
                    "source": "math_solver",
                    "result": math_result,
                }
        except Exception as e:
            logger.debug(f"[qa] math solver failed: {e}")

        # 3. Symbolic fallback via LaTeX extraction + MathAnalyzer
        try:
            latex_match = re.search(r"\$([^$]+)\$", query)
            if not latex_match:
                return None

            from phys_math.analyzer import get_analyzer
            analyzer = get_analyzer()
            result = await analyzer.simplify(latex_match.group(1))
            if result.get("result"):
                return {
                    "success": True,
                    "exact": True,
                    "source": "symbolic",
                    "latex": latex_match.group(1),
                    "result": result,
                }
        except Exception as e:
            logger.debug(f"[qa] symbolic engine failed: {e}")
        return None

    def _wrap_engine_result(self, query: str, decision, engine_result: Dict) -> Dict:
        """Wrap an exact physics engine result as a full response."""
        result = engine_result.get("result", {})
        answer = (
            f"**Computed result**\n\n"
            f"Input: ${engine_result.get('latex', '')}$\n\n"
            f"Result: {result.get('result', 'See details')}\n\n"
            f"*Computed symbolically via SymPy — no LLM inference used.*"
        )
        return {
            "answer": answer,
            "intent": decision.intent.value,
            "confidence": 0.95,
            "trustworthiness": "high",
            "flags": [],
            "papers": [],
            "sources": {},
            "reasoning": {"hops": 0, "sub_questions": []},
            "pipeline": ["route:computation", "physics_engine:exact"],
            "physics_engine": engine_result,
        }


# ── Module-level factory ───────────────────────────────────────────────────────

_qa_agent: Optional[PhysicsQAAgent] = None


def get_physics_qa_agent(vector_store=None, graph_store=None) -> PhysicsQAAgent:
    global _qa_agent
    if _qa_agent is None:
        _qa_agent = PhysicsQAAgent(vector_store=vector_store, graph_store=graph_store)
    else:
        if vector_store is not None and _qa_agent.vs is None:
            _qa_agent.vs = vector_store
        if graph_store is not None and _qa_agent.gs is None:
            _qa_agent.gs = graph_store
    return _qa_agent
