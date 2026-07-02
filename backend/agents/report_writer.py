"""Report Writer Agent — writes literature reviews and full research papers."""

import json
from typing import List, Dict
from loguru import logger
from utils.llm import ollama_chat, ollama_stream
from monitoring.telemetry import trace_agent, get_metrics


class ReportWriterAgent:
    def __init__(self, vector_store):
        self.vector_store = vector_store

    def _format_references(self, papers: List[Dict]) -> str:
        refs = []
        for i, p in enumerate(papers, 1):
            authors = ", ".join(p.get("authors", [])[:3])
            if len(p.get("authors", [])) > 3:
                authors += " et al."
            year = p.get("year", "n.d.")
            title = p.get("title", "")
            venue = p.get("venue", "")
            doi = p.get("doi", "")
            ref = f"[{i}] {authors} ({year}). {title}."
            if venue:
                ref += f" {venue}."
            if doi:
                ref += f" https://doi.org/{doi}"
            refs.append(ref)
        return "\n".join(refs)

    @trace_agent("report_writer")
    async def write_literature_review(
        self,
        topic: str,
        papers: List[Dict],
        contradictions: List[Dict],
        gaps: List[Dict],
        ws_manager=None,
        client_id: str = None,
    ) -> Dict:
        ref_text = self._format_references(papers)
        contradiction_text = "\n".join(
            f"- {c.get('paper1', '')} vs {c.get('paper2', '')}: {c.get('conflict', '')}"
            for c in contradictions[:3]
        ) or "No major contradictions found."
        gap_text = "\n".join(
            f"- {g.get('gap', '')} (Priority: {g.get('priority', '')})"
            for g in gaps[:5]
        ) or "No significant gaps identified."

        paper_summaries = "\n\n".join(
            f"**{p.get('title', '')}** ({p.get('year', '')}) — {p.get('authors', [''])[0]} et al.\n{p.get('abstract', '')[:400]}"
            for p in papers[:12]
        )

        prompt = f"""Write a comprehensive literature review on: {topic}

Available papers:
{paper_summaries}

Contradictions in literature:
{contradiction_text}

Research gaps:
{gap_text}

Write a well-structured literature review with:
1. Introduction (background and motivation)
2. Overview of main research themes
3. Key methodologies and approaches
4. Major findings and results
5. Contradictions and debates in the field
6. Research gaps and future directions
7. Conclusion

Use proper academic writing. Cite papers as [Author et al., Year].
Minimum 1000 words. Be thorough and analytical."""

        content = ""
        token_count = 0
        async for token in ollama_stream(
            prompt=prompt,
            system="You are an expert physics researcher and academic writer. Write in IEEE/APS journal style.",
            task_type="report_writing",
            temperature=0.3,
        ):
            content += token
            token_count += 1
            if ws_manager and client_id:
                await ws_manager.send_stream_token(client_id, token)

        if ws_manager and client_id:
            await ws_manager.send_stream_token(client_id, "", done=True)

        # Record streaming token count as a metric
        registry = get_metrics()
        await registry.record("llm.stream_tokens", token_count, model=REASONING_MODEL)

        latex = self._markdown_to_latex(content, topic, papers)

        return {
            "title": f"Literature Review: {topic}",
            "content": content,
            "latex": latex,
            "references": ref_text,
            "paper_count": len(papers),
            "word_count": len(content.split()),
        }

    @trace_agent("report_writer_full_paper")
    async def write_full_paper(
        self,
        topic: str,
        papers: List[Dict],
        experimental_data: Dict,
        stats_results: Dict,
        evidence: Dict,
        ws_manager=None,
        client_id: str = None,
    ) -> Dict:
        ref_text = self._format_references(papers)

        data_desc = ""
        if experimental_data:
            summary = experimental_data.get("summary", {})
            data_desc = f"Experimental data: {json.dumps(summary, default=str)[:500]}"

        stats_desc = ""
        if stats_results.get("summary"):
            stats_desc = f"Statistical results: {json.dumps(stats_results.get('summary', {}), default=str)[:500]}"
            for test in stats_results.get("tests", [])[:3]:
                stats_desc += f"\n{test.get('test', '')}: {json.dumps(test, default=str)[:200]}"

        paper_summaries = "\n".join(
            f"- {p.get('title', '')} ({p.get('year', '')}): {p.get('abstract', '')[:250]}"
            for p in papers[:10]
        )

        prompt = f"""Write a complete research paper on: {topic}

Supporting literature:
{paper_summaries}

{data_desc}
{stats_desc}

Evidence synthesis:
{evidence.get('synthesis', '')[:500]}

Write a complete research paper with these sections:
1. Title and Abstract (250 words)
2. Introduction (motivation, context, objectives)
3. Related Work (citing relevant papers)
4. Methodology (experimental/theoretical approach)
5. Results (present findings clearly, reference data)
6. Discussion (interpret results, compare with literature)
7. Conclusion (summary, future work)
8. References

Use formal academic writing. Include specific citations like [Author, Year].
This paper should be publication-ready quality."""

        content = ""
        token_count = 0
        async for token in ollama_stream(
            prompt=prompt,
            system="You are an expert physics researcher. Write in Physical Review Letters style. Be rigorous, precise, and analytical.",
            task_type="report_writing",
            temperature=0.3,
        ):
            content += token
            token_count += 1
            if ws_manager and client_id:
                await ws_manager.send_stream_token(client_id, token)

        if ws_manager and client_id:
            await ws_manager.send_stream_token(client_id, "", done=True)

        registry = get_metrics()
        await registry.record("llm.stream_tokens", token_count, model=REASONING_MODEL)

        latex = self._markdown_to_latex(content, topic, papers)

        return {
            "title": topic,
            "content": content,
            "latex": latex,
            "references": ref_text,
            "word_count": len(content.split()),
        }

    @trace_agent("report_writer_rewrite")
    async def rewrite(
        self,
        topic: str,
        original_content: str,
        reviewer_comments: Dict,
        papers: List[Dict],
        ws_manager=None,
        client_id: str = None,
    ) -> Dict:
        """Second-pass rewrite driven by structured reviewer feedback."""
        weaknesses = reviewer_comments.get("weaknesses") or []
        suggestions = reviewer_comments.get("suggestions") or []

        feedback = "\n".join(f"- {w}" for w in weaknesses[:5]) or "None specified"
        suggestions_text = "\n".join(f"- {s}" for s in suggestions[:5]) or "None specified"
        ref_text = self._format_references(papers)

        prompt = f"""You are revising a research paper on: {topic}

REVIEWER FEEDBACK — address every point below:
Weaknesses:
{feedback}

Suggestions:
{suggestions_text}

ORIGINAL DRAFT (first 3000 words):
{original_content[:3000]}

Write an improved version that fully addresses the reviewer feedback.
Keep the same structure, but fix all identified weaknesses and apply suggestions.
Preserve or improve length and academic quality."""

        content = ""
        token_count = 0
        async for token in ollama_stream(
            prompt=prompt,
            system=(
                "You are an expert physics researcher revising a paper based on peer review. "
                "Fix every flagged issue precisely — do not introduce new ones."
            ),
            task_type="synthesis",
            temperature=0.2,
        ):
            content += token
            token_count += 1
            if ws_manager and client_id:
                await ws_manager.send_stream_token(client_id, token)

        if ws_manager and client_id:
            await ws_manager.send_stream_token(client_id, "", done=True)

        registry = get_metrics()
        await registry.record("llm.stream_tokens", token_count, model=REASONING_MODEL)

        return {
            "title": topic,
            "content": content,
            "latex": self._markdown_to_latex(content, topic, papers),
            "references": ref_text,
            "word_count": len(content.split()),
            "revision": True,
        }

    def _markdown_to_latex(self, content: str, title: str, papers: List[Dict]) -> str:
        """Convert markdown report to LaTeX."""
        latex = rf"""\documentclass{{article}}
\usepackage{{amsmath, amssymb, graphicx, hyperref, natbib}}
\title{{{title}}}
\author{{Generated by PhysicsResearch AI}}
\date{{\today}}
\begin{{document}}
\maketitle

{content}

\bibliographystyle{{plain}}
\begin{{thebibliography}}{{99}}
"""
        for i, p in enumerate(papers[:20]):
            authors = ", ".join(p.get("authors", ["Unknown"])[:3])
            latex += (
                f"\\bibitem{{ref{i+1}}} {authors}. "
                f"\\textit{{{p.get('title', '')}}}. "
                f"{p.get('venue', '')}, {p.get('year', '')}.\n"
            )

        latex += "\\end{thebibliography}\n\\end{document}"
        return latex
