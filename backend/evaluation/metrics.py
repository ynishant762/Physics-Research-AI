"""Individual evaluation metrics for research pipeline outputs.

All functions are pure (no I/O, no LLM calls) — they compute deterministically
from the data structures produced by the pipeline.
"""

import re
from typing import Dict, List, Any


def retrieval_precision_recall(topic: str, papers: List[Dict]) -> Dict:
    """
    Keyword-overlap precision/recall between the topic query and retrieved papers.

    Precision: proportion of retrieved papers containing ≥1 topic keyword.
    Recall proxy: fraction of topic keywords found in any retrieved paper.
      (True recall requires a gold set; this proxy measures topic coverage.)
    F1: harmonic mean of the two.
    """
    if not papers:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                "relevant_count": 0, "total_papers": 0}

    stop = {"the", "and", "for", "with", "from", "that", "this", "are",
            "was", "have", "been", "their", "they", "into", "about"}
    topic_words = {
        w.lower().strip(".,;:()[]\"'")
        for w in topic.split()
        if len(w) > 3 and w.lower() not in stop
    }

    relevant = 0
    for p in papers:
        text = (p.get("title", "") + " " + p.get("abstract", "")).lower()
        if topic_words and any(kw in text for kw in topic_words):
            relevant += 1

    precision = relevant / len(papers)

    all_text = " ".join(
        p.get("title", "") + " " + p.get("abstract", "")
        for p in papers
    ).lower()
    covered = sum(1 for kw in topic_words if kw in all_text)
    recall = covered / len(topic_words) if topic_words else 1.0

    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "relevant_count": relevant,
        "total_papers": len(papers),
    }


def citation_quality_score(content: str, papers: List[Dict]) -> Dict:
    """
    Score in-text citation quality on a 0–10 scale.

    Components:
    - Citation presence: does the content contain inline citations?
    - Year coverage: fraction of retrieved-paper years that appear in citations.
    - Citation density: citations per 100 words (good target: 0.5–2.0).
    """
    word_count = len(content.split())
    if word_count == 0:
        return {"score": 0.0, "citation_count": 0, "matched_years": 0,
                "density_per_100": 0.0, "word_count": 0}

    # Detect author-year citations: [Smith, 2023] or [Smith et al., 2023]
    year_cites = re.findall(r'\[[^\]]{2,60},\s*\d{4}[^\]]*\]', content)
    # Detect numbered citations: [1], [2,3], [1-5]
    num_cites = re.findall(r'\[\d+(?:[,\-]\d+)*\]', content)
    citation_count = len(year_cites) + len(num_cites)

    # Year coverage
    paper_years = {str(p.get("year", "")) for p in papers if p.get("year")}
    cited_years = set(re.findall(r'\b(19|20)\d{2}\b', content))
    matched = len(paper_years & cited_years)
    year_coverage = matched / max(len(paper_years), 1)

    # Density score: target ~1 citation per 100 words, penalise 0 or >5
    density = citation_count / (word_count / 100)
    density_score = min(density / 1.5, 1.0)  # saturates at 1.5 cites/100w

    # Presence score: 0 citations → 0; any citations → scale by word_count
    presence_score = min(citation_count / max(word_count / 150, 1), 1.0)

    score = (presence_score * 0.4 + year_coverage * 0.4 + density_score * 0.2) * 10

    return {
        "score": round(min(score, 10.0), 2),
        "citation_count": citation_count,
        "matched_years": matched,
        "density_per_100": round(density, 2),
        "word_count": word_count,
    }


def hallucination_risk_score(content: str, papers: List[Dict]) -> Dict:
    """
    Words-per-source ratio as a hallucination risk proxy.

    The more words an LLM generates per grounding source, the more likely it
    is to fabricate details. Calibrated on observed behaviour of 7B–14B models.

    Risk scale (0–10):
        wpp ≤ 100  → 0–2   (well-grounded)
        100–300    → 2–5   (moderate)
        300–500    → 5–7   (elevated)
        > 500      → 7–10  (high)
    """
    word_count = len(content.split())
    paper_count = len(papers)

    if paper_count == 0:
        return {"risk_score": 10.0, "words_per_paper": None,
                "word_count": word_count, "paper_count": 0}

    wpp = word_count / paper_count

    if wpp <= 100:
        risk = wpp / 100 * 2
    elif wpp <= 300:
        risk = 2 + (wpp - 100) / 200 * 3
    elif wpp <= 500:
        risk = 5 + (wpp - 300) / 200 * 2
    else:
        risk = 7 + min((wpp - 500) / 500 * 3, 3.0)

    return {
        "risk_score": round(min(risk, 10.0), 2),
        "words_per_paper": round(wpp, 1),
        "word_count": word_count,
        "paper_count": paper_count,
    }


def contradiction_detection_rate(papers: List[Dict], contradictions: List[Dict]) -> Dict:
    """
    Measures how thoroughly the contradiction-check step covered the paper set.

    The ContradictionAgent checks at most 8 papers (the first 8 after filtering).
    Coverage = min(8, N) / N. The metric also reports the raw contradiction count.
    """
    total = len(papers)
    if total < 2:
        return {
            "coverage": 1.0, "papers_checked": total,
            "total_papers": total, "contradictions_found": len(contradictions),
            "contradiction_rate": 0.0,
        }

    checked = min(total, 8)
    coverage = checked / total
    rate = len(contradictions) / max(checked * (checked - 1) / 2, 1)

    return {
        "coverage": round(coverage, 3),
        "papers_checked": checked,
        "total_papers": total,
        "contradictions_found": len(contradictions),
        "contradiction_rate": round(rate, 4),
    }


def gap_discovery_coverage(gaps: List[Dict], knowledge: Dict) -> Dict:
    """
    Fraction of extracted concepts/methods that appear in discovered gap descriptions.

    A gap that mentions a concept shows the gap-discovery agent actually used
    the extracted knowledge. Low coverage means gaps are generic/hallucinated.
    """
    k = knowledge or {}
    concepts = k.get("concepts") or []
    methods = k.get("methods") or []
    all_terms = list(concepts) + list(methods)

    if not all_terms:
        return {
            "gap_count": len(gaps),
            "concept_count": 0,
            "concepts_in_gaps": 0,
            "coverage": 1.0 if gaps else 0.0,
        }

    gap_text = " ".join(
        (g.get("gap", "") + " " + g.get("description", "")).lower()
        for g in gaps
    )
    covered = sum(1 for t in all_terms if t.lower() in gap_text)
    coverage = covered / len(all_terms)

    return {
        "gap_count": len(gaps),
        "concept_count": len(all_terms),
        "concepts_in_gaps": covered,
        "coverage": round(coverage, 3),
    }
