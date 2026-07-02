# LLM Reduction Plan — PhysicsResearch AI

_Phase 4 implementation — 2026-06-24_

---

## Summary

A literature review currently makes **11–14 LLM calls**.
After Phase 4 changes, a typical run makes **3–7 calls** — a 40–60% reduction.

| Agent | Before | After | Savings |
|-------|--------|-------|---------|
| KnowledgeExtractorAgent | 10 calls (1 per paper) | 2–6 calls (skip tiny abstracts) | 40–80% |
| ContradictionAgent | 1 call (all 8 papers) | 0–1 calls (skip when no topic overlap) | 0–100% |
| GapDiscoveryAgent | 1 call always | 0–1 calls (skip when graph has ≥5 gaps) | 0–100% |
| `run_data_analysis` interpreter | 1 call always | **0 calls** (deterministic template) | 100% |
| ReportWriterAgent | 1 call (streaming) | 1 call (unchanged — this is core value) | 0% |
| HypothesisAgent | 1 call | 1 call (unchanged — requires creativity) | 0% |
| RetrievalReasoningAgent | 1 call | 1 call (unchanged — synthesis needs LLM) | 0% |
| director._simulate_peer_review | 1 call | 1 call (unchanged — qualitative judgment) | 0% |

**Total per literature review: 16 → 7–10 calls**

---

## Audit: Every LLM Call in the Codebase

### 1. `agents/knowledge_extractor.py` — `extract_from_paper()`

**Current approach:** One `ollama_chat(PRIMARY_MODEL)` call per paper. Up to 10 papers →
up to 10 calls with semaphore(3). Prompt includes title + abstract + optional full_text excerpt.

**Problem:** Papers with tiny abstracts (< 60 words) give the LLM almost nothing to extract.
The model returns the same 3–4 obvious words the title already contains, at a cost of 5–30s.

**Proposed approach:** Gate the LLM call on abstract richness.

- `abstract_words < 60` → use `_lightweight_extract()`: regex/keyword scan on title + abstract
  → extract concepts from title nouns, methods from physics keyword list, key findings from
  result-indicating sentences. Zero LLM cost.
- `abstract_words ≥ 60` → call LLM as before.

**Expected latency savings:** 3–8 calls eliminated per review.
At 5–30s per call → **15–240s saved**.

**Expected cost savings:** 30–80% of knowledge extraction LLM budget.

**Tradeoff:** Lightweight extraction is less comprehensive for short abstracts. Acceptable because
short abstracts typically come from preprints, conference papers, and search snippets where the
abstract itself is the "full text" — the LLM has no extra signal to work with anyway.

---

### 2. `agents/contradiction.py` — `check()`

**Current approach:** Sends all 8 paper summaries to `REASONING_MODEL` (DeepSeek-R1:14b) in one
call. The model must evaluate C(8,2) = 28 implicit paper pairs, most of which are completely
unrelated topics. Irrelevant pairs waste context window and slow down the reasoning model.

**Problem:** A paper on "quantum entanglement" and a paper on "superconductor critical temperature"
cannot contradict each other. Including both in the prompt makes the model pad its response
with "no contradiction" commentary that costs tokens and time.

**Proposed approach:** Jaccard pre-filter on abstract keywords.

1. For each pair (i, j), compute Jaccard similarity on significant words (> 3 chars, non-stop).
2. Keep pairs where `0.05 ≤ similarity ≤ 0.80`:
   - `< 0.05` = completely different topics → no contradiction possible → skip
   - `> 0.80` = near-identical abstracts → same study repackaged → no contradiction
3. If no candidate pairs remain → return `[]` immediately (zero LLM calls).
4. Reduce paper list to only papers that appear in at least one candidate pair.
5. Send only the reduced paper set to the LLM.

**Expected latency savings:** On a diverse paper set (typical), 3–5 of 8 papers will be filtered.
The reduced prompt is 30–60% shorter → **10–40% faster** REASONING_MODEL call.
On a highly diverse set (different sub-fields), all pairs are filtered → **100% savings** (0 calls).

**Expected cost savings:** 30–100% of contradiction LLM budget depending on topic diversity.

**Tradeoff:** Jaccard misses semantic similarity (e.g., "velocity" vs "speed"). False negatives
are acceptable — the ReportWriterAgent will still surface genuine contradictions in its synthesis.

---

### 3. `agents/gap_discovery.py` — `find_gaps()`

**Current approach:** Always calls `ollama_chat(PRIMARY_MODEL)` regardless of how many graph gaps
were already found. The Neo4j query can return up to 20 under-explored concepts, which is
already excellent gap data.

**Problem:** When Neo4j returns ≥ 5 well-defined gaps (concepts with < 3 papers), calling the
LLM to "identify gaps" based on the same paper abstracts is redundant — the graph data is
structurally superior (it's derived from the full indexed corpus, not just 8 abstracts).

**Additional problem:** `find_gaps()` is called from `run_hypothesis_generation()` with an
empty `papers=[]` list. The LLM prompt then contains zero paper summaries, making it a
completely uninformed "identify gaps in {topic}" call — i.e., hallucination with no grounding.

**Proposed approach:**

- If `len(graph_gaps) >= 5`: convert all graph gaps to the standard dict format and return
  immediately. Zero LLM calls. The graph data is already ranked by paper_count (ascending),
  meaning the lowest-coverage concepts come first — this is exactly what we want.
- If `len(graph_gaps) < 5` AND `len(papers) > 0`: call LLM as before, using papers as grounding.
- If `len(graph_gaps) < 5` AND `len(papers) == 0`: return graph gaps as-is (don't hallucinate).

**Expected latency savings:** After the graph is populated (> 50 papers indexed), this case
triggers almost every run → **5–30s saved** per research run.

**Expected cost savings:** 100% of gap discovery LLM budget in mature graph state.

**Tradeoff:** LLM gaps can surface non-obvious "conceptual" gaps that the graph doesn't know
about (e.g., "no one has combined X and Y"). The graph only knows about concepts explicitly
extracted and indexed. Acceptable tradeoff — the hypothesis agent still generates novel
combinations from the graph gaps.

---

### 4. `agents/director.py` — `run_data_analysis()` LLM interpretation

**Current approach:** After `StatisticalAnalysisAgent.analyze()` returns a structured dict with
means, stds, correlations, and test p-values, the director makes a free-form `ollama_chat()` call
asking the LLM to "interpret" data it has already seen. The prompt is:

```
Research context: {context}
Statistical results: {json.dumps(results)[:2000]}

Provide a scientific interpretation covering:
1. What the data shows
2. Statistical significance
3. Relation to existing literature
4. Potential implications
```

**Problem:** Items 1 and 2 are fully deterministic from the stats dict — the mean, std, and p-value
already encode "what the data shows" and "statistical significance". The LLM adds no information for
these; it only rephrases numbers already in the dict, at a cost of 5–30s.

Items 3 and 4 ("relation to literature" and "implications") cannot be answered without actual
literature context — which the data analysis flow does NOT provide. The LLM hallucinates generic
physics platitudes with no grounding.

**Proposed approach:** Replace with `_format_stats_interpretation()` — a pure Python function
that reads the stats dict and generates a structured markdown report:
- Each variable: mean ± std, range, N
- Correlations: r-value, p-value, significance statement
- Normality: W-statistic, p-value, normality conclusion
- Context field rendered as-is

**Expected latency savings:** 5–30s per data analysis run. **100% of this LLM call eliminated.**

**Expected cost savings:** 100%.

**Tradeoff:** The deterministic formatter produces precise but terse output. It will not say
"these results are consistent with Bardeen-Cooper-Schrieffer theory." Users who need deeper
interpretation should use the `literature_review` or `write_paper` actions, which include
the RetrievalReasoningAgent with actual paper context.

---

### 5. `agents/report_writer.py` — `write_literature_review()` and `write_full_paper()`

**Current approach:** One streaming `ollama_stream(REASONING_MODEL)` call.

**Decision: Keep as-is.** This is the core deliverable of the system. The LLM call here
cannot be replaced by deterministic code — it synthesizes across papers, identifies themes,
and generates coherent prose. Reducing this call would degrade the product.

**Future optimization (Phase 7):** Cache the report output keyed by
`hash(topic + sorted(paper_ids))`. On repeat query for same topic+papers, return cached report.

---

### 6. `agents/hypothesis.py` — `generate()`

**Decision: Keep as-is.** Hypothesis generation requires creativity and abductive reasoning
that cannot be replicated by heuristics. This is one of the highest-value LLM uses in the
system.

---

### 7. `agents/retrieval_reasoning.py` — `retrieve_and_reason()`

**Decision: Keep as-is.** The synthesis step requires understanding of cross-paper evidence
and cannot be done deterministically. However, Phase 7 will cache this by query hash.

---

### 8. `agents/director.py` — `_simulate_peer_review()`

**Decision: Keep as-is — but gate it.**

Currently called unconditionally during paper writing. Should only be called when
`word_count > 500`. For short/failed reports, skip it. This is a Phase 10 change.

---

### 9. `agents/reviewer.py` — `_llm_review()`

**Current approach:** Called when `word_count >= 200`.

**Optimization (Phase 10):** Increase threshold to 500 words. Below 500 words the structural
checks (which are deterministic) already catch all the obvious problems (no introduction,
no citations, too short). The LLM review adds nothing for short reports.

---

## Implementation Checklist

- [x] `knowledge_extractor.py` — lightweight extraction for short abstracts
- [x] `contradiction.py` — Jaccard pre-filter before LLM
- [x] `gap_discovery.py` — graph-first, LLM only as fallback
- [x] `director.py` — deterministic stats interpreter
- [ ] `report_writer.py` — add result caching (Phase 7)
- [ ] `reviewer.py` — raise LLM threshold to 500 words (Phase 10)
- [ ] `director._simulate_peer_review` — gate on word count (Phase 10)
