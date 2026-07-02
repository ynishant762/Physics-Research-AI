"""BM25Okapi — in-process sparse retrieval scorer (no external dependencies)."""

import math
import re
from typing import Dict, List

_K1 = 1.5
_B = 0.75

_STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "this", "that", "these",
    "those", "it", "its", "we", "our", "they", "their", "not", "no",
    "so", "if", "then", "than", "such", "also", "into", "over", "after",
}


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]


class BM25Scorer:
    """
    BM25Okapi scorer built from an in-memory corpus.

    Formula:
        score(D, Q) = Σ IDF(qi) * (f(qi, D) * (k1 + 1)) /
                      (f(qi, D) + k1 * (1 - b + b * |D| / avgdl))

    k1=1.5, b=0.75 are standard values; b=0.75 provides moderate length normalisation.
    """

    def __init__(self, corpus: List[str]):
        self._tokenized: List[List[str]] = [_tokenize(doc) for doc in corpus]
        self._n = len(self._tokenized)
        self._avgdl = (
            sum(len(d) for d in self._tokenized) / self._n if self._n else 1.0
        )
        self._df: Dict[str, int] = {}
        for tokens in self._tokenized:
            for t in set(tokens):
                self._df[t] = self._df.get(t, 0) + 1

    def scores(self, query: str) -> List[float]:
        """Return a BM25 score for each corpus document (same order as constructor corpus)."""
        if self._n == 0:
            return []
        q_tokens = _tokenize(query)
        result: List[float] = []
        for tokens in self._tokenized:
            tf_map: Dict[str, int] = {}
            for t in tokens:
                tf_map[t] = tf_map.get(t, 0) + 1
            dl = len(tokens)
            score = 0.0
            for t in q_tokens:
                df = self._df.get(t, 0)
                if df == 0:
                    continue
                idf = math.log((self._n - df + 0.5) / (df + 0.5) + 1.0)
                tf = tf_map.get(t, 0)
                score += idf * (tf * (_K1 + 1)) / (
                    tf + _K1 * (1.0 - _B + _B * dl / self._avgdl)
                )
            result.append(score)
        return result

    def top_k(self, query: str, k: int = 20) -> List[int]:
        """Return indices of top-k scoring documents, descending."""
        raw = self.scores(query)
        return sorted(range(len(raw)), key=lambda i: raw[i], reverse=True)[:k]
