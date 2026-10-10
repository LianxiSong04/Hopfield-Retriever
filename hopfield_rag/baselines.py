from __future__ import annotations

import numpy as np

from .hopfield import normalize_rows, top_k_rows


def dense_retrieve(queries: np.ndarray, memories: np.ndarray, top_k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Plain cosine nearest neighbours. Equivalent to the Hopfield scorer at alpha = 1."""
    q = normalize_rows(np.atleast_2d(queries))
    m = normalize_rows(memories)
    return top_k_rows(q @ m.T, top_k)


def rocchio_prf(
    queries: np.ndarray,
    memories: np.ndarray,
    top_k: int = 10,
    feedback_depth: int = 3,
    feedback_weight: float = 0.5,
    query_weight: float = 1.0,
    rounds: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Vector pseudo-relevance feedback (Rocchio) in embedding space.

        q' = normalize(query_weight * q + feedback_weight * mean(top-m docs by cosine to q))

    repeated `rounds` times, then rank by cosine to q'.  This is the hard-top-m analogue of
    the Hopfield update, whose weights are a softmax over all memories instead.
    """
    q = normalize_rows(np.atleast_2d(queries))
    m = normalize_rows(memories)
    state = q
    for _ in range(max(1, rounds)):
        idx, _ = top_k_rows(state @ m.T, feedback_depth)
        centroid = m[idx].mean(axis=1)
        state = normalize_rows(query_weight * q + feedback_weight * centroid)
    return top_k_rows(state @ m.T, top_k)


class BM25Retriever:
    """Lexical baseline on top of bm25s (Lucene-style BM25 with Snowball stemming)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, stem: bool = True, stopwords: str = "en") -> None:
        import bm25s

        self._bm25s = bm25s
        self._stemmer = None
        if stem:
            import Stemmer

            self._stemmer = Stemmer.Stemmer("english")
        self._stopwords = stopwords
        self._retriever = bm25s.BM25(k1=k1, b=b)
        self._n_docs = 0

    def fit(self, texts: list[str]) -> None:
        tokens = self._bm25s.tokenize(texts, stopwords=self._stopwords, stemmer=self._stemmer, show_progress=False)
        self._retriever.index(tokens, show_progress=False)
        self._n_docs = len(texts)

    def search(self, queries: list[str], top_k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        k = max(1, min(top_k, self._n_docs))
        tokens = self._bm25s.tokenize(queries, stopwords=self._stopwords, stemmer=self._stemmer, show_progress=False)
        docs, scores = self._retriever.retrieve(tokens, k=k, show_progress=False)
        return np.asarray(docs, dtype=np.int64), np.asarray(scores, dtype=np.float32)
