from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RetrievalResult:
    index: int
    score: float


class ModernHopfieldNetwork:
    def __init__(
        self,
        beta: float = 8.0,
        max_iter: int = 20,
        tol: float = 1e-6,
        query_anchor_weight: float = 0.5,
    ) -> None:
        self.beta = beta
        self.max_iter = max_iter
        self.tol = tol
        self.query_anchor_weight = query_anchor_weight
        self.memories: np.ndarray | None = None

    @staticmethod
    def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return matrix / norms

    @staticmethod
    def _normalize_vector(vector: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vector)
        return vector if norm == 0.0 else vector / norm

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exps = np.exp(shifted)
        denom = np.sum(exps)
        if denom == 0.0:
            return np.ones_like(logits) / logits.shape[0]
        return exps / denom

    def fit(self, memory_matrix: np.ndarray) -> None:
        if memory_matrix.ndim != 2:
            raise ValueError("memory_matrix must be 2D: [num_memories, embedding_dim]")
        if memory_matrix.shape[0] == 0:
            raise ValueError("memory_matrix cannot be empty")

        self.memories = self._normalize_rows(memory_matrix)

    def retrieve(self, query_vector: np.ndarray, top_k: int = 5) -> list[RetrievalResult]:
        if self.memories is None:
            raise RuntimeError("The network must be fitted before retrieval")
        if query_vector.ndim != 1:
            raise ValueError("query_vector must be 1D")

        query_state = self._normalize_vector(query_vector)
        state = query_state

        for _ in range(self.max_iter):
            logits = self.beta * (self.memories @ state)
            weights = self._softmax(logits)
            new_state = weights @ self.memories
            new_state = self._normalize_vector(new_state)

            if np.linalg.norm(new_state - state) < self.tol:
                state = new_state
                break
            state = new_state

        hopfield_scores = self.memories @ state
        query_scores = self.memories @ query_state

        # Blend converged associative state with direct query similarity.
        anchor_weight = float(getattr(self, "query_anchor_weight", 0.35))
        anchor_weight = min(max(anchor_weight, 0.0), 1.0)
        scores = (1.0 - anchor_weight) * hopfield_scores + anchor_weight * query_scores
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [
            RetrievalResult(index=int(idx), score=float(scores[idx]))
            for idx in top_indices
        ]
