from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RetrievalResult:
    index: int
    score: float


@dataclass
class HopfieldTrace:
    """Diagnostics of the associative update for a batch of queries."""

    state: np.ndarray  # [Q, d] converged unit-norm states
    iterations: np.ndarray  # [Q] updates applied before convergence
    energy: np.ndarray  # [Q] Hopfield energy at the converged state
    energy_query: np.ndarray  # [Q] Hopfield energy at the initial query state
    max_sim_query: np.ndarray  # [Q] max cosine between the query and any memory
    max_sim_state: np.ndarray  # [Q] max cosine between the converged state and any memory
    drift: np.ndarray  # [Q] 1 - cos(query, converged state)
    entropy: np.ndarray  # [Q] entropy (nats) of the softmax weights at the converged state


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / norms


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def logsumexp_rows(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1)
    return m + np.log(np.exp(x - m[:, None]).sum(axis=1))


def top_k_rows(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k in descending order. Returns (indices [Q, k], scores [Q, k])."""
    k = max(1, min(k, scores.shape[1]))
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    idx = np.take_along_axis(part, order, axis=1)
    return idx, np.take_along_axis(part_scores, order, axis=1)


class ModernHopfieldNetwork:
    """Continuous modern Hopfield network (Ramsauer et al., 2021) over unit-norm memories.

    One update is  s <- normalize(softmax(beta * M s)^T M).  Iterated to a fixed point this is
    softmax-weighted pseudo-relevance feedback in embedding space; as beta grows it becomes a
    hard nearest-neighbour step.  Final scores blend the converged state with the raw query:

        score_i = (1 - alpha) * cos(m_i, s*) + alpha * cos(m_i, q)

    so alpha = 1 is plain dense retrieval and alpha = 0 ranks purely by the attractor.
    """

    def __init__(
        self,
        beta: float = 8.0,
        max_iter: int = 20,
        tol: float = 1e-6,
        query_anchor_weight: float = 0.5,
    ) -> None:
        self.beta = float(beta)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.query_anchor_weight = float(query_anchor_weight)
        self.memories: np.ndarray | None = None

    # Backward-compatible aliases for the module-level helpers.
    _normalize_rows = staticmethod(normalize_rows)

    @staticmethod
    def _normalize_vector(vector: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vector)
        return vector if norm == 0.0 else vector / norm

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        return softmax_rows(logits[None, :])[0]

    def _check_fitted(self) -> np.ndarray:
        if self.memories is None:
            raise RuntimeError("The network must be fitted before retrieval")
        return self.memories

    def fit(self, memory_matrix: np.ndarray) -> None:
        if memory_matrix.ndim != 2:
            raise ValueError("memory_matrix must be 2D: [num_memories, embedding_dim]")
        if memory_matrix.shape[0] == 0:
            raise ValueError("memory_matrix cannot be empty")
        self.memories = normalize_rows(memory_matrix)

    # ------------------------------------------------------------------ energy
    def energy(self, states: np.ndarray) -> np.ndarray:
        """Hopfield energy of Ramsauer et al. (2021), eq. 3, with M = 1 for unit-norm memories.

            E(s) = -(1/beta) log sum_i exp(beta m_i . s) + 1/2 s.s + (1/beta) log N + 1/2

        For beta -> 0 the data term tends to -mean_i(m_i . s), which is what is returned.
        Lower energy means the state sits closer to stored patterns.
        """
        memories = self._check_fitted()
        states = np.atleast_2d(np.asarray(states, dtype=np.float32))
        sims = states @ memories.T
        self_term = 0.5 * np.sum(states * states, axis=1) + 0.5
        if self.beta <= 0.0:
            return -sims.mean(axis=1) + self_term
        n = memories.shape[0]
        return -logsumexp_rows(self.beta * sims) / self.beta + np.log(n) / self.beta + self_term

    # ------------------------------------------------------------------ dynamics
    def update(
        self,
        queries: np.ndarray,
        max_iter: int | None = None,
        batch_size: int = 256,
    ) -> HopfieldTrace:
        """Run the associative update from each query until convergence or max_iter."""
        memories = self._check_fitted()
        q = normalize_rows(np.atleast_2d(queries))
        max_iter = self.max_iter if max_iter is None else int(max_iter)
        n_q = q.shape[0]

        state = q.copy()
        iterations = np.zeros(n_q, dtype=np.int32)
        max_sim_query = np.empty(n_q, dtype=np.float32)
        max_sim_state = np.empty(n_q, dtype=np.float32)
        entropy = np.empty(n_q, dtype=np.float32)

        for start in range(0, n_q, batch_size):
            sl = slice(start, min(start + batch_size, n_q))
            s = q[sl].copy()
            max_sim_query[sl] = (s @ memories.T).max(axis=1)

            active = np.ones(s.shape[0], dtype=bool)
            iters = np.zeros(s.shape[0], dtype=np.int32)
            for _ in range(max_iter):
                idx = np.flatnonzero(active)
                if idx.size == 0:
                    break
                weights = softmax_rows(self.beta * (s[idx] @ memories.T))
                new = normalize_rows(weights @ memories)
                delta = np.linalg.norm(new - s[idx], axis=1)
                s[idx] = new
                iters[idx] += 1
                active[idx] = delta >= self.tol

            sims_state = s @ memories.T
            weights = softmax_rows(self.beta * sims_state)
            state[sl] = s
            iterations[sl] = iters
            max_sim_state[sl] = sims_state.max(axis=1)
            entropy[sl] = -(weights * np.log(weights + 1e-12)).sum(axis=1)

        return HopfieldTrace(
            state=state,
            iterations=iterations,
            energy=self.energy(state),
            energy_query=self.energy(q),
            max_sim_query=max_sim_query,
            max_sim_state=max_sim_state,
            drift=(1.0 - np.sum(q * state, axis=1)).astype(np.float32),
            entropy=entropy,
        )

    # ------------------------------------------------------------------ scoring
    def retrieve_batch(
        self,
        queries: np.ndarray,
        top_k: int = 10,
        anchor_weights: list[float] | None = None,
        trace: HopfieldTrace | None = None,
        batch_size: int = 256,
    ) -> tuple[dict[float, tuple[np.ndarray, np.ndarray]], HopfieldTrace]:
        """Top-k for a batch of queries at one or more anchor weights (alpha).

        The expensive fixed-point iteration is shared across all alphas.  Returns
        ({alpha: (indices [Q, k], scores [Q, k])}, trace).
        """
        memories = self._check_fitted()
        q = normalize_rows(np.atleast_2d(queries))
        if anchor_weights is None:
            anchor_weights = [getattr(self, "query_anchor_weight", 0.35)]
        anchor_weights = [float(min(max(a, 0.0), 1.0)) for a in anchor_weights]
        if trace is None:
            trace = self.update(q, batch_size=batch_size)

        n_q = q.shape[0]
        k = max(1, min(top_k, memories.shape[0]))
        out = {
            a: (np.empty((n_q, k), dtype=np.int64), np.empty((n_q, k), dtype=np.float32))
            for a in anchor_weights
        }
        for start in range(0, n_q, batch_size):
            sl = slice(start, min(start + batch_size, n_q))
            sims_state = trace.state[sl] @ memories.T
            sims_query = q[sl] @ memories.T
            for a in anchor_weights:
                scores = (1.0 - a) * sims_state + a * sims_query
                idx, sc = top_k_rows(scores, k)
                out[a][0][sl] = idx
                out[a][1][sl] = sc
        return out, trace

    def retrieve(self, query_vector: np.ndarray, top_k: int = 5) -> list[RetrievalResult]:
        self._check_fitted()
        if query_vector.ndim != 1:
            raise ValueError("query_vector must be 1D")
        anchor = float(min(max(getattr(self, "query_anchor_weight", 0.35), 0.0), 1.0))
        results, _ = self.retrieve_batch(query_vector[None, :], top_k=top_k, anchor_weights=[anchor])
        idx, sc = results[anchor]
        return [RetrievalResult(index=int(i), score=float(s)) for i, s in zip(idx[0], sc[0])]
