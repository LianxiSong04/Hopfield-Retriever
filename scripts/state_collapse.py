"""Direct order parameters for the beta phase transition of the Hopfield dynamics.

The retrieval sweep shows that ranking by the attractor alone (alpha = 0) fails below a critical
beta.  This script measures why, without using relevance labels.  For every cached corpus-encoder
pair and every beta on a quarter-octave grid it runs the update from a sample of test queries and
records

  collapse        mean pairwise cosine between the converged states of distinct queries
                  (1 means every query reached the same state)
  self_recall     fraction of queries whose converged state has the same nearest memory as the
                  query itself (the attractor kept the query's nearest neighbour)
  cos_to_mean     mean cosine between converged states and the normalised corpus mean
  mean_iterations / frac_converged / mean_drift

together with two beta-independent reference values: the mean pairwise cosine of the raw queries
and of the queries' nearest memories.

Writes results/state_collapse.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hopfield_rag.encode_cache import model_slug
from hopfield_rag.hopfield import ModernHopfieldNetwork


def mean_offdiag_cosine(vectors: np.ndarray) -> float:
    gram = vectors @ vectors.T
    n = gram.shape[0]
    return float((gram.sum() - np.trace(gram)) / (n * (n - 1)))


def nearest_memory(vectors: np.ndarray, memories: np.ndarray, batch: int = 256) -> np.ndarray:
    out = np.empty(vectors.shape[0], dtype=np.int64)
    for start in range(0, vectors.shape[0], batch):
        out[start : start + batch] = (vectors[start : start + batch] @ memories.T).argmax(axis=1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--max-queries", type=int, default=200)
    parser.add_argument("--beta-min", type=float, default=2.0)
    parser.add_argument("--beta-max", type=float, default=256.0)
    parser.add_argument("--steps-per-octave", type=int, default=4)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    summary = pd.read_csv(results_dir / "beir_summary.csv")
    n_steps = int(round(np.log2(args.beta_max / args.beta_min) * args.steps_per_octave)) + 1
    betas = args.beta_min * 2.0 ** (np.arange(n_steps) / args.steps_per_octave)

    rows: list[dict] = []
    for (dataset, model), sub in summary.groupby(["dataset", "model"], sort=False):
        slug = sub["slug"].dropna().iloc[0] if "slug" in sub and sub["slug"].notna().any() else model_slug(model)
        corpus_path = Path(args.cache_dir) / f"{dataset}__{slug}__corpus.npy"
        query_path = Path(args.cache_dir) / f"{dataset}__{slug}__queries-test.npy"
        if not corpus_path.exists() or not query_path.exists():
            print(f"skip {dataset} / {model}: embeddings not cached", flush=True)
            continue
        memories = np.load(corpus_path)
        queries = np.load(query_path)
        rng = np.random.default_rng(args.seed)
        if queries.shape[0] > args.max_queries:
            queries = queries[rng.choice(queries.shape[0], size=args.max_queries, replace=False)]

        corpus_mean = memories.mean(axis=0)
        corpus_mean /= np.linalg.norm(corpus_mean)
        nn_query = nearest_memory(queries, memories)
        collapse_queries = mean_offdiag_cosine(queries)
        collapse_nn = mean_offdiag_cosine(memories[nn_query])

        t0 = time.time()
        for beta in betas:
            net = ModernHopfieldNetwork(beta=float(beta), max_iter=args.max_iter, tol=args.tol)
            net.fit(memories)
            trace = net.update(queries)
            nn_state = nearest_memory(trace.state, memories)
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "beta": float(beta),
                    "n_queries": int(queries.shape[0]),
                    "n_docs": int(memories.shape[0]),
                    "collapse": mean_offdiag_cosine(trace.state),
                    "self_recall": float((nn_state == nn_query).mean()),
                    "cos_to_mean": float((trace.state @ corpus_mean).mean()),
                    "mean_iterations": float(trace.iterations.mean()),
                    "frac_converged": float((trace.iterations < args.max_iter).mean()),
                    "mean_drift": float(trace.drift.mean()),
                    "collapse_queries": collapse_queries,
                    "collapse_nn": collapse_nn,
                }
            )
        pd.DataFrame(rows).to_csv(results_dir / "state_collapse.csv", index=False)
        last = pd.DataFrame(rows[-len(betas):])
        crossing = last[last["self_recall"] >= 0.5]["beta"].min()
        print(
            f"{dataset:<10} {model.split('/')[-1]:<18} {time.time() - t0:5.0f}s  collapse {last['collapse'].iloc[0]:.3f} -> "
            f"{last['collapse'].iloc[-1]:.3f} (nn ref {collapse_nn:.3f})  self_recall {last['self_recall'].iloc[0]:.2f} -> "
            f"{last['self_recall'].iloc[-1]:.2f}  first beta with self_recall >= 0.5: {crossing:.1f}",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(results_dir / "state_collapse.csv", index=False)


if __name__ == "__main__":
    main()
