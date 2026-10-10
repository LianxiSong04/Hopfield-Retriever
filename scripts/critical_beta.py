"""Relate the observed critical beta of the Hopfield dynamics to the geometry of the embeddings.

For unit-norm memories the separation of pattern i in Ramsauer et al. (2021) is
Delta_i = 1 - max_{j != i} cos(m_i, m_j), so a corpus whose documents have near neighbours at
high cosine needs a larger beta before individual patterns become attractors.  This script
measures the nearest-neighbour cosine distribution of each cached corpus and compares it with
two observed transition points from the sweep: the beta at which nDCG@10 at alpha = 0 reaches
half of its maximum (log-interpolated) and the beta at which the mean iteration count peaks.

Writes results/critical_beta.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hopfield_rag.encode_cache import model_slug


def nn_cosine_stats(vectors: np.ndarray, sample: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = vectors.shape[0]
    idx = rng.choice(n, size=min(sample, n), replace=False)
    sims = vectors[idx] @ vectors.T
    sims[np.arange(idx.size), idx] = -np.inf
    nn = sims.max(axis=1)
    sims[np.arange(idx.size), idx] = np.nan
    return {
        "nn_cos_mean": float(nn.mean()),
        "nn_cos_median": float(np.median(nn)),
        "pairwise_cos_mean": float(np.nanmean(sims)),
        "delta_mean": float(1.0 - nn.mean()),
    }


def half_max_beta(betas: np.ndarray, values: np.ndarray) -> float:
    """Smallest beta at which `values` reaches half its maximum, interpolated in log2(beta)."""
    target = 0.5 * values.max()
    for i in range(1, len(betas)):
        if values[i] >= target > values[i - 1]:
            x0, x1 = np.log2(betas[i - 1]), np.log2(betas[i])
            t = (target - values[i - 1]) / (values[i] - values[i - 1])
            return float(2 ** (x0 + t * (x1 - x0)))
    return float(betas[int(np.argmax(values >= target))])


def ramsauer_bound(delta: float, n: int, beta0: float = 10.0) -> float:
    """Fixed point of beta = (2 / delta) * log(2 N (N - 1) beta), the storage condition of
    Ramsauer et al. (2021, Theorem 3) with M = 1 for unit-norm patterns."""
    beta = beta0
    for _ in range(50):
        beta = (2.0 / delta) * np.log(2.0 * n * (n - 1) * beta)
    return float(beta)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--sample", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    summary = pd.read_csv(results_dir / "beir_summary.csv")
    rows = []
    for (dataset, model), sub in summary.groupby(["dataset", "model"], sort=False):
        mhn = sub[(sub["method"] == "mhn") & (sub["alpha"] == 0.0)].sort_values("beta")
        if mhn.empty:
            continue
        slug = sub["slug"].dropna().iloc[0] if "slug" in sub and sub["slug"].notna().any() else model_slug(model)
        cache = Path(args.cache_dir) / f"{dataset}__{slug}__corpus.npy"
        if not cache.exists():
            print(f"skip {dataset}/{model}: no cached corpus at {cache}")
            continue
        vectors = np.load(cache)
        stats = nn_cosine_stats(vectors, args.sample, args.seed)
        betas = mhn["beta"].to_numpy(dtype=float)
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "n_docs": int(vectors.shape[0]),
                "dim": int(vectors.shape[1]),
                **stats,
                "beta_half_max": half_max_beta(betas, mhn["ndcg@10"].to_numpy(dtype=float)),
                "beta_iter_peak": float(betas[int(np.argmax(mhn["mean_iterations"].to_numpy()))]),
                "beta_ramsauer_bound": ramsauer_bound(stats["delta_mean"], int(vectors.shape[0])),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "critical_beta.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(df.to_string(index=False))
    if len(df) >= 3:
        r = np.corrcoef(np.log(1.0 / df["delta_mean"]), np.log(df["beta_half_max"]))[0, 1]
        print(f"\nPearson r between log(1/delta) and log(beta at half max): {r:.3f}")


if __name__ == "__main__":
    main()
