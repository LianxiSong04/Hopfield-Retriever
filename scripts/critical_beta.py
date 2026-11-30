"""Relate the critical beta of the Hopfield dynamics to the geometry of the embeddings.

For unit-norm memories the separation of pattern i in Ramsauer et al. (2021) is
Delta_i = 1 - max_{j != i} cos(m_i, m_j), so a corpus whose documents have near neighbours at
high cosine needs a larger beta before individual patterns become attractors.  This script
measures the nearest-neighbour cosine distribution of each cached corpus and compares the mean
separation Delta with three observed transition points:

  beta_collapse      beta at which the mean pairwise cosine between converged states falls halfway
                     from its low-beta to its high-beta value: the single global attractor gives
                     way to local ones (label-free, from scripts/state_collapse.py).  This is the
                     critical beta, beta_c, used in the paper.
  beta_self_recall   beta at which half of the queries converge to a state whose nearest memory
                     is the query's own nearest memory: attractors have become single documents
                     (label-free, same source; stricter, so it comes later)
  beta_half_max      beta at which nDCG@10 at alpha = 0 reaches half its maximum (from the sweep)

All crossings are interpolated in log2(beta).  beta_c * Delta is compared with the threshold for
N equidistant unit-norm patterns (Koulischer et al., 2023).  Writes results/critical_beta.csv.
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


def crossing(betas: np.ndarray, values: np.ndarray, target: float, rising: bool) -> float:
    """First beta at which `values` crosses `target`, interpolated in log2(beta)."""
    v = values if rising else -values
    t = target if rising else -target
    if v[0] >= t:
        return float(betas[0])
    for i in range(1, len(betas)):
        if v[i] >= t > v[i - 1]:
            x0, x1 = np.log2(betas[i - 1]), np.log2(betas[i])
            frac = (t - v[i - 1]) / (v[i] - v[i - 1])
            return float(2 ** (x0 + frac * (x1 - x0)))
    return float("nan")


def ramsauer_bound(delta: float, n: int) -> float:
    """Beta above which the one-update retrieval error bound of Ramsauer et al. (2021, Theorem 5,
    Eq. 8) is below one for unit-norm patterns, ignoring its slack term:

        ||f(x_i) - x_i|| <= 2 (N - 1) exp(-beta * Delta_i) < 1   <=>   beta > log(2 (N - 1)) / Delta_i
    """
    return float(np.log(2.0 * (n - 1)) / delta)


def equidistant_threshold(n: float) -> float:
    """Critical beta * Delta for N equidistant unit-norm patterns (Koulischer et al., 2023, Eq. 8).

    With p the softmax weight of one pattern and the rest shared equally, a pattern-specific fixed
    point satisfies (N - 1) p / (1 - p) = exp(beta Delta (N p - 1) / (N - 1)).  It first exists at
    the tangency beta Delta = ((N - 1) / N) / (p_c (1 - p_c)), where p_c is the non-uniform root of

        1 = p (1 + (N - 1) exp[(1 - N p) / (N p (1 - p))]).
    """

    def g(p: float) -> float:
        return p * (1.0 + (n - 1.0) * np.exp((1.0 - n * p) / (n * p * (1.0 - p)))) - 1.0

    lo, hi = 1.0 / n + (1.0 - 1.0 / n) * 1e-3, 1.0 - 1e-12
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0:
            lo = mid
        else:
            hi = mid
    p_c = 0.5 * (lo + hi)
    return float(((n - 1.0) / n) / (p_c * (1.0 - p_c)))


def effective_patterns(product: float) -> float:
    """Number of equidistant patterns whose threshold equals an observed beta_c * Delta."""
    lo, hi = np.log(3.0), np.log(1e12)
    if product <= equidistant_threshold(3.0):
        return 3.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if equidistant_threshold(float(np.exp(mid))) < product:
            lo = mid
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--sample", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    summary = pd.read_csv(results_dir / "beir_summary.csv")
    collapse_path = results_dir / "state_collapse.csv"
    collapse = pd.read_csv(collapse_path) if collapse_path.exists() else None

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
        ndcg = mhn["ndcg@10"].to_numpy(dtype=float)
        row = {
            "dataset": dataset,
            "model": model,
            "n_docs": int(vectors.shape[0]),
            "dim": int(vectors.shape[1]),
            **stats,
            "beta_half_max": crossing(betas, ndcg, 0.5 * ndcg.max(), rising=True),
            "beta_iter_peak": float(betas[int(np.argmax(mhn["mean_iterations"].to_numpy()))]),
            "beta_ramsauer_bound": ramsauer_bound(stats["delta_mean"], int(vectors.shape[0])),
        }
        if collapse is not None:
            c = collapse[(collapse["dataset"] == dataset) & (collapse["model"] == model)].sort_values("beta")
            if not c.empty:
                cb = c["beta"].to_numpy(dtype=float)
                col = c["collapse"].to_numpy(dtype=float)
                row["beta_self_recall"] = crossing(cb, c["self_recall"].to_numpy(dtype=float), 0.5, rising=True)
                row["beta_collapse"] = crossing(cb, col, 0.5 * (col[0] + col[-1]), rising=False)
                row["collapse_low_beta"] = float(col[0])
                row["collapse_high_beta"] = float(col[-1])
                row["cos_to_mean_low_beta"] = float(c["cos_to_mean"].iloc[0])
                row["self_recall_high_beta"] = float(c["self_recall"].iloc[-1])
        rows.append(row)

    df = pd.DataFrame(rows)
    # The critical beta is where the single global attractor gives way: the collapse crossing.
    primary = "beta_collapse" if "beta_collapse" in df.columns else "beta_half_max"
    df["beta_c"] = df[primary]
    df["beta_c_times_delta"] = df["beta_c"] * df["delta_mean"]
    df["bound_over_beta_c"] = df["beta_ramsauer_bound"] / df["beta_c"]
    df["equidistant_threshold"] = [equidistant_threshold(float(n)) for n in df["n_docs"]]
    df["n_effective"] = [effective_patterns(float(p)) if np.isfinite(p) else float("nan") for p in df["beta_c_times_delta"]]
    df.to_csv(results_dir / "critical_beta.csv", index=False)

    show = ["dataset", "model", "n_docs", "nn_cos_mean", "delta_mean", "beta_half_max"]
    show += [c for c in ["beta_self_recall", "beta_collapse"] if c in df.columns]
    show += ["beta_c_times_delta", "equidistant_threshold", "n_effective", "beta_ramsauer_bound"]
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(df.assign(model=df["model"].str.split("/").str[-1])[show].to_string(index=False))

    print(f"\ncritical beta used below: {primary}")
    x, y = np.log(1.0 / df["delta_mean"]), np.log(df["beta_c"])
    print(f"pooled Pearson r, log(1/Delta) vs log(beta_c), n={len(df)}: {np.corrcoef(x, y)[0, 1]:.3f}")
    for model, sub in df.groupby("model"):
        if len(sub) >= 3:
            r = np.corrcoef(np.log(1.0 / sub["delta_mean"]), np.log(sub["beta_c"]))[0, 1]
            print(f"  within {model.split('/')[-1]} (n={len(sub)}): r = {r:.3f}")
    prod = df["beta_c_times_delta"]
    print(f"beta_c * Delta: geometric mean {np.exp(np.log(prod).mean()):.2f}, range {prod.min():.2f} to {prod.max():.2f}")
    print(f"Ramsauer bound / beta_c: range {df['bound_over_beta_c'].min():.1f} to {df['bound_over_beta_c'].max():.1f}")


if __name__ == "__main__":
    main()
