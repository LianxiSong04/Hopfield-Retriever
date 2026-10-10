"""Analyse the BEIR sweep written by scripts/run_beir_sweep.py.

For every dataset this reports:
  1. the best configuration per method family on the full test set, with a paired bootstrap
     95% CI of its nDCG@10 delta against plain dense retrieval (optimistic: tuned on test);
  2. split-half selection: pick the best configuration on a random half of the queries and
     measure the delta against dense on the other half, repeated; this is the honest number;
  3. the beta phase transition of the Hopfield dynamics (iterations, convergence, alpha=0 quality);
  4. whether the Hopfield delta depends on how many relevant documents a query has.

Writes results/analysis.md and prints the same text.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hopfield_rag.encode_cache import model_slug

FAMILIES = ["bm25", "rocchio", "mhn", "mhn_onestep"]


def config_name(row: pd.Series) -> str:
    method = row["method"]
    if method in ("mhn", "mhn_onestep"):
        return f"{method} b={row['beta']:g} a={row['alpha']:g}"
    if method == "rocchio":
        return f"rocchio m={int(row['prf_depth'])} w={row['prf_weight']:g}"
    return method


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diff = a - b
    n = diff.size
    boots = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def family_columns(columns: list[str], family: str) -> list[str]:
    return [c for c in columns if c == family or c.startswith(family + " ")]


def analyse_dataset(name: str, summary: pd.DataFrame, perquery: pd.DataFrame, out: io.StringIO, metric: str, reps: int, seed: int) -> None:
    perquery = perquery.copy()
    perquery["config"] = perquery.apply(config_name, axis=1)
    table = perquery.pivot_table(index="qid", columns="config", values=metric, aggfunc="first")
    dense = table["dense"].values
    n = dense.size
    print(f"\n## {name}  ({n} queries, metric {metric})\n", file=out)
    print(f"dense {metric}: {dense.mean():.4f}\n", file=out)

    print("### Best configuration per family, tuned on the full test set (optimistic)\n", file=out)
    print("| family | best config | mean | delta vs dense | 95% CI |", file=out)
    print("|---|---|---|---|---|", file=out)
    for family in FAMILIES:
        cols = family_columns(list(table.columns), family)
        if not cols:
            continue
        means = table[cols].mean()
        best = means.idxmax()
        d, lo, hi = paired_bootstrap(table[best].values, dense)
        print(f"| {family} | {best} | {means[best]:.4f} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] |", file=out)

    mhn_cols = family_columns(list(table.columns), "mhn")
    prf_cols = family_columns(list(table.columns), "rocchio")
    if mhn_cols and prf_cols:
        best_mhn = table[mhn_cols].mean().idxmax()
        best_prf = table[prf_cols].mean().idxmax()
        d, lo, hi = paired_bootstrap(table[best_mhn].values, table[best_prf].values)
        delta_mhn = table[best_mhn].values - dense
        delta_prf = table[best_prf].values - dense
        if delta_mhn.std() > 0 and delta_prf.std() > 0:
            corr = f"{np.corrcoef(delta_mhn, delta_prf)[0, 1]:.3f}"
        else:
            corr = "n/a (one method equals dense)"
        print("\n### Hopfield vs Rocchio on the same queries\n", file=out)
        print(f"{best_mhn} minus {best_prf}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]", file=out)
        print(f"Pearson correlation of per-query deltas against dense: {corr}", file=out)

    print(f"\n### Split-half selection ({reps} random halves): choose config on half A, score delta vs dense on half B\n", file=out)
    print("| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |", file=out)
    print("|---|---|---|---|---|", file=out)
    rng = np.random.default_rng(seed)
    for family in FAMILIES:
        cols = family_columns(list(table.columns), family)
        if not cols or (len(cols) == 1 and family == "bm25"):
            continue
        deltas, chosen = [], []
        for _ in range(reps):
            perm = rng.permutation(n)
            half_a, half_b = perm[: n // 2], perm[n // 2 :]
            best = table.iloc[half_a][cols].mean().idxmax()
            deltas.append(table.iloc[half_b][best].mean() - dense[half_b].mean())
            chosen.append(best)
        deltas_arr = np.array(deltas)
        mode = pd.Series(chosen).value_counts().idxmax()
        print(
            f"| {family} | {deltas_arr.mean():+.4f} | {deltas_arr.std():.4f} | {(deltas_arr > 0).mean():.2f} | {mode} |",
            file=out,
        )

    mhn = summary[summary["method"] == "mhn"]
    if not mhn.empty:
        print("\n### Beta phase transition of the Hopfield dynamics\n", file=out)
        print(f"| beta | mean iterations | fraction converged | {metric} at alpha=0 | best alpha | {metric} at best alpha |", file=out)
        print("|---|---|---|---|---|---|", file=out)
        for beta, group in mhn.groupby("beta"):
            at_zero = group[group["alpha"] == 0.0][metric]
            best_row = group.loc[group[metric].idxmax()]
            print(
                f"| {beta:g} | {group['mean_iterations'].iloc[0]:.1f} | {group['frac_converged'].iloc[0]:.2f} | "
                f"{(at_zero.iloc[0] if not at_zero.empty else float('nan')):.4f} | {best_row['alpha']:g} | {best_row[metric]:.4f} |",
                file=out,
            )

    cols = family_columns(list(table.columns), "mhn")
    if cols and "n_relevant" in perquery.columns:
        best = table[cols].mean().idxmax()
        n_rel = perquery[perquery["config"] == "dense"].set_index("qid").loc[table.index, "n_relevant"]
        delta = table[best] - table["dense"]
        bins = pd.cut(n_rel, bins=[0, 1, 2, 5, 10, 10_000], labels=["1", "2", "3-5", "6-10", ">10"])
        grouped = pd.DataFrame({"delta": delta.values, "bin": bins.values}).groupby("bin", observed=True)["delta"]
        if grouped.ngroups > 1:
            print(f"\n### Delta of {best} vs dense by number of relevant documents per query\n", file=out)
            print("| relevant docs | queries | mean delta |", file=out)
            print("|---|---|---|", file=out)
            for label, values in grouped:
                print(f"| {label} | {values.size} | {values.mean():+.4f} |", file=out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--metric", default="ndcg@10")
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    summary = pd.read_csv(results_dir / "beir_summary.csv")
    if "model" not in summary.columns:
        summary["model"] = "sentence-transformers/all-MiniLM-L6-v2"
    out = io.StringIO()
    print("# BEIR sweep analysis\n", file=out)
    print("Dense = cosine top-k with the same embeddings. Deltas are paired per query.", file=out)
    for (name, model), sub in summary.groupby(["dataset", "model"], sort=False):
        slug = sub["slug"].dropna().iloc[0] if "slug" in sub.columns and sub["slug"].notna().any() else model_slug(model)
        candidates = [results_dir / "perquery" / f"{name}__{slug}.csv.gz", results_dir / "perquery" / f"{name}.csv.gz"]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            print(f"\n## {name} / {model}: per-query file missing, skipped", file=out)
            continue
        analyse_dataset(f"{name} / {model}", sub, pd.read_csv(path), out, args.metric, args.reps, args.seed)

    text = out.getvalue()
    (results_dir / "analysis.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
