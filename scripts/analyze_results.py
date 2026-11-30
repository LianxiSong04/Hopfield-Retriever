"""Analyse the BEIR sweep written by scripts/run_beir_sweep.py.

For every dataset-encoder pair this reports:
  1. the best configuration per method family on the full test set, with a paired bootstrap
     95% CI of its nDCG@10 delta against plain dense retrieval (optimistic: tuned on test);
  2. split-half selection: pick the best configuration on a random half of the queries and
     measure the delta against dense on the other half, repeated; this is the honest number;
  3. Hopfield against Rocchio and against its own one-step variant on the same queries, and
     the agreement of the matched configurations (one Hopfield step at the largest beta with
     alpha = 0.5 against Rocchio with depth 1 and weight 1, which coincide as beta grows);
  4. the beta phase transition of the Hopfield dynamics (iterations, convergence, alpha=0 quality);
  5. whether the Hopfield delta depends on how many relevant documents a query has.

Every family includes the no-feedback configuration, so no family can be forced below dense by
its grid: Hopfield has it as alpha = 1, and plain dense retrieval is added to the Rocchio family
as feedback weight 0.

Writes results/analysis.md (tables for reading) and results/retrieval_analysis.csv (one row per
dataset-encoder pair, used by scripts/make_paper_assets.py).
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


def add_config_column(perquery: pd.DataFrame) -> pd.DataFrame:
    perquery = perquery.copy()
    config = perquery["method"].astype(str).copy()
    hop = perquery["method"].isin(["mhn", "mhn_onestep"])
    config[hop] = (
        perquery.loc[hop, "method"] + " b=" + perquery.loc[hop, "beta"].map("{:g}".format) + " a=" + perquery.loc[hop, "alpha"].map("{:g}".format)
    )
    prf = perquery["method"] == "rocchio"
    config[prf] = (
        "rocchio m=" + perquery.loc[prf, "prf_depth"].astype(int).astype(str) + " w=" + perquery.loc[prf, "prf_weight"].map("{:g}".format)
    )
    perquery["config"] = config
    return perquery


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diff = a - b
    n = diff.size
    boots = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def family_columns(columns: list[str], family: str, with_dense: bool = True) -> list[str]:
    cols = [c for c in columns if c == family or c.startswith(family + " ")]
    if family == "rocchio" and with_dense and "dense" in columns:
        cols = cols + ["dense"]
    return cols


def nontrivial(cols: list[str]) -> list[str]:
    """Configurations that differ from dense retrieval."""
    return [c for c in cols if c != "dense" and not c.endswith(" a=1")]


def split_half(table: pd.DataFrame, cols: list[str], dense: np.ndarray, reps: int, rng: np.random.Generator) -> dict:
    n = dense.size
    values = table[cols].to_numpy()
    deltas, chosen = [], []
    for _ in range(reps):
        perm = rng.permutation(n)
        half_a, half_b = perm[: n // 2], perm[n // 2 :]
        best = int(np.argmax(values[half_a].mean(axis=0)))
        deltas.append(values[half_b, best].mean() - dense[half_b].mean())
        chosen.append(cols[best])
    arr = np.array(deltas)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "frac_positive": float((arr > 0).mean()),
        "mode": pd.Series(chosen).value_counts().idxmax(),
    }


def analyse_pair(dataset: str, model: str, summary: pd.DataFrame, perquery: pd.DataFrame, out: io.StringIO, metric: str, reps: int, seed: int) -> dict:
    perquery = add_config_column(perquery)
    table = perquery.pivot_table(index="qid", columns="config", values=metric, aggfunc="first")
    columns = list(table.columns)
    dense = table["dense"].to_numpy()
    n = dense.size
    row: dict = {"dataset": dataset, "model": model, "n_queries": int(n), "dense": float(dense.mean())}
    print(f"\n## {dataset} / {model}  ({n} queries, metric {metric})\n", file=out)
    print(f"dense {metric}: {dense.mean():.4f}\n", file=out)

    print("### Best configuration per family, tuned on the full test set (optimistic)\n", file=out)
    print("| family | best config | mean | delta vs dense | 95% CI |", file=out)
    print("|---|---|---|---|---|", file=out)
    best: dict[str, str] = {}
    for family in FAMILIES:
        cols = family_columns(columns, family)
        if not cols:
            continue
        means = table[cols].mean()
        best[family] = means.idxmax()
        d, lo, hi = paired_bootstrap(table[best[family]].to_numpy(), dense, seed=seed)
        row.update({f"{family}_best": best[family], f"{family}_best_mean": float(means[best[family]]), f"{family}_best_delta": d, f"{family}_best_lo": lo, f"{family}_best_hi": hi})
        print(f"| {family} | {best[family]} | {means[best[family]]:.4f} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] |", file=out)

    print("\n### Hopfield against Rocchio and against one step, same queries\n", file=out)
    d, lo, hi = paired_bootstrap(table[best["mhn"]].to_numpy(), table[best["rocchio"]].to_numpy(), seed=seed)
    row.update({"mhn_minus_rocchio": d, "mhn_minus_rocchio_lo": lo, "mhn_minus_rocchio_hi": hi})
    print(f"best Hopfield ({best['mhn']}) minus best Rocchio ({best['rocchio']}): {d:+.4f} [{lo:+.4f}, {hi:+.4f}]", file=out)
    d, lo, hi = paired_bootstrap(table[best["mhn"]].to_numpy(), table[best["mhn_onestep"]].to_numpy(), seed=seed)
    row.update({"mhn_minus_onestep": d, "mhn_minus_onestep_lo": lo, "mhn_minus_onestep_hi": hi})
    print(f"best Hopfield minus best one-step ({best['mhn_onestep']}): {d:+.4f} [{lo:+.4f}, {hi:+.4f}]", file=out)

    nt_mhn = nontrivial(family_columns(columns, "mhn"))
    nt_prf = nontrivial(family_columns(columns, "rocchio"))
    b_mhn, b_prf = table[nt_mhn].mean().idxmax(), table[nt_prf].mean().idxmax()
    delta_mhn, delta_prf = table[b_mhn].to_numpy() - dense, table[b_prf].to_numpy() - dense
    corr = float(np.corrcoef(delta_mhn, delta_prf)[0, 1]) if delta_mhn.std() > 0 and delta_prf.std() > 0 else float("nan")
    row.update({"nt_mhn": b_mhn, "nt_rocchio": b_prf, "nt_mhn_delta": float(delta_mhn.mean()), "nt_rocchio_delta": float(delta_prf.mean()), "corr_nontrivial": corr})
    print(f"per-query delta correlation, best non-dense configurations ({b_mhn} vs {b_prf}): {corr:.3f}", file=out)

    max_beta = max(float(c.split(" b=")[1].split(" ")[0]) for c in columns if c.startswith("mhn_onestep "))
    matched_h, matched_r = f"mhn_onestep b={max_beta:g} a=0.5", "rocchio m=1 w=1"
    if matched_h in table and matched_r in table:
        h, r = table[matched_h].to_numpy(), table[matched_r].to_numpy()
        dh, dr = h - dense, r - dense
        row.update(
            {
                "matched_hopfield": matched_h,
                "matched_rocchio": matched_r,
                "matched_mean_abs_diff": float(np.abs(h - r).mean()),
                "matched_frac_identical": float(np.isclose(h, r).mean()),
                "matched_mean_diff": float((h - r).mean()),
                "matched_corr": float(np.corrcoef(dh, dr)[0, 1]) if dh.std() > 0 and dr.std() > 0 else float("nan"),
            }
        )
        print(
            f"matched configurations ({matched_h} vs {matched_r}): mean |difference| {row['matched_mean_abs_diff']:.4f}, "
            f"identical on {row['matched_frac_identical']:.1%} of queries, delta correlation {row['matched_corr']:.3f}",
            file=out,
        )

    print(f"\n### Split-half selection ({reps} random halves): choose config on half A, score delta vs dense on half B\n", file=out)
    print("| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |", file=out)
    print("|---|---|---|---|---|", file=out)
    rng = np.random.default_rng(seed)
    for family in FAMILIES[1:]:
        cols = family_columns(columns, family)
        if not cols:
            continue
        res = split_half(table, cols, dense, reps, rng)
        row.update({f"{family}_split_mean": res["mean"], f"{family}_split_std": res["std"], f"{family}_split_frac_positive": res["frac_positive"], f"{family}_split_mode": res["mode"]})
        print(f"| {family} | {res['mean']:+.4f} | {res['std']:.4f} | {res['frac_positive']:.2f} | {res['mode']} |", file=out)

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

    if "n_relevant" in perquery.columns:
        n_rel = perquery[perquery["config"] == "dense"].set_index("qid").loc[table.index, "n_relevant"]
        delta = table[b_mhn] - table["dense"]
        bins = pd.cut(n_rel, bins=[0, 1, 2, 5, 10, 10_000], labels=["1", "2", "3-5", "6-10", ">10"])
        grouped = pd.DataFrame({"delta": delta.values, "bin": bins.values}).groupby("bin", observed=True)["delta"]
        if grouped.ngroups > 1:
            print(f"\n### Delta of {b_mhn} vs dense by number of relevant documents per query\n", file=out)
            print("| relevant docs | queries | mean delta |", file=out)
            print("|---|---|---|", file=out)
            for label, values in grouped:
                print(f"| {label} | {values.size} | {values.mean():+.4f} |", file=out)
                row[f"delta_by_nrel_{label}"] = float(values.mean())
                row[f"n_by_nrel_{label}"] = int(values.size)
    return row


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
    rows: list[dict] = []
    print("# BEIR sweep analysis\n", file=out)
    print("Dense = cosine top-k with the same embeddings. Deltas are paired per query. Every family", file=out)
    print("includes the no-feedback configuration (Hopfield alpha = 1; dense added to Rocchio).", file=out)
    for (name, model), sub in summary.groupby(["dataset", "model"], sort=False):
        slug = sub["slug"].dropna().iloc[0] if "slug" in sub.columns and sub["slug"].notna().any() else model_slug(model)
        candidates = [results_dir / "perquery" / f"{name}__{slug}.csv.gz", results_dir / "perquery" / f"{name}.csv.gz"]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            print(f"\n## {name} / {model}: per-query file missing, skipped", file=out)
            continue
        rows.append(analyse_pair(name, model, sub, pd.read_csv(path), out, args.metric, args.reps, args.seed))
        pd.DataFrame(rows).to_csv(results_dir / "retrieval_analysis.csv", index=False)
        print(f"done {name} / {model}", flush=True)

    text = out.getvalue()
    (results_dir / "analysis.md").write_text(text, encoding="utf-8")
    pd.DataFrame(rows).to_csv(results_dir / "retrieval_analysis.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
