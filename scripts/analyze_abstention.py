"""Confidence intervals and held-out beta selection for the cross-dataset abstention experiment.

Reads results/ood_signals/<slug>.csv.gz (per-query signal values written by
scripts/run_ood_abstention.py).  For each target corpus and encoder it reports, for each signal,

  1. best beta: the beta that maximises the signal's pooled AUROC on all queries, with a 95%
     bootstrap interval of AUROC(signal) - AUROC(max cosine).  Optimistic for the signal, because
     beta is tuned on the data it is scored on.
  2. split half: beta is chosen on a random half of the in-domain and out-of-domain queries and
     the AUROC difference is measured on the other half, repeated.  This is the honest number.

Writes results/abstention_ci.csv, results/abstention_splithalf.csv and
results/abstention_analysis.md.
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

from hopfield_rag.metrics import auroc

SIGNALS = ["neg_energy_query", "neg_energy_state", "neg_drift", "neg_entropy"]
BASELINE = "max_sim_query"


def aligned_arrays(sub: pd.DataFrame, signal: str) -> tuple[list[float], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-beta signal values for the same queries in the same order.

    Returns (betas, pos [B, P], neg [B, N], baseline_pos [P], baseline_neg [N]).
    """
    betas = sorted(sub["beta"].unique())
    pos_rows, neg_rows = [], []
    base_pos = base_neg = None
    for beta in betas:
        sb = sub[sub["beta"] == beta].sort_values(["source", "query_index"])
        pos, neg = sb[sb["in_domain"] == 1], sb[sb["in_domain"] == 0]
        pos_rows.append(pos[signal].to_numpy())
        neg_rows.append(neg[signal].to_numpy())
        if base_pos is None:
            base_pos, base_neg = pos[BASELINE].to_numpy(), neg[BASELINE].to_numpy()
    return betas, np.vstack(pos_rows), np.vstack(neg_rows), base_pos, base_neg


def bootstrap_diff(pos_s, neg_s, pos_b, neg_b, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    point = auroc(pos_s, neg_s) - auroc(pos_b, neg_b)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        ip = rng.integers(0, pos_s.size, pos_s.size)
        ineg = rng.integers(0, neg_s.size, neg_s.size)
        diffs[b] = auroc(pos_s[ip], neg_s[ineg]) - auroc(pos_b[ip], neg_b[ineg])
    return float(point), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def split_half(betas, pos, neg, base_pos, base_neg, reps: int, rng: np.random.Generator) -> dict:
    diffs, aurocs, chosen = [], [], []
    n_pos, n_neg = pos.shape[1], neg.shape[1]
    for _ in range(reps):
        pp, pn = rng.permutation(n_pos), rng.permutation(n_neg)
        a_pos, b_pos = pp[: n_pos // 2], pp[n_pos // 2 :]
        a_neg, b_neg = pn[: n_neg // 2], pn[n_neg // 2 :]
        best = int(np.argmax([auroc(pos[i, a_pos], neg[i, a_neg]) for i in range(len(betas))]))
        held_out = auroc(pos[best, b_pos], neg[best, b_neg])
        diffs.append(held_out - auroc(base_pos[b_pos], base_neg[b_neg]))
        aurocs.append(held_out)
        chosen.append(betas[best])
    diffs_arr = np.array(diffs)
    return {
        "splithalf_auroc": float(np.mean(aurocs)),
        "splithalf_diff": float(diffs_arr.mean()),
        "splithalf_std": float(diffs_arr.std()),
        "splithalf_frac_positive": float((diffs_arr > 0).mean()),
        "splithalf_modal_beta": float(pd.Series(chosen).value_counts().idxmax()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    rng = np.random.default_rng(args.seed)

    ci_rows: list[dict] = []
    split_rows: list[dict] = []
    for path in sorted((results_dir / "ood_signals").glob("*.csv.gz")):
        df = pd.read_csv(path)
        model = df["model"].iloc[0]
        for target, sub in df.groupby("target"):
            for signal in SIGNALS:
                betas, pos, neg, base_pos, base_neg = aligned_arrays(sub, signal)
                per_beta = [auroc(pos[i], neg[i]) for i in range(len(betas))]
                best = int(np.argmax(per_beta))
                point, lo, hi = bootstrap_diff(pos[best], neg[best], base_pos, base_neg, args.n_boot, rng)
                common = {"model": model, "target": target, "signal": signal}
                ci_rows.append(
                    {
                        **common,
                        "beta": betas[best],
                        "auroc_max_sim": auroc(base_pos, base_neg),
                        "auroc_signal": per_beta[best],
                        "diff": point,
                        "ci_low": lo,
                        "ci_high": hi,
                        "n_in": int(pos.shape[1]),
                        "n_out": int(neg.shape[1]),
                    }
                )
                split_rows.append(
                    {
                        **common,
                        "auroc_max_sim": auroc(base_pos, base_neg),
                        **split_half(betas, pos, neg, base_pos, base_neg, args.reps, rng),
                    }
                )

    ci = pd.DataFrame(ci_rows)
    split = pd.DataFrame(split_rows)
    ci.to_csv(results_dir / "abstention_ci.csv", index=False)
    split.to_csv(results_dir / "abstention_splithalf.csv", index=False)

    out = io.StringIO()
    print("# Cross-dataset abstention: AUROC(signal) - AUROC(max cosine)\n", file=out)
    print("Best beta is tuned on the scored data (optimistic). Split half chooses beta on one half of", file=out)
    print(f"the queries and scores the other half, {args.reps} repeats.\n", file=out)
    print("| encoder | target | signal | max cosine | best beta | best-beta diff [95% CI] | split-half diff (std) | halves > 0 | modal beta |", file=out)
    print("|---|---|---|---|---|---|---|---|---|", file=out)
    merged = ci.merge(split, on=["model", "target", "signal", "auroc_max_sim"])
    for _, r in merged.iterrows():
        print(
            f"| {r['model'].split('/')[-1]} | {r['target']} | {r['signal']} | {r['auroc_max_sim']:.3f} | {r['beta']:g} | "
            f"{r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['splithalf_diff']:+.3f} ({r['splithalf_std']:.3f}) | "
            f"{r['splithalf_frac_positive']:.2f} | {r['splithalf_modal_beta']:g} |",
            file=out,
        )
    text = out.getvalue()
    (results_dir / "abstention_analysis.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
