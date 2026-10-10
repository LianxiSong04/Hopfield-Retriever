"""Bootstrap confidence intervals for the abstention experiment.

For each target corpus and model, at the beta that maximises each signal's pooled AUROC, the
difference AUROC(signal) - AUROC(max cosine) is bootstrapped over queries (in-domain and
out-of-domain resampled separately, 2000 draws).  Reads results/ood_signals/<slug>.csv.gz
written by scripts/run_ood_abstention.py.  Writes results/abstention_ci.csv and appends a
section to results/analysis.md.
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


def bootstrap_auroc_diff(pos: pd.DataFrame, neg: pd.DataFrame, signal: str, n_boot: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    pos_s, pos_b = pos[signal].to_numpy(), pos[BASELINE].to_numpy()
    neg_s, neg_b = neg[signal].to_numpy(), neg[BASELINE].to_numpy()
    point = auroc(pos_s, neg_s) - auroc(pos_b, neg_b)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        ip = rng.integers(0, pos_s.size, pos_s.size)
        ineg = rng.integers(0, neg_s.size, neg_s.size)
        diffs[b] = auroc(pos_s[ip], neg_s[ineg]) - auroc(pos_b[ip], neg_b[ineg])
    return float(point), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    rows: list[dict] = []
    out = io.StringIO()
    print("\n# Abstention: bootstrap CIs of AUROC(signal) - AUROC(max cosine), cross-dataset, pooled OOD\n", file=out)
    print("| model | target | signal | beta | AUROC max cosine | AUROC signal | difference | 95% CI |", file=out)
    print("|---|---|---|---|---|---|---|---|", file=out)
    for path in sorted((results_dir / "ood_signals").glob("*.csv.gz")):
        df = pd.read_csv(path)
        model = df["model"].iloc[0]
        for target, sub in df.groupby("target"):
            for signal in SIGNALS:
                # Best beta for this signal by pooled AUROC on the full data (the signal's own beta).
                best_beta, best_auc = None, -1.0
                for beta, sb in sub.groupby("beta"):
                    auc = auroc(sb[sb["in_domain"] == 1][signal], sb[sb["in_domain"] == 0][signal])
                    if auc > best_auc:
                        best_beta, best_auc = beta, auc
                sb = sub[sub["beta"] == best_beta]
                pos, neg = sb[sb["in_domain"] == 1], sb[sb["in_domain"] == 0]
                base_auc = auroc(pos[BASELINE], neg[BASELINE])
                point, lo, hi = bootstrap_auroc_diff(pos, neg, signal, args.n_boot, args.seed)
                rows.append(
                    {
                        "model": model,
                        "target": target,
                        "signal": signal,
                        "beta": best_beta,
                        "auroc_max_sim": base_auc,
                        "auroc_signal": best_auc,
                        "diff": point,
                        "ci_low": lo,
                        "ci_high": hi,
                        "n_in": int(pos.shape[0]),
                        "n_out": int(neg.shape[0]),
                    }
                )
                print(
                    f"| {model.split('/')[-1]} | {target} | {signal} | {best_beta:g} | {base_auc:.3f} | {best_auc:.3f} | "
                    f"{point:+.3f} | [{lo:+.3f}, {hi:+.3f}] |",
                    file=out,
                )
    pd.DataFrame(rows).to_csv(results_dir / "abstention_ci.csv", index=False)
    text = out.getvalue()
    analysis = results_dir / "analysis.md"
    if analysis.exists():
        with analysis.open("a", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
