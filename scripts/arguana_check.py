"""Why does feedback help on ArguAna?  A diagnostic for one claim in the paper.

ArguAna queries are arguments that also appear in the corpus (BEIR drops the identical document
at evaluation), and the relevant document is the counter-argument.  This script checks, for each
encoder, how often the query's nearest document is its own corpus copy, whether that copy carries
a title the query lacks, and how the per-query gain of the best Hopfield configuration over dense
retrieval splits across those groups.  Writes results/arguana_check.csv.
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

from hopfield_rag.beir_data import load_beir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--data-root", default="data/beir")
    parser.add_argument("--cache-dir", default="data/cache")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    data = load_beir("arguana", root=args.data_root)
    corpus = pd.concat([pd.read_parquet(f) for f in sorted((Path(args.data_root) / "arguana" / "corpus").glob("*.parquet"))], ignore_index=True)
    has_title = dict(zip(corpus["_id"].astype(str), corpus["title"].fillna("").astype(str).str.strip().str.len() > 0))
    doc_index = {doc_id: i for i, doc_id in enumerate(data.doc_ids)}

    summary = pd.read_csv(results_dir / "beir_summary.csv")
    ra = pd.read_csv(results_dir / "retrieval_analysis.csv")
    rows = []
    for model in summary["model"].unique():
        sub = summary[(summary["dataset"] == "arguana") & (summary["model"] == model)]
        slug = sub["slug"].dropna().iloc[0]
        docs = np.load(Path(args.cache_dir) / f"arguana__{slug}__corpus.npy")
        queries = np.load(Path(args.cache_dir) / f"arguana__{slug}__queries-test.npy")
        sims = queries @ docs.T
        nearest = sims.argmax(axis=1)
        frame = pd.DataFrame({"qid": data.query_ids})
        frame["own"] = [doc_index.get(q, -1) for q in data.query_ids]
        frame["nearest_is_own"] = nearest == frame["own"].to_numpy()
        frame["cos_own"] = [sims[i, o] if o >= 0 else np.nan for i, o in enumerate(frame["own"])]
        frame["group"] = [
            "no corpus copy" if o < 0 else ("copy has title" if has_title[q] else "copy has no title") for q, o in zip(frame["qid"], frame["own"])
        ]

        best = ra[(ra["dataset"] == "arguana") & (ra["model"] == model)]["nt_mhn"].iloc[0]
        beta, alpha = (float(p.split("=")[1]) for p in best.split(" ")[1:])
        pq = pd.read_csv(results_dir / "perquery" / f"arguana__{slug}.csv.gz", usecols=["method", "qid", "ndcg@10", "beta", "alpha"])
        dense = pq[pq["method"] == "dense"].set_index("qid")["ndcg@10"]
        hop = pq[(pq["method"] == "mhn") & (pq["beta"] == beta) & (pq["alpha"] == alpha)].set_index("qid")["ndcg@10"]
        frame["delta"] = (hop - dense).reindex(frame["qid"]).to_numpy()

        for group, g in frame.groupby("group"):
            rows.append(
                {
                    "model": model,
                    "config": best,
                    "group": group,
                    "queries": int(len(g)),
                    "nearest_is_own": float(g["nearest_is_own"].mean()),
                    "mean_cos_to_own_copy": float(g["cos_own"].mean()),
                    "mean_delta_ndcg": float(g["delta"].mean()),
                    "share_of_total_gain": float(g["delta"].sum() / frame["delta"].sum()),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(results_dir / "arguana_check.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(out.assign(model=out["model"].str.split("/").str[-1]).to_string(index=False))


if __name__ == "__main__":
    main()
