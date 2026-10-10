"""Within-domain abstention: detect queries whose relevant documents are missing from the corpus.

For each dataset and repeat, the test queries are split in half at random. Every document relevant
to the "unanswerable" half is removed from the corpus, the Hopfield memory is fitted on what is
left, and each signal is scored by how well it separates the answerable half (queries that still
have at least one relevant document) from the unanswerable half (AUROC, higher is better).
Documents whose id equals a query id are removed for all queries first, so datasets such as
ArguAna, where the query text is also a corpus document, do not leak.

This is harder than cross-dataset shift because both groups come from the same domain.

Writes results/unanswerable_auroc.csv (one row per dataset, model, beta, signal and repeat).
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
from hopfield_rag.embedder import DenseEmbedder
from hopfield_rag.encode_cache import encode_cached, model_slug
from hopfield_rag.hopfield import ModernHopfieldNetwork
from hopfield_rag.metrics import auroc
from hopfield_rag.results_io import merge_csv

SIGNALS = {
    "max_sim_query": ("max_sim_query", +1.0),
    "max_sim_state": ("max_sim_state", +1.0),
    "neg_energy_query": ("energy_query", -1.0),
    "neg_energy_state": ("energy", -1.0),
    "neg_drift": ("drift", -1.0),
    "neg_entropy": ("entropy", -1.0),
    "neg_iterations": ("iterations", -1.0),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "arguana", "fiqa"])
    parser.add_argument("--data-root", default="data/beir")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--doc-prefix", default="")
    parser.add_argument("--betas", nargs="+", type=float, default=[1, 4, 8, 16, 24, 32, 64])
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-queries", type=int, default=600, help="Cap on test queries used per dataset")
    parser.add_argument(
        "--unanswerable-frac",
        type=float,
        default=0.5,
        help="Fraction of queries made unanswerable per repeat; lower it for corpora where queries share many relevant documents",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    slug = model_slug(args.model, args.query_prefix, args.doc_prefix)
    rng = np.random.default_rng(args.seed)
    embedder = DenseEmbedder(args.model)
    rows: list[dict] = []

    for name in args.datasets:
        data = load_beir(name, root=args.data_root)
        doc_vectors = encode_cached(
            embedder, [args.doc_prefix + t for t in data.doc_texts], cache_dir / f"{name}__{slug}__corpus.npy"
        )
        query_vectors = encode_cached(
            embedder, [args.query_prefix + t for t in data.query_texts], cache_dir / f"{name}__{slug}__queries-test.npy"
        )
        doc_index = {doc_id: i for i, doc_id in enumerate(data.doc_ids)}
        query_ids = np.array(data.query_ids)
        if query_ids.size > args.max_queries:
            keep = rng.choice(query_ids.size, size=args.max_queries, replace=False)
            query_ids, query_vectors = query_ids[keep], query_vectors[keep]
        relevant = {
            qid: {doc_index[d] for d, r in data.qrels[qid].items() if r > 0 and d in doc_index} for qid in query_ids
        }
        identical = {doc_index[qid] for qid in query_ids if qid in doc_index}
        n_q = query_ids.size
        print(f"{name}: {len(data.doc_ids)} docs, {n_q} queries, {len(identical)} identical-id docs removed", flush=True)

        for rep in range(args.repeats):
            perm = rng.permutation(n_q)
            n_un = max(1, int(round(n_q * args.unanswerable_frac)))
            unanswerable = perm[:n_un]
            answerable = perm[n_un:]
            removed = set(identical)
            for i in unanswerable:
                removed |= relevant[query_ids[i]]
            answerable = np.array([i for i in answerable if relevant[query_ids[i]] - removed])
            keep_mask = np.ones(len(data.doc_ids), dtype=bool)
            keep_mask[list(removed)] = False
            reduced = doc_vectors[keep_mask]

            for beta in args.betas:
                net = ModernHopfieldNetwork(beta=beta, max_iter=args.max_iter, tol=args.tol)
                net.fit(reduced)
                trace_a = net.update(query_vectors[answerable])
                trace_u = net.update(query_vectors[unanswerable])
                for signal, (attr, sign) in SIGNALS.items():
                    pos = sign * getattr(trace_a, attr).astype(np.float64)
                    neg = sign * getattr(trace_u, attr).astype(np.float64)
                    rows.append(
                        {
                            "dataset": name,
                            "model": args.model,
                            "beta": beta,
                            "signal": signal,
                            "repeat": rep,
                            "auroc": auroc(pos, neg),
                            "n_answerable": int(pos.size),
                            "n_unanswerable": int(neg.size),
                            "unanswerable_frac": args.unanswerable_frac,
                            "frac_corpus_removed": float(1.0 - keep_mask.mean()),
                        }
                    )
            last = [r for r in rows if r["dataset"] == name and r["repeat"] == rep]
            by_signal = pd.DataFrame(last).groupby("signal")["auroc"].max()
            print(
                f"  repeat {rep}: removed {1 - keep_mask.mean():.1%} of corpus, {answerable.size} answerable vs "
                f"{unanswerable.size} unanswerable | best-beta AUROC max_sim={by_signal['max_sim_query']:.3f} "
                f"-E(q)={by_signal['neg_energy_query']:.3f} -E(s*)={by_signal['neg_energy_state']:.3f} "
                f"-drift={by_signal['neg_drift']:.3f}",
                flush=True,
            )

    df = merge_csv(out_dir / "unanswerable_auroc.csv", rows, keys=("dataset", "model"))
    df = df[df["model"] == args.model]
    print(f"\n=== Within-domain unanswerable AUROC, mean over repeats at the best beta per signal [{args.model}] ===")
    agg = df.groupby(["dataset", "signal", "beta"])["auroc"].agg(["mean", "std"]).reset_index()
    best = agg.sort_values("mean", ascending=False).groupby(["dataset", "signal"], as_index=False).first()
    best["cell"] = best.apply(lambda r: f"{r['mean']:.3f}±{r['std']:.3f} (b={r['beta']:g})", axis=1)
    print(best.pivot(index="dataset", columns="signal", values="cell").to_string())


if __name__ == "__main__":
    main()
