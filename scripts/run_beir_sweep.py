"""Retrieval sweep on BEIR datasets: BM25, dense, Rocchio PRF, and Modern Hopfield retrieval.

Writes results/beir_summary.csv (one row per method configuration per dataset) and
results/perquery/<dataset>.csv.gz (one row per query per configuration, with Hopfield
diagnostics such as energy, drift and iterations for later analysis).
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

from hopfield_rag.baselines import BM25Retriever, dense_retrieve, rocchio_prf
from hopfield_rag.beir_data import load_beir
from hopfield_rag.embedder import DenseEmbedder
from hopfield_rag.encode_cache import encode_cached, model_slug
from hopfield_rag.hopfield import ModernHopfieldNetwork
from hopfield_rag.metrics import evaluate_run
from hopfield_rag.results_io import merge_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "arguana"])
    parser.add_argument("--data-root", default="data/beir")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--query-prefix", default="", help="Instruction prepended to queries before encoding (e5/bge style)")
    parser.add_argument("--doc-prefix", default="", help="Prefix prepended to documents before encoding")
    parser.add_argument("--betas", nargs="+", type=float, default=[1, 2, 4, 8, 12, 16, 24, 32, 64])
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    parser.add_argument("--prf-depths", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--prf-weights", nargs="+", type=float, default=[0.25, 0.5, 1.0, 2.0])
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--k", type=int, default=100, help="Depth of the ranked list kept per query")
    parser.add_argument("--skip-bm25", action="store_true")
    parser.add_argument("--skip-onestep", action="store_true")
    return parser


def to_run(query_ids: list[str], doc_ids: list[str], indices: np.ndarray) -> dict[str, list[str]]:
    return {qid: [doc_ids[j] for j in row] for qid, row in zip(query_ids, indices)}


write_summary = merge_csv


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    (out_dir / "perquery").mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    slug = model_slug(args.model, args.query_prefix, args.doc_prefix)

    embedder = DenseEmbedder(args.model)
    summary_rows: list[dict] = []

    for name in args.datasets:
        t_ds = time.time()
        data = load_beir(name, root=args.data_root)
        print(f"\n=== {name}: {len(data.doc_ids)} docs, {len(data.query_ids)} test queries [{args.model}] ===", flush=True)

        doc_vectors = encode_cached(
            embedder, [args.doc_prefix + t for t in data.doc_texts], cache_dir / f"{name}__{slug}__corpus.npy"
        )
        query_vectors = encode_cached(
            embedder, [args.query_prefix + t for t in data.query_texts], cache_dir / f"{name}__{slug}__queries-test.npy"
        )
        print(f"embeddings ready: docs {doc_vectors.shape}, queries {query_vectors.shape} ({time.time() - t_ds:.0f}s)", flush=True)

        perquery_rows: list[dict] = []

        def record(method: str, params: dict, indices: np.ndarray, extra: dict[str, dict] | None = None) -> dict:
            run = to_run(data.query_ids, data.doc_ids, indices)
            mean, per_query = evaluate_run(run, data.qrels, ks=(10, 100))
            row = {"dataset": name, "model": args.model, "slug": slug, "method": method, **params, **mean}
            summary_rows.append(row)
            for qid, metrics in per_query.items():
                perquery_rows.append(
                    {
                        "dataset": name,
                        "model": args.model,
                        "method": method,
                        **params,
                        "qid": qid,
                        **metrics,
                        **((extra or {}).get(qid, {})),
                    }
                )
            return mean

        if not args.skip_bm25:
            t0 = time.time()
            bm25 = BM25Retriever()
            bm25.fit(data.doc_texts)
            idx, _ = bm25.search(data.query_texts, top_k=args.k)
            mean = record("bm25", {"time_s": time.time() - t0}, idx)
            print(f"bm25            ndcg@10={mean['ndcg@10']:.4f} recall@100={mean['recall@100']:.4f}", flush=True)

        t0 = time.time()
        idx, _ = dense_retrieve(query_vectors, doc_vectors, top_k=args.k)
        mean = record("dense", {"time_s": time.time() - t0}, idx)
        print(f"dense           ndcg@10={mean['ndcg@10']:.4f} recall@100={mean['recall@100']:.4f}", flush=True)

        best_prf = (0.0, None)
        for depth in args.prf_depths:
            for weight in args.prf_weights:
                t0 = time.time()
                idx, _ = rocchio_prf(query_vectors, doc_vectors, top_k=args.k, feedback_depth=depth, feedback_weight=weight)
                mean = record("rocchio", {"prf_depth": depth, "prf_weight": weight, "time_s": time.time() - t0}, idx)
                if mean["ndcg@10"] > best_prf[0]:
                    best_prf = (mean["ndcg@10"], (depth, weight))
        print(f"rocchio (best)  ndcg@10={best_prf[0]:.4f} at depth,weight={best_prf[1]}", flush=True)

        best_mhn = (0.0, None)
        for beta in args.betas:
            net = ModernHopfieldNetwork(beta=beta, max_iter=args.max_iter, tol=args.tol)
            net.fit(doc_vectors)
            t0 = time.time()
            trace = net.update(query_vectors)
            t_iter = time.time() - t0
            results, _ = net.retrieve_batch(query_vectors, top_k=args.k, anchor_weights=args.alphas, trace=trace)
            extra = {
                qid: {
                    "iterations": int(trace.iterations[i]),
                    "energy": float(trace.energy[i]),
                    "energy_query": float(trace.energy_query[i]),
                    "max_sim_query": float(trace.max_sim_query[i]),
                    "max_sim_state": float(trace.max_sim_state[i]),
                    "drift": float(trace.drift[i]),
                    "entropy": float(trace.entropy[i]),
                }
                for i, qid in enumerate(data.query_ids)
            }
            for alpha in args.alphas:
                params = {
                    "beta": beta,
                    "alpha": alpha,
                    "mean_iterations": float(trace.iterations.mean()),
                    "frac_converged": float((trace.iterations < args.max_iter).mean()),
                    "time_s": t_iter,
                }
                mean = record("mhn", params, results[alpha][0], extra)
                if mean["ndcg@10"] > best_mhn[0]:
                    best_mhn = (mean["ndcg@10"], (beta, alpha))

            if not args.skip_onestep:
                trace1 = net.update(query_vectors, max_iter=1)
                results1, _ = net.retrieve_batch(query_vectors, top_k=args.k, anchor_weights=args.alphas, trace=trace1)
                for alpha in args.alphas:
                    record("mhn_onestep", {"beta": beta, "alpha": alpha}, results1[alpha][0])

            print(
                f"mhn beta={beta:<5g} iters={trace.iterations.mean():5.1f} "
                f"ndcg@10 by alpha: "
                + " ".join(f"{a:g}:{summary_rows[-len(args.alphas) * (2 if not args.skip_onestep else 1) + i]['ndcg@10']:.3f}"
                           for i, a in enumerate(args.alphas)),
                flush=True,
            )
        print(f"mhn (best)      ndcg@10={best_mhn[0]:.4f} at beta,alpha={best_mhn[1]}", flush=True)

        pd.DataFrame(perquery_rows).to_csv(out_dir / "perquery" / f"{name}__{slug}.csv.gz", index=False, compression="gzip")
        write_summary(out_dir / "beir_summary.csv", summary_rows)
        print(f"{name} done in {time.time() - t_ds:.0f}s", flush=True)

    summary = write_summary(out_dir / "beir_summary.csv", summary_rows)
    print("\n=== Best nDCG@10 per method (all datasets in summary file) ===")
    best = summary.sort_values("ndcg@10", ascending=False).groupby(["dataset", "model", "method"], as_index=False).first()
    cols = [c for c in ["dataset", "model", "method", "beta", "alpha", "prf_depth", "prf_weight", "ndcg@10", "recall@10", "recall@100", "mrr@10"] if c in best.columns]
    print(best[cols].to_string(index=False))


if __name__ == "__main__":
    main()
