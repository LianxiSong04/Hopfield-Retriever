"""Out-of-distribution query detection: is Hopfield energy a better abstention signal than max cosine?

For each target corpus, in-domain queries are its own test queries and out-of-domain queries are
the test queries of every other dataset.  Each signal is scored for how well it separates the two
(AUROC, higher is better).  Signals that depend on beta are computed for every beta in the sweep;
max cosine to the query does not depend on beta and is the standard dense-retrieval baseline.

Writes results/ood_auroc.csv.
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
    # name: (attribute on the trace, sign so that higher = more in-domain)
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
    parser.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "arguana"])
    parser.add_argument("--data-root", default="data/beir")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--query-prefix", default="", help="Instruction prepended to queries before encoding (e5/bge style)")
    parser.add_argument("--doc-prefix", default="", help="Prefix prepended to documents before encoding")
    parser.add_argument("--betas", nargs="+", type=float, default=[1, 2, 4, 8, 12, 16, 24, 32, 64])
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--max-queries", type=int, default=500, help="Cap per query set (random sample, fixed seed)")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    slug = model_slug(args.model, args.query_prefix, args.doc_prefix)
    rng = np.random.default_rng(args.seed)
    embedder = DenseEmbedder(args.model)

    corpora: dict[str, np.ndarray] = {}
    queries: dict[str, np.ndarray] = {}
    for name in args.datasets:
        data = load_beir(name, root=args.data_root)
        corpora[name] = encode_cached(
            embedder, [args.doc_prefix + t for t in data.doc_texts], cache_dir / f"{name}__{slug}__corpus.npy"
        )
        q = encode_cached(
            embedder, [args.query_prefix + t for t in data.query_texts], cache_dir / f"{name}__{slug}__queries-test.npy"
        )
        if q.shape[0] > args.max_queries:
            q = q[rng.choice(q.shape[0], size=args.max_queries, replace=False)]
        queries[name] = q
        print(f"{name}: {corpora[name].shape[0]} docs, {queries[name].shape[0]} queries used", flush=True)

    rows: list[dict] = []
    signal_rows: list[dict] = []
    for target in args.datasets:
        for beta in args.betas:
            net = ModernHopfieldNetwork(beta=beta, max_iter=args.max_iter, tol=args.tol)
            net.fit(corpora[target])
            trace_in = net.update(queries[target])
            traces_out = {src: net.update(queries[src]) for src in args.datasets if src != target}

            # Per-query signal values, so AUROC differences can be bootstrapped later.
            for src, trace in [(target, trace_in), *traces_out.items()]:
                for i in range(trace.state.shape[0]):
                    signal_rows.append(
                        {
                            "target": target,
                            "model": args.model,
                            "source": src,
                            "beta": beta,
                            "query_index": i,
                            "in_domain": int(src == target),
                            **{signal: float(sign * getattr(trace, attr)[i]) for signal, (attr, sign) in SIGNALS.items()},
                        }
                    )

            for signal, (attr, sign) in SIGNALS.items():
                pos = sign * getattr(trace_in, attr).astype(np.float64)
                pooled_neg = []
                for src, trace_out in traces_out.items():
                    neg = sign * getattr(trace_out, attr).astype(np.float64)
                    pooled_neg.append(neg)
                    rows.append(
                        {
                            "target": target,
                            "model": args.model,
                            "source": src,
                            "beta": beta,
                            "signal": signal,
                            "auroc": auroc(pos, neg),
                            "n_in": int(pos.size),
                            "n_out": int(neg.size),
                        }
                    )
                rows.append(
                    {
                        "target": target,
                        "model": args.model,
                        "source": "all",
                        "beta": beta,
                        "signal": signal,
                        "auroc": auroc(pos, np.concatenate(pooled_neg)),
                        "n_in": int(pos.size),
                        "n_out": int(sum(n.size for n in pooled_neg)),
                    }
                )
            pooled = {r["signal"]: r["auroc"] for r in rows if r["target"] == target and r["beta"] == beta and r["source"] == "all"}
            print(
                f"{target:<9} beta={beta:<5g} AUROC  max_sim={pooled['max_sim_query']:.3f} "
                f"-E(q)={pooled['neg_energy_query']:.3f} -E(s*)={pooled['neg_energy_state']:.3f} "
                f"-drift={pooled['neg_drift']:.3f} -entropy={pooled['neg_entropy']:.3f} max_sim_state={pooled['max_sim_state']:.3f}",
                flush=True,
            )

    df = merge_csv(out_dir / "ood_auroc.csv", rows, keys=("target", "model"))
    df = df[df["model"] == args.model]
    (out_dir / "ood_signals").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(signal_rows).to_csv(out_dir / "ood_signals" / f"{slug}.csv.gz", index=False, compression="gzip")
    print(f"\n=== Pooled AUROC (in-domain vs all other datasets), best beta per signal [{args.model}] ===")
    pooled = df[df["source"] == "all"]
    best = pooled.sort_values("auroc", ascending=False).groupby(["target", "signal"], as_index=False).first()
    print(best.pivot(index="target", columns="signal", values="auroc").round(3).to_string())


if __name__ == "__main__":
    main()
