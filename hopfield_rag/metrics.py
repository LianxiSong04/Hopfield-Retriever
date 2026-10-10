from __future__ import annotations

import math

import numpy as np

Qrels = dict[str, dict[str, int]]
Run = dict[str, list[str]]


def evaluate_run(
    run: Run,
    qrels: Qrels,
    ks: tuple[int, ...] = (10, 100),
    ignore_identical_ids: bool = True,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """TREC-style retrieval metrics with linear nDCG gain, matching pytrec_eval / BEIR.

    `run` maps a query id to its ranked list of document ids.  Queries are scored if they appear
    in both `run` and `qrels` and have at least one positively judged document.  With
    `ignore_identical_ids` a document whose id equals the query id is dropped first (BEIR does
    this for ArguAna and Quora, where the query text is also in the corpus).

    Returns (mean metrics, per-query metrics).
    """
    per_query: dict[str, dict[str, float]] = {}
    for qid, ranked in run.items():
        rels = qrels.get(qid)
        if not rels:
            continue
        relevant = {doc: rel for doc, rel in rels.items() if rel > 0}
        if not relevant:
            continue
        if ignore_identical_ids:
            ranked = [doc for doc in ranked if doc != qid]

        ideal = sorted(relevant.values(), reverse=True)
        metrics: dict[str, float] = {"n_relevant": float(len(relevant))}
        for k in ks:
            top = ranked[:k]
            dcg = sum(relevant.get(doc, 0) / math.log2(i + 2) for i, doc in enumerate(top))
            idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal[:k]))
            metrics[f"ndcg@{k}"] = dcg / idcg if idcg > 0 else 0.0
            metrics[f"recall@{k}"] = sum(1 for doc in top if doc in relevant) / len(relevant)
        reciprocal_rank = 0.0
        for i, doc in enumerate(ranked[:10]):
            if doc in relevant:
                reciprocal_rank = 1.0 / (i + 1)
                break
        metrics["mrr@10"] = reciprocal_rank
        per_query[qid] = metrics

    if not per_query:
        return {"n_queries": 0.0}, per_query
    keys = next(iter(per_query.values())).keys()
    mean = {key: float(np.mean([m[key] for m in per_query.values()])) for key in keys}
    mean["n_queries"] = float(len(per_query))
    return mean, per_query


def auroc(positive_scores: np.ndarray, negative_scores: np.ndarray) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic (ties get half credit).

    Higher scores are expected for the positive class.
    """
    from scipy.stats import rankdata

    pos = np.asarray(positive_scores, dtype=np.float64)
    neg = np.asarray(negative_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos, neg]))
    u = ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2.0
    return float(u / (pos.size * neg.size))
