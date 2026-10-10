from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class BeirDataset:
    name: str
    doc_ids: list[str]
    doc_texts: list[str]
    query_ids: list[str]
    query_texts: list[str]
    qrels: dict[str, dict[str, int]]


def _read_parquet_dir(path: Path) -> pd.DataFrame:
    files = sorted(path.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {path}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_beir(name: str, root: str | Path = "data/beir", split: str = "test") -> BeirDataset:
    """Load a BEIR dataset from the Hugging Face parquet layout (BeIR/<name>, BeIR/<name>-qrels).

    Document text is title + " " + body, as in the BEIR evaluation code.  Only queries that
    have judgements in the requested split are returned.
    """
    root = Path(root)
    corpus = _read_parquet_dir(root / name / "corpus")
    queries = _read_parquet_dir(root / name / "queries")
    qrels_df = pd.read_csv(root / f"{name}-qrels" / f"{split}.tsv", sep="\t", dtype=str)
    qrels_df["score"] = qrels_df["score"].astype(int)

    qrels: dict[str, dict[str, int]] = {}
    for qid, did, score in qrels_df[["query-id", "corpus-id", "score"]].itertuples(index=False):
        qrels.setdefault(str(qid), {})[str(did)] = int(score)

    titles = corpus["title"].fillna("").astype(str)
    bodies = corpus["text"].fillna("").astype(str)
    doc_texts = [(t + " " + b).strip() for t, b in zip(titles, bodies)]
    doc_ids = corpus["_id"].astype(str).tolist()

    queries = queries[queries["_id"].astype(str).isin(qrels.keys())]
    query_ids = queries["_id"].astype(str).tolist()
    query_texts = queries["text"].fillna("").astype(str).tolist()

    return BeirDataset(
        name=name,
        doc_ids=doc_ids,
        doc_texts=doc_texts,
        query_ids=query_ids,
        query_texts=query_texts,
        qrels=qrels,
    )
