# Hopfield-RAG: Modern Hopfield retrieval, evaluated against dense, BM25 and PRF

Retrieval where the vector index is replaced by a **Modern Hopfield Network** (Ramsauer et
al., 2021): the query is iterated to a fixed point of the Hopfield update over the stored
chunk or document embeddings, and documents are ranked by a blend of similarity to that
fixed point and to the raw query.

This repository is the retrieval half of *Associative Long-Term Memory in LLMs via Modern
Hopfield Networks and Representation Engineering* (Henson Li, Lianxi Song). It now also
contains a BEIR evaluation harness with proper baselines, used to answer two questions:

1. When, if ever, does Hopfield retrieval beat plain dense retrieval, and how does it compare
   with classic pseudo-relevance feedback (Rocchio) in embedding space?
2. Is the Hopfield **energy** at the fixed point a better out-of-distribution (abstention)
   signal than the standard max-cosine score?

## Method in one paragraph

Memories `m_i` and the query `q` are unit-norm sentence embeddings. One Hopfield update is

    s <- normalize( softmax(beta * M s)^T M )

iterated from `s = q` until `||s_{t+1} - s_t|| < tol`. Documents are scored by

    score_i = (1 - alpha) * cos(m_i, s*) + alpha * cos(m_i, q)

so `alpha = 1` is plain dense retrieval and `alpha = 0` ranks by the attractor alone. The
update is softmax-weighted pseudo-relevance feedback: Rocchio with a soft top-m instead of a
hard one, iterated to convergence. The energy of a state (Ramsauer et al., eq. 3) is

    E(s) = -(1/beta) log sum_i exp(beta * m_i . s) + 1/2 s.s + (1/beta) log N + 1/2

and is lower when `s` sits close to stored patterns. `beta` controls a phase transition: below
a critical value the only attractor is the corpus mean (all queries converge to the same
state), above it attractors are local.

## Layout

| Path | Role |
|---|---|
| `hopfield_rag/hopfield.py` | Batched Hopfield update, fixed-point trace (energy, drift, entropy, iterations), multi-alpha scoring |
| `hopfield_rag/baselines.py` | Dense cosine, Rocchio PRF in embedding space, BM25 (bm25s) |
| `hopfield_rag/metrics.py` | nDCG@k, Recall@k, MRR@10 (TREC/pytrec_eval conventions), AUROC |
| `hopfield_rag/beir_data.py` | BEIR loader for the Hugging Face parquet layout |
| `hopfield_rag/encode_cache.py` | On-disk cache of corpus and query embeddings |
| `hopfield_rag/{chunking,embedder,index,pipeline,cli}.py` | The original ingest/ask pipeline |
| `scripts/download_beir.py` | Fetch BEIR datasets into `data/beir` |
| `scripts/run_beir_sweep.py` | Sweep BM25, dense, Rocchio and Hopfield over beta and alpha |
| `scripts/run_ood_abstention.py` | AUROC of energy vs max-cosine for in-domain vs foreign queries |
| `scripts/analyze_results.py` | Paired bootstrap CIs, split-half selection, phase-transition table |
| `tests/` | Unit tests for metrics, dynamics and baselines |

## Setup

Python 3.12. A GPU is optional; MiniLM embeds the four default corpora in a few minutes on CPU.

```bash
pip install -r requirements.txt
```

```bash
python scripts/download_beir.py --datasets scifact nfcorpus arguana fiqa
```

## Run the experiments

Retrieval sweep (writes `results/beir_summary.csv` and `results/perquery/<dataset>.csv.gz`):

```bash
python scripts/run_beir_sweep.py --datasets scifact nfcorpus arguana fiqa
```

Out-of-distribution abstention (writes `results/ood_auroc.csv`):

```bash
python scripts/run_ood_abstention.py --datasets scifact nfcorpus arguana fiqa
```

Analysis with paired bootstrap confidence intervals and split-half config selection
(writes `results/analysis.md`):

```bash
python scripts/analyze_results.py
```

Tests:

```bash
python -m pytest -q
```

## Results

See [results/analysis.md](results/analysis.md) for the full tables. Headline numbers are
summarised in the section below once a sweep has been run.

### Sanity check

The dense baseline reproduces the published all-MiniLM-L6-v2 numbers (MTEB nDCG@10):
SciFact 0.6451 vs 64.51, NFCorpus 0.3160 vs 31.59. The metric and loader code is therefore
comparable with BEIR.

## Original pipeline

Build an index and ask questions with the Hopfield retriever:

```bash
python -m hopfield_rag.cli ingest docs/a.txt docs/b.md --index-path .rag/index.pkl
```

```bash
python -m hopfield_rag.cli ask "What does the system do?" --index-path .rag/index.pkl --top-k 3
```

Ask with a local Hugging Face model over the retrieved context:

```bash
python scripts/ask_local_hf.py "Summarize NeRF in plain language" --index-path .rag/index.pkl --top-k 3 --model google/flan-t5-small
```

The Frankenstein retrieval dump used in the report is still available:

```bash
python scripts/evaluate_retrieval.py --input sample_doc.txt
```
