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
| `hopfield_rag/results_io.py` | Merge rows into the result CSVs keyed by dataset and model |
| `scripts/download_beir.py` | Fetch BEIR datasets into `data/beir` |
| `scripts/run_beir_sweep.py` | Sweep BM25, dense, Rocchio and Hopfield over beta and alpha, per embedding model |
| `scripts/run_ood_abstention.py` | AUROC of energy vs max-cosine, in-domain vs foreign-dataset queries |
| `scripts/run_unanswerable.py` | AUROC within one domain: queries whose relevant documents were removed |
| `scripts/critical_beta.py` | Observed critical beta against the corpus nearest-neighbour cosine |
| `scripts/analyze_results.py` | Paired bootstrap CIs, split-half selection, phase-transition table |
| `scripts/make_figures.py` | Paper figures from the result CSVs |
| `tests/` | Unit tests for metrics, dynamics and baselines |

## Setup

Python 3.12. A GPU is optional; MiniLM embeds the four default corpora in a few minutes on CPU.

```bash
pip install -r requirements.txt
```

```bash
python scripts/download_beir.py --datasets scifact nfcorpus arguana fiqa scidocs trec-covid
```

## Run the experiments

Retrieval sweep (writes `results/beir_summary.csv` and `results/perquery/<dataset>__<model>.csv.gz`).
The default model is all-MiniLM-L6-v2; a second model takes `--model` and, for instruction-style
encoders, `--query-prefix`:

```bash
python scripts/run_beir_sweep.py --datasets scifact nfcorpus arguana fiqa scidocs trec-covid
```

```bash
python scripts/run_beir_sweep.py --datasets scifact nfcorpus arguana fiqa scidocs trec-covid --model BAAI/bge-base-en-v1.5 --query-prefix "Represent this sentence for searching relevant passages: "
```

Cross-dataset abstention (writes `results/ood_auroc.csv`):

```bash
python scripts/run_ood_abstention.py --datasets scifact nfcorpus arguana fiqa scidocs trec-covid
```

Within-domain abstention (writes `results/unanswerable_auroc.csv`). NFCorpus queries share
most of their relevant documents, so it uses a 10% unanswerable fraction instead of 50%:

```bash
python scripts/run_unanswerable.py --datasets scifact arguana fiqa scidocs trec-covid
```

```bash
python scripts/run_unanswerable.py --datasets nfcorpus --unanswerable-frac 0.1
```

Critical beta against corpus geometry (writes `results/critical_beta.csv`), the analysis with
paired bootstrap confidence intervals and split-half config selection (writes
`results/analysis.md`), and the figures (writes `results/figures/`):

```bash
python scripts/critical_beta.py
```

```bash
python scripts/analyze_results.py
```

```bash
python scripts/make_figures.py
```

Tests:

```bash
python -m pytest -q
```

## Results

nDCG@10 on BEIR test splits, two embedding models, beta grid 1 to 256, alpha grid 0 to 1.
"Best" picks the best (beta, alpha) or (m, w) on the test set and is therefore optimistic.
The split-half columns select the configuration on a random half of the queries and score
the other half, averaged over 50 splits; those are the honest numbers. Full tables with
paired bootstrap confidence intervals are in [results/analysis.md](results/analysis.md).

| dataset | queries | model | BM25 | dense | Rocchio, best | Hopfield, best | Hopfield minus dense, split-half | Rocchio minus dense, split-half |
|---|---|---|---|---|---|---|---|---|
| SciFact | 300 | MiniLM | 0.686 | 0.645 | 0.642 | 0.647 | -0.004 | -0.009 |
| SciFact | 300 | bge-base | 0.686 | 0.740 | 0.745 | 0.749 | +0.005 | -0.001 |
| NFCorpus | 323 | MiniLM | 0.322 | 0.316 | 0.334 | 0.333 | +0.012 | +0.016 |
| NFCorpus | 323 | bge-base | 0.322 | 0.374 | 0.383 | 0.383 | +0.006 | +0.008 |
| ArguAna | 1406 | MiniLM | 0.495 | 0.502 | 0.585 | 0.596 | +0.093 | +0.083 |
| ArguAna | 1406 | bge-base | 0.495 | 0.639 | 0.698 | 0.703 | +0.061 | +0.059 |
| FiQA | 648 | MiniLM | 0.251 | 0.369 | 0.366 | 0.369 | -0.002 | -0.004 |
| FiQA | 648 | bge-base | 0.251 | 0.406 | 0.410 | 0.408 | -0.001 | +0.002 |
| SciDocs | 1000 | MiniLM | 0.158 | 0.216 | 0.221 | 0.222 | +0.005 | +0.001 |
| SciDocs | 1000 | bge-base | 0.158 | 0.217 | 0.223 | 0.221 | +0.003 | +0.003 |
| TREC-COVID | 50 | MiniLM | 0.621 | 0.472 | 0.484 | 0.484 | -0.017 | -0.008 |
| TREC-COVID | 50 | bge-base | 0.621 | 0.781 | 0.819 | 0.819 | +0.028 | +0.021 |

What the sweep shows:

1. **Hopfield retrieval behaves like pseudo-relevance feedback.** On all twelve
   dataset-model pairs the best Hopfield configuration lands within 0.01 nDCG@10 of the best
   Rocchio configuration, and their per-query gains against dense correlate at 0.84 to 0.91
   wherever either method moves the needle. Soft feedback beats hard Rocchio by a small,
   significant margin on ArguAna with MiniLM (+0.011, CI +0.005 to +0.018) and SciFact with
   bge (+0.004, CI +0.001 to +0.008); elsewhere the paired difference includes zero.
2. **One update step is as good as the fixed point.** The single-step variant matches the
   converged one everywhere, so the iteration itself contributes nothing measurable.
3. **Gains are dataset properties.** ArguAna's gain comes from the query appearing in the
   corpus as a titled document. NFCorpus's gain is concentrated on queries with more than
   five relevant documents and is negative for queries with one. SciFact, FiQA and SciDocs
   show nothing beyond noise, and TREC-COVID has only 50 queries.
4. **Beta has a sharp phase transition whose location depends on the encoder.** Below it
   every query converges to the same corpus-mean attractor and alpha = 0 retrieval scores
   near zero; convergence is slowest at the transition; above it attractors are local.
   For MiniLM the transition is at beta 15 to 34, for bge-base at 27 to 65, because bge
   embeddings are far more anisotropic (mean pairwise cosine 0.5 to 0.6 against 0.06 to
   0.2). With unit-norm memories the separation is Delta = 1 minus the mean
   nearest-neighbour cosine, and log(1/Delta) predicts the observed log critical beta with
   r = 0.88 over the twelve pairs (`results/critical_beta.csv`). The 12 to 16 "sweet spot"
   in the original project write-up sits on MiniLM's transition edge, which explains the
   discontinuities in its heatmaps. A beta grid that stops at 64 under-serves bge: its best
   configurations sit at 128 to 256.

### Energy as an abstention signal

AUROC for separating a corpus's own test queries from the test queries of the other five
datasets, pooled. Max cosine to the query is the standard dense-retrieval signal and does
not depend on beta. The difference column is AUROC(-energy of the query) minus AUROC(max
cosine) with a 95% bootstrap interval over queries (`scripts/analyze_abstention.py`); the
beta is the one that maximises the signal on the same data, so the differences are slightly
optimistic. Full tables in `results/ood_auroc.csv` and `results/abstention_ci.csv`.

| target corpus | MiniLM max cosine | MiniLM -energy(query), beta | MiniLM difference [95% CI] | bge max cosine | bge -energy(query), beta | bge difference [95% CI] |
|---|---|---|---|---|---|---|
| SciFact | 0.962 | 0.975 (16) | +0.013 [+0.004, +0.021] | 0.945 | 0.946 (64) | +0.001 [-0.002, +0.003] |
| NFCorpus | 0.850 | 0.851 (64) | +0.002 [-0.000, +0.003] | 0.875 | 0.876 (128) | +0.001 [-0.000, +0.003] |
| ArguAna | 1.000 | 1.000 | 0 | 1.000 | 1.000 | 0 |
| FiQA | 0.952 | 0.964 (24) | +0.012 [+0.007, +0.016] | 0.929 | 0.930 (128) | +0.001 [+0.000, +0.002] |
| SciDocs | 0.956 | 0.989 (16) | +0.032 [+0.026, +0.040] | 0.985 | 0.992 (32) | +0.007 [+0.004, +0.011] |
| TREC-COVID | 0.995 | 1.000 (16) | +0.005 [+0.002, +0.007] | 0.975 | 0.996 (24) | +0.021 [+0.010, +0.036] |

The energy of the converged state is far worse than max cosine everywhere: its AUROC is
0.52 to 0.89, which is 0.11 to 0.46 below max cosine with every interval clear of zero. The
dynamics land on an attractor whatever the starting point, so the fixed point forgets where
the query was. The energy of the query state is a soft maximum over all similarities, equal
to max cosine as beta grows and to mean cosine as beta shrinks. It is marginally but
significantly better than max cosine on three of six corpora for MiniLM and two of six for
bge, and its best beta sits near each encoder's critical beta (16 to 24 for MiniLM, 24 to 128
for bge). The gain is largest where max cosine is weakest, SciDocs for MiniLM and TREC-COVID
for bge.

### Within-domain unanswerable queries

Cross-dataset shift is easy. The harder test removes every document relevant to a random
subset of a corpus's own queries and asks whether a signal can tell those queries from the
rest (`scripts/run_unanswerable.py`, 5 random splits, beta grid 1 to 64, 50% of queries made
unanswerable except NFCorpus at 10% because its queries share most relevant documents).
Mean AUROC over splits at each signal's best beta:

| dataset | max cosine, MiniLM | -energy(query), MiniLM | -energy(fixed point), MiniLM | max cosine, bge | -energy(query), bge | -energy(fixed point), bge |
|---|---|---|---|---|---|---|
| SciFact | 0.659 | 0.654 | 0.521 | 0.708 | 0.689 | 0.516 |
| NFCorpus | 0.577 | 0.577 | 0.556 | 0.598 | 0.587 | 0.517 |
| ArguAna | 0.555 | 0.554 | 0.507 | 0.635 | 0.620 | 0.507 |
| FiQA | 0.614 | 0.609 | 0.520 | 0.603 | 0.573 | 0.512 |
| SciDocs | 0.541 | 0.542 | 0.530 | 0.526 | 0.520 | 0.512 |
| TREC-COVID | 0.609 | 0.614 | 0.614 | 0.731 | 0.652 | 0.639 |

This is a null result. No Hopfield-derived signal beats max cosine within domain, the
fixed-point energy stays at chance, and max cosine itself is weak (0.53 to 0.73). The
standard deviation over splits is 0.01 to 0.07 (`results/unanswerable_auroc.csv`), and
TREC-COVID has only 25 queries per group. Detecting that a corpus lacks the answer needs a
reference distribution, not the absolute energy.

### Sanity check

The dense baseline matches the MTEB leaderboard nDCG@10 for both encoders to the second
decimal on every dataset (MiniLM: SciFact 0.645, NFCorpus 0.316, ArguAna 0.502, FiQA 0.369,
SciDocs 0.216, TREC-COVID 0.472; bge-base: 0.740, 0.374, 0.639, 0.406, 0.217, 0.781). The
metric and loader code is therefore comparable with BEIR. Re-check against the current
leaderboard before quoting these in a paper.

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
