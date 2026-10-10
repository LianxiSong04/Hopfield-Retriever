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

nDCG@10 on BEIR test splits with all-MiniLM-L6-v2 embeddings. "Best" picks the best
(beta, alpha) or (m, w) on the test set and is therefore optimistic. The last column selects
the Hopfield configuration on a random half of the queries and scores the other half,
averaged over 50 splits. Full tables with bootstrap confidence intervals are in
[results/analysis.md](results/analysis.md).

| dataset | queries | BM25 | dense | Rocchio PRF, best | Hopfield, best | Hopfield minus dense, split-half |
|---|---|---|---|---|---|---|
| SciFact | 300 | 0.686 | 0.645 | 0.642 | 0.647 | -0.003 |
| NFCorpus | 323 | 0.322 | 0.316 | 0.334 | 0.333 | +0.013 |
| ArguAna | 1406 | 0.495 | 0.502 | 0.585 | 0.596 | +0.092 |
| FiQA | 648 | 0.251 | 0.369 | 0.366 | 0.369 | -0.001 |

What the sweep shows:

1. **Hopfield retrieval behaves like pseudo-relevance feedback.** On every dataset the best
   Hopfield configuration lands within about 0.01 nDCG of the best Rocchio configuration, and
   both help or fail on the same datasets.
2. **One update step is as good as the fixed point.** The single-step variant matches the
   converged one everywhere, so the iteration itself contributes nothing measurable.
3. **Gains are dataset-specific.** On NFCorpus the gain is concentrated on queries with more
   than five relevant documents and is negative for queries with one. On ArguAna the query
   text is itself a corpus document, so feedback pulls in the titled document version of the
   query, which is a property of that dataset rather than of the method.
4. **Beta has a phase transition between 16 and 24 for these embeddings.** Below it every
   query converges to the same corpus-mean attractor and alpha = 0 retrieval scores near zero.
   Convergence is slowest right at the transition. The 12 to 16 "sweet spot" reported in the
   original project write-up sits on that edge, which explains the discontinuities in its
   heatmaps.

### Energy as an abstention signal

AUROC for separating a corpus's own test queries from the test queries of the other three
datasets, pooled, best beta per signal. Max cosine to the query is the standard
dense-retrieval signal and does not depend on beta. Full table in `results/ood_auroc.csv`.

| target corpus | max cosine (query) | -energy(query), best beta | -energy(fixed point) | 1 - drift |
|---|---|---|---|---|
| SciFact | 0.958 | 0.973 (beta 16) | 0.545 | 0.958 |
| NFCorpus | 0.821 | 0.822 (beta 64) | 0.531 | 0.822 |
| ArguAna | 1.000 | 1.000 | 0.651 | 1.000 |
| FiQA | 0.933 | 0.948 (beta 24) | 0.844 | 0.932 |

Two conclusions. The energy of the converged state carries almost no information about the
query, because the dynamics land on an attractor whatever the starting point, so it is not an
abstention signal. The energy of the query state is a soft maximum over all similarities,
equal to max cosine as beta grows and to mean cosine as beta shrinks, and at beta 16 to 24 it
is marginally better than max cosine. Cross-dataset shift is an easy setting, so the next
test is within-domain unanswerable queries, with bootstrap intervals on the AUROC.

### Sanity check

The dense baseline reproduces the published all-MiniLM-L6-v2 numbers (MTEB nDCG@10):
SciFact 0.6451 vs 64.51, NFCorpus 0.3160 vs 31.59, ArguAna 0.5023 vs 50.17. The metric and
loader code is therefore comparable with BEIR.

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
