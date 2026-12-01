# Hopfield-Retriever: what does a Modern Hopfield Network buy you as a retriever?

Retrieval where the vector index is replaced by a **Modern Hopfield Network** (Ramsauer et
al., 2021): the query is iterated to a fixed point of the Hopfield update over the stored
document embeddings, and documents are ranked by a blend of similarity to that fixed point and
to the raw query. This repository evaluates that idea against proper baselines and contains
the paper that reports the result.

**Paper:** [paper/main.pdf](paper/main.pdf) (source in [paper/main.tex](paper/main.tex)).
Every table, figure and in-text number in it is generated from the CSVs in `results/` by
`scripts/make_paper_assets.py`.

This is the retrieval half of the project *Associative Long-Term Memory in LLMs via Modern
Hopfield Networks and Representation Engineering* (Henson Li, Lianxi Song).

## Findings

Six BEIR datasets (SciFact, NFCorpus, ArguAna, FiQA, SCIDOCS, TREC-COVID), two encoders
(all-MiniLM-L6-v2 and bge-base-en-v1.5), baselines BM25, dense cosine and Rocchio
pseudo-relevance feedback.

1. **Hopfield retrieval is soft relevance feedback.** One Hopfield update followed by
   query-blended scoring ranks documents exactly as a Rocchio step with softmax weights.
   Empirically it gains only where Rocchio gains, the best configurations of the two are within
   1.1 nDCG@10 points on all twelve dataset-encoder pairs, and iterating to the fixed point is
   no better than one step.
2. **The inverse temperature beta has a sharp transition.** Below a critical beta every query
   converges to the same state, close to the corpus mean, and ranking by the attractor is
   useless. The critical beta is 11 to 30 for MiniLM and 26 to 65 for BGE, and lies within a
   factor of about two of 5.6 / Delta, where Delta is one minus the mean nearest-neighbour
   cosine of the corpus.
3. **Energy is not an abstention signal.** The energy of the fixed point is far worse than max
   cosine at separating in-domain from foreign queries. The energy of the query is a smoothed
   max similarity that beats max cosine by at most 0.034 AUROC across domains and not at all
   within a domain.

nDCG@10 (x100) on the BEIR test sets. The two right-hand columns are the change over dense
retrieval when the configuration is chosen on a random half of the queries and scored on the
other half (mean over 50 splits), which avoids tuning on the test set.

| dataset | encoder | BM25 | dense | Rocchio, held-out | Hopfield, held-out |
|---|---|---|---|---|---|
| SciFact | MiniLM | 68.6 | 64.5 | -0.4 | -0.4 |
| SciFact | BGE | 68.6 | 74.0 | -0.1 | +0.5 |
| NFCorpus | MiniLM | 32.2 | 31.6 | +1.6 | +1.2 |
| NFCorpus | BGE | 32.2 | 37.4 | +0.8 | +0.6 |
| ArguAna | MiniLM | 49.5 | 50.2 | +8.3 | +9.3 |
| ArguAna | BGE | 49.5 | 63.9 | +5.9 | +6.1 |
| FiQA | MiniLM | 25.1 | 36.9 | -0.2 | -0.2 |
| FiQA | BGE | 25.1 | 40.6 | +0.2 | -0.1 |
| SCIDOCS | MiniLM | 15.8 | 21.6 | +0.1 | +0.5 |
| SCIDOCS | BGE | 15.8 | 21.7 | +0.3 | +0.3 |
| TREC-COVID | MiniLM | 62.1 | 47.2 | -0.8 | -1.7 |
| TREC-COVID | BGE | 62.1 | 78.1 | +2.1 | +2.8 |

The dense baseline reproduces the published MTEB scores for both encoders to within 0.31
points (`results/published_mteb.csv` records the published values and their sources).
The paper has the confidence intervals, the abstention tables and the figures.

## Method in one paragraph

Memories `m_i` and the query `q` are unit-norm sentence embeddings. One Hopfield update is

    s <- normalize( softmax(beta * M s)^T M )

iterated from `s = q` until `||s_{t+1} - s_t|| < tol`. Documents are scored by

    score_i = (1 - alpha) * cos(m_i, s*) + alpha * cos(m_i, q)

so `alpha = 1` is plain dense retrieval and `alpha = 0` ranks by the attractor alone. Because
the score is linear in `m_i`, it equals `cos(m_i, alpha q + (1 - alpha) s*)` up to scale, which
is Rocchio feedback with a softmax-weighted centroid. The energy of a state is

    E(s) = -(1/beta) log sum_i exp(beta * m_i . s) + 1/2 s.s + (1/beta) log N + 1/2

## Layout

| Path | Role |
|---|---|
| `hopfield_rag/hopfield.py` | Batched Hopfield update, fixed-point trace (energy, drift, entropy, iterations), multi-alpha scoring |
| `hopfield_rag/baselines.py` | Dense cosine, Rocchio PRF in embedding space, BM25 (bm25s) |
| `hopfield_rag/metrics.py` | nDCG@k, Recall@k, MRR@10 (TREC/pytrec_eval conventions), AUROC |
| `hopfield_rag/beir_data.py` | BEIR loader for the Hugging Face parquet layout |
| `hopfield_rag/encode_cache.py`, `results_io.py` | Embedding cache; merging rows into result CSVs |
| `hopfield_rag/{chunking,embedder,index,pipeline,cli}.py` | The original ingest/ask pipeline |
| `scripts/download_beir.py` | Fetch BEIR datasets into `data/beir` |
| `scripts/run_beir_sweep.py` | Sweep BM25, dense, Rocchio and Hopfield over beta and alpha, per encoder |
| `scripts/state_collapse.py` | Label-free order parameters of the beta transition on a fine grid |
| `scripts/critical_beta.py` | Critical beta against corpus geometry and the equidistant-pattern threshold |
| `scripts/run_ood_abstention.py` | Cross-domain abstention: energy vs max cosine |
| `scripts/run_unanswerable.py` | Within-domain abstention: queries whose relevant documents were removed |
| `scripts/analyze_results.py` | Paired bootstrap CIs, held-out (split-half) selection, matched-configuration agreement |
| `scripts/analyze_abstention.py` | Bootstrap CIs and held-out beta selection for the abstention signals |
| `scripts/arguana_check.py` | Diagnostic for where the ArguAna gain comes from |
| `scripts/make_paper_assets.py` | Tables, figures and in-text numbers of the paper, with consistency checks |
| `scripts/make_figures.py` | Exploratory figures in `results/figures` |
| `paper/` | LaTeX source, bibliography, generated assets and the compiled PDF |
| `tests/` | Unit tests for metrics, dynamics and baselines |

## Setup

Python 3.12. A GPU is optional; it only speeds up encoding the corpora once.

```bash
pip install -r requirements.txt
```

```bash
python scripts/download_beir.py --datasets scifact nfcorpus arguana fiqa scidocs trec-covid
```

## Reproduce the paper

The steps below regenerate everything from scratch, in order. With cached embeddings the
whole pipeline takes a few hours on a laptop; TREC-COVID (171k documents) dominates.

Retrieval sweeps, one per encoder (write `results/beir_summary.csv` and
`results/perquery/`):

```bash
python scripts/run_beir_sweep.py --datasets scifact nfcorpus arguana fiqa scidocs trec-covid --betas 1 2 4 8 12 16 24 32 64 128 256
```

```bash
python scripts/run_beir_sweep.py --datasets scifact nfcorpus arguana fiqa scidocs trec-covid --betas 1 2 4 8 12 16 24 32 64 128 256 --model BAAI/bge-base-en-v1.5 --query-prefix "Represent this sentence for searching relevant passages: "
```

Cross-domain abstention, one per encoder (add the `--model` and `--query-prefix` arguments
above for BGE):

```bash
python scripts/run_ood_abstention.py --datasets scifact nfcorpus arguana fiqa scidocs trec-covid --betas 1 2 4 8 12 16 24 32 64 128 256
```

Within-domain abstention, one pair of runs per encoder. NFCorpus queries share most of their
relevant documents, so it uses a 10% unanswerable fraction instead of 50%:

```bash
python scripts/run_unanswerable.py --datasets scifact arguana fiqa scidocs trec-covid --betas 1 4 8 16 24 32 64 128 256
```

```bash
python scripts/run_unanswerable.py --datasets nfcorpus --unanswerable-frac 0.1 --betas 1 4 8 16 24 32 64 128 256
```

Dynamics and analyses:

```bash
python scripts/state_collapse.py
```

```bash
python scripts/critical_beta.py
```

```bash
python scripts/analyze_results.py
```

```bash
python scripts/analyze_abstention.py
```

```bash
python scripts/arguana_check.py
```

Paper assets and PDF. The asset script prints a list of `CHECK` lines; each one is an
assumption the prose makes about the data, and a `FAIL` means the text must be revised.

```bash
python scripts/make_paper_assets.py
```

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Tests:

```bash
python -m pytest -q
```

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
