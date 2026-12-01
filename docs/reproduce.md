# Reproducing the paper and using the code

Every table, figure and in-text number in the paper is generated from the CSVs in `results/`
by `scripts/make_paper_assets.py`. This page gives the full pipeline that produces those CSVs,
the layout of the repository, and the command-line tool for trying the retriever on your own
documents.

## Setup

Python 3.12. A GPU is optional and only speeds up encoding the corpora once.

```bash
pip install -r requirements.txt
```

```bash
python scripts/download_beir.py --datasets scifact nfcorpus arguana fiqa scidocs trec-covid
```

## Reproduce the paper

The steps below regenerate everything from scratch, in order. With cached embeddings the whole
pipeline takes a few hours on a laptop, and TREC-COVID (171k documents) dominates.

Retrieval sweeps, one per encoder (they write `results/beir_summary.csv` and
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

Paper assets and PDF. The asset script prints a list of `CHECK` lines. Each one is an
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

The dense baseline reproduces the published MTEB scores for both encoders to within 0.31
points. `results/published_mteb.csv` records the published values and their sources.

## Repository layout

| Path | Role |
|---|---|
| `hopfield_rag/hopfield.py` | Batched Hopfield update, fixed-point trace (energy, drift, entropy, iterations), multi-alpha scoring |
| `hopfield_rag/baselines.py` | Dense cosine, Rocchio feedback in embedding space, BM25 (bm25s) |
| `hopfield_rag/metrics.py` | nDCG@k, Recall@k, MRR@10 (TREC/pytrec_eval conventions), AUROC |
| `hopfield_rag/beir_data.py` | BEIR loader for the Hugging Face parquet layout |
| `hopfield_rag/encode_cache.py`, `results_io.py` | Embedding cache; merging rows into result CSVs |
| `hopfield_rag/{chunking,embedder,index,pipeline,cli}.py` | A small ingest-and-ask pipeline built on the retriever |
| `scripts/download_beir.py` | Fetch BEIR datasets into `data/beir` |
| `scripts/run_beir_sweep.py` | Sweep BM25, dense, Rocchio and Hopfield over β and α, per encoder |
| `scripts/state_collapse.py` | Label-free order parameters of the β transition on a fine grid |
| `scripts/critical_beta.py` | Critical β against corpus geometry and the equidistant-pattern threshold |
| `scripts/run_ood_abstention.py` | Cross-domain abstention: energy against max cosine |
| `scripts/run_unanswerable.py` | Within-domain abstention: queries whose relevant documents were removed |
| `scripts/analyze_results.py` | Paired bootstrap intervals, held-out selection, matched-configuration agreement |
| `scripts/analyze_abstention.py` | Bootstrap intervals and held-out β selection for the abstention signals |
| `scripts/arguana_check.py` | Diagnostic for where the ArguAna gain comes from |
| `scripts/make_paper_assets.py` | Tables, figures and in-text numbers of the paper, with consistency checks |
| `scripts/make_figures.py` | Exploratory figures in `results/figures` |
| `results/` | Summary CSVs behind every number in the paper |
| `paper/` | LaTeX source, bibliography, generated tables and figures, and the compiled PDF |
| `tests/` | Unit tests for metrics, dynamics and baselines |

## Using the retriever on your own documents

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
