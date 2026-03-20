# Modern Hopfield RAG (Python)

This project implements a lightweight Retrieval-Augmented Generation (RAG) pipeline where retrieval is performed by a **Modern Hopfield Network** over chunk embeddings.

## What it does

- Ingests text/markdown files
- Splits into chunks
- Embeds chunks with dense sentence embeddings
- Stores chunk embeddings as Hopfield memories
- Retrieves relevant chunks using iterative Hopfield associative updates

## Install

```bash
pip install -r requirements.txt
```

## Build an index

```bash
python -m hopfield_rag.cli ingest docs/a.txt docs/b.md --index-path .rag/index.pkl
```

## Ask questions

```bash
python -m hopfield_rag.cli ask "What does the system do?" --index-path .rag/index.pkl --top-k 3
```

## Ask with a Local Hugging Face LLM

Use a local/cached Transformers model (or let it download once):

```bash
python scripts/ask_local_hf.py "Summarize NeRF in plain language" --index-path .rag/index.pkl --top-k 3 --model google/flan-t5-small
```

Example with a causal model:

```bash
python scripts/ask_local_hf.py "Explain positional encoding" --index-path .rag/index.pkl --model distilgpt2 --temperature 0.7
```

## Run retrieval tests

```bash
python scripts/evaluate_retrieval.py --input sample_doc.txt
```

The script prints PASS/FAIL for several in-domain queries and one out-of-domain sanity check.

## Notes

- This is a local baseline implementation for experimentation.
- The default embedding model is `sentence-transformers/all-MiniLM-L6-v2`.
- The default Hopfield `beta` is tuned to `8.0` for dense embeddings.
- You can plug an LLM in `hopfield_rag/pipeline.py` for generation over retrieved context.
