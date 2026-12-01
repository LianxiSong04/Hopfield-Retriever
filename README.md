# What Does a Modern Hopfield Network Buy You as a Retriever?

Modern Hopfield Networks (Ramsauer et al., 2021) are often proposed as a drop-in for the
retrieval step of retrieval-augmented generation: store the document embeddings as memories,
iterate the Hopfield update from the query, and rank documents by similarity to the state it
converges to. This repository measures what that adds over plain cosine search, on six BEIR
datasets with two sentence encoders, against BM25, dense retrieval and Rocchio feedback.

**Short answer: a relevance-feedback step with an interpretable temperature, not a new
retrieval capability.**

The full study is in the paper: [paper/main.pdf](paper/main.pdf).

## The retriever

Document embeddings are the rows of M and q is the query embedding, all unit-norm. The state
starts at the query and is updated with inverse temperature β:

```math
s_{t+1} = \mathrm{nrm}\big(M^{\top}\,\mathrm{softmax}(\beta M s_t)\big), \qquad \mathrm{nrm}(x) = x / \lVert x \rVert
```

Documents are then ranked by a blend of similarity to the converged state s\* and to the query:

```math
\mathrm{score}_i = (1-\alpha)\, m_i^{\top} s^{*} + \alpha\, m_i^{\top} q
```

With α = 1 this is plain dense retrieval, and with α = 0 it ranks by the attractor alone.

## Findings

### 1. Hopfield retrieval is Rocchio feedback with softmax weights

One update followed by the blended score ranks documents exactly as a Rocchio feedback step
whose centroid weights every document by a softmax. The data agree: the best Hopfield and best
Rocchio configurations are within 1.1 nDCG@10 points on all twelve dataset-encoder
pairs, and iterating to the fixed point is no better than a single step. The gain over dense
retrieval is large only on ArguAna, where 92% of queries have a titled copy of
themselves in the corpus.

| Dataset | Dense, MiniLM | Rocchio | Hopfield | Dense, BGE | Rocchio | Hopfield |
|:--|--:|--:|--:|--:|--:|--:|
| SciFact | 64.5 | −0.4 | −0.4 | 74.0 | −0.1 | +0.5 |
| NFCorpus | 31.6 | **+1.6** | **+1.2** | 37.4 | **+0.8** | **+0.6** |
| ArguAna | 50.2 | **+8.3** | **+9.3** | 63.9 | **+5.9** | **+6.1** |
| FiQA | 36.9 | −0.2 | −0.2 | 40.6 | +0.2 | −0.1 |
| SCIDOCS | 21.6 | +0.1 | **+0.5** | 21.7 | +0.3 | +0.3 |
| TREC-COVID | 47.2 | −0.8 | −1.7 | 78.1 | +2.1 | **+2.8** |

Change in nDCG@10 (×100) over dense retrieval, with the configuration chosen on half of the
queries and scored on the other half. Bold: positive in at least 95% of 50 random splits.

![Per-query gains of Hopfield retrieval against Rocchio feedback, and the critical temperature against corpus separation](paper/figures/fig_equivalence.png)

*(a, b) Per-query change in nDCG@10 over dense retrieval, Hopfield against Rocchio. Each point
is a query. (c) The critical β<sub>c</sub> of finding 2 against the separation Δ, with the
line 5.6 / Δ.*

### 2. The temperature has a sharp transition

Below a critical β<sub>c</sub> every query converges to the same state, close to the corpus
mean, and ranking by it is useless. Above it the attractors are local. β<sub>c</sub> is
11 to 30 for MiniLM and 26 to 65 for
BGE, and lies within a factor of 2.2 of 5.6 / Δ, where Δ is one minus the
mean nearest-neighbour cosine of the corpus. A β grid that works for one encoder can sit
entirely below the transition of another.

![Overlap of converged states and attractor-only nDCG@10 against beta for six datasets and two encoders](paper/figures/fig_transition.png)

*Top: overlap between the converged states of different queries, where 1 means every query
reaches the same state. Bottom: nDCG@10 when ranking by the attractor alone, relative to dense
retrieval (grey line).*

### 3. Energy does not tell you when to abstain

At telling a corpus's own queries from foreign ones, the energy of the fixed point is
0.11 to 0.46 AUROC worse than the maximum cosine between the query and
any document. The energy of the query is a smoothed maximum similarity: it beats max cosine by
at most 0.034 AUROC across domains, and not at all when the question is whether an
in-domain query has an answer in the corpus.

## In practice

- **Use one update.** Iterating to the fixed point costs more and gains nothing.
- **Set β from the corpus.** Take Δ as one minus the mean nearest-neighbour cosine and search β
  from a few times 5.6 / Δ upwards.
- **Expect what Rocchio feedback would give you**, on the same datasets and of the same size.
- **Abstain on max cosine.** The energy adds little or nothing to it.

The study covers two encoders and six English datasets with a parameter-free retriever. The
paper has the confidence intervals, the abstention tables, the remaining figures and the
limitations.

## Using the code

Python 3.12. A GPU is optional and only speeds up encoding the corpora.

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q
```

The full pipeline, from downloading BEIR to building the PDF, is in
[docs/reproduce.md](docs/reproduce.md), along with a file-by-file layout and a small
command-line tool for trying the retriever on your own documents.

| Path | Contents |
|---|---|
| `hopfield_rag/` | The retriever, the baselines, metrics and BEIR loading |
| `scripts/` | Sweeps, abstention experiments, analyses and paper assets |
| `results/` | Summary CSVs behind every number in the paper |
| `paper/` | LaTeX source, generated tables and figures, compiled PDF |
| `tests/` | Unit tests for metrics, dynamics and baselines |

## Citation

```bibtex
@misc{song2026hopfieldretriever,
  author = {Lianxi Song},
  title  = {What Does a Modern Hopfield Network Buy You as a Retriever?},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://github.com/LianxiSong04/Hopfield-Retriever}
}
```

## Background

This is the retrieval half of the project *Associative Long-Term Memory in LLMs via Modern
Hopfield Networks and Representation Engineering* (Henson Li, Lianxi Song).

## AI use

AI assistance was used for coding in this project.
