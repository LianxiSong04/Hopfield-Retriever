# What Does a Modern Hopfield Network Buy You as a Retriever?

Code, results and paper for a measurement study of Modern Hopfield Networks (Ramsauer et al.,
2021) as the retrieval step of retrieval-augmented generation.

The idea being tested is simple: store the corpus embeddings as memories, iterate the Hopfield
update from the query, and rank documents by similarity to the state it converges to. This
repository measures what that adds over the cosine lookup it generalises, on six BEIR datasets
with two sentence encoders, against BM25, dense retrieval and Rocchio feedback.

**The answer: a relevance-feedback step with an interpretable temperature, not a new retrieval
capability.**

**Paper:** [paper/main.pdf](paper/main.pdf) (LaTeX source in [paper/main.tex](paper/main.tex))

## Results at a glance

| Question | Finding |
|---|---|
| Does the Hopfield update improve retrieval? | Only where pseudo-relevance feedback does. One update is exactly a Rocchio step with softmax weights. The best configurations of the two are within 1.1 nDCG@10 points on all twelve dataset-encoder pairs, and iterating to the fixed point adds nothing to a single step. |
| How should the temperature β be set? | Above a sharp transition. Below a critical β<sub>c</sub> every query converges to the same state and the attractor is useless for ranking. β<sub>c</sub> is 11 to 30 for MiniLM and 26 to 65 for BGE, within a factor of 2.2 of 5.6 / Δ, where Δ is one minus the mean nearest-neighbour cosine of the corpus. |
| Does the Hopfield energy say when to abstain? | No. At telling a corpus's own queries from foreign ones, the energy of the fixed point is 0.11 to 0.46 AUROC below max cosine. The energy of the query is a smoothed max similarity that beats max cosine by at most 0.034 AUROC across domains and not at all within one. |

## The retriever

Document embeddings are the rows m<sub>i</sub> of a matrix M, all unit-norm, and q is a
unit-norm query embedding. Starting from s<sub>0</sub> = q, the Hopfield update with inverse
temperature β is

```math
s_{t+1} = \mathrm{nrm}\big(M^{\top}\,\mathrm{softmax}(\beta M s_t)\big), \qquad \mathrm{nrm}(x) = x / \lVert x \rVert
```

iterated to convergence, giving a fixed point s\*. Documents are ranked by a blend of
similarity to the fixed point and to the query:

```math
\mathrm{score}_i = (1-\alpha)\, m_i^{\top} s^{*} + \alpha\, m_i^{\top} q
```

Setting α = 1 gives plain dense retrieval, and α = 0 ranks by the attractor alone. The energy
tested as an abstention signal is

```math
E(s) = -\beta^{-1} \log \sum_i \exp(\beta\, m_i^{\top} s) + \tfrac{1}{2}\, s^{\top} s + \beta^{-1} \log N + \tfrac{1}{2}
```

**Setup.** Six BEIR test sets (SciFact, NFCorpus, ArguAna, FiQA, SCIDOCS, TREC-COVID; 3.6k to
171k documents) and two encoders, all-MiniLM-L6-v2 and bge-base-en-v1.5, written MiniLM and
BGE. Baselines are BM25, dense cosine retrieval and one round of Rocchio feedback. The Hopfield
retriever is swept over eleven values of β from 1 to 256 and seven values of α, both at the
fixed point and after a single step. The metric is nDCG@10, and the dense baseline reproduces
published MTEB scores for both encoders to within 0.31 points.

## 1. Hopfield retrieval is soft relevance feedback

The score above is linear in the document embedding, so it equals the similarity of each
document to the single vector α q + (1 − α) s\*. After one update, that is **exactly Rocchio
feedback**: query weight α, feedback weight 1 − α, and a feedback centroid that weights every
document by a softmax instead of weighting the top few uniformly. As β grows the centroid tends
to the nearest document, which is Rocchio with one feedback document. As β shrinks it tends to
the corpus mean, which no longer depends on the query.

The data agree with the algebra. The table gives nDCG@10 (×100) and the change over dense
retrieval under **held-out selection**: the configuration is chosen on a random half of the
queries and scored on the other half, over 50 random splits, so no number is tuned on the
queries it is reported on.

| Dataset | Encoder | BM25 | Dense | Rocchio, held-out | Hopfield, held-out | One step, held-out | Hopfield − Rocchio |
|:--|:--|--:|--:|--:|--:|--:|--:|
| SciFact | MiniLM | 68.6 | 64.5 | −0.4 ± 0.7 | −0.4 ± 0.5 | −0.4 ± 0.7 | +0.2 [−1.0, +1.4] |
|  | BGE |  | 74.0 | −0.1 ± 0.8 | +0.5 ± 0.6 | 0.0 ± 1.0 | **+0.4** [+0.1, +0.8] |
| NFCorpus | MiniLM | 32.2 | 31.6 | **+1.6** ± 0.5 | **+1.2** ± 0.6 | **+1.4** ± 0.6 | −0.2 [−0.6, +0.4] |
|  | BGE |  | 37.4 | **+0.8** ± 0.4 | **+0.6** ± 0.3 | +0.6 ± 0.4 | 0.0 [−0.8, +0.8] |
| ArguAna | MiniLM | 49.5 | 50.2 | **+8.3** ± 0.6 | **+9.3** ± 0.6 | **+9.2** ± 0.6 | **+1.1** [+0.5, +1.8] |
|  | BGE |  | 63.9 | **+5.9** ± 0.5 | **+6.1** ± 0.6 | **+6.1** ± 0.5 | +0.5 [−0.1, +1.1] |
| FiQA | MiniLM | 25.1 | 36.9 | −0.2 ± 0.3 | −0.2 ± 0.3 | −0.1 ± 0.2 | 0.0 [0.0, 0.0] |
|  | BGE |  | 40.6 | +0.2 ± 0.3 | −0.1 ± 0.2 | −0.2 ± 0.3 | −0.2 [−0.8, +0.3] |
| SCIDOCS | MiniLM | 15.8 | 21.6 | +0.1 ± 0.3 | **+0.5** ± 0.3 | **+0.4** ± 0.2 | +0.2 [0.0, +0.3] |
|  | BGE |  | 21.7 | +0.3 ± 0.2 | +0.3 ± 0.3 | +0.3 ± 0.2 | −0.2 [−0.6, +0.3] |
| TREC-COVID | MiniLM | 62.1 | 47.2 | −0.8 ± 1.4 | −1.7 ± 2.2 | −1.5 ± 2.5 | 0.0 [−1.1, +1.2] |
|  | BGE |  | 78.1 | +2.1 ± 1.6 | **+2.8** ± 1.4 | +2.4 ± 1.3 | 0.0 [−1.9, +2.0] |

Gains are mean ± s.d. over the 50 splits, bold when positive in at least 95% of them. The last
column is the paired difference between the best Hopfield and best Rocchio configurations on
the full test set with a 95% bootstrap interval, bold when it excludes zero.

- **Hopfield gains where Rocchio gains.** Hopfield retrieval is reliably better than dense on
  6 of the 12 pairs and Rocchio on 4. Only ArguAna
  shows a large effect. NFCorpus and SCIDOCS gain about a point or less, SciFact and FiQA
  nothing, and TREC-COVID, with 50 queries, moves in opposite directions for the two encoders.
- **The two are interchangeable.** The best Hopfield and best Rocchio configurations differ by
  at most 1.1 points on every pair. With matched settings (one Hopfield step at
  β = 256 and α = 0.5 against Rocchio with one feedback document and equal weights) the two
  return the same nDCG@10 for a median of 89% of queries per pair, and
  their per-query gains correlate at r ≥ 0.88.
- **Iterating adds nothing.** The best fixed-point and best one-step configurations differ by at
  most 0.4 points, and the paired interval includes zero on all twelve pairs. The
  first update does the work.

![Per-query gains of Hopfield retrieval against Rocchio feedback on ArguAna and NFCorpus, and the critical temperature against corpus separation](paper/figures/fig_equivalence.png)

*(a, b) Per-query change in nDCG@10 over dense retrieval for the best Hopfield and best Rocchio
configurations. Each point is a query, and points on the diagonal are queries the two methods
change identically. (c) belongs to the next section: the critical β<sub>c</sub> against the
separation Δ for the twelve corpus-encoder pairs, with the line 5.6 / Δ.*

**Where the gains come from.** They are properties of the datasets, not of the dynamics.

- **ArguAna.** 92% of queries are arguments that also sit in the corpus with a
  title prepended. BEIR drops that copy from the ranking, but it is the nearest document for at
  least 99% of them, so feedback swaps the query for its titled copy.
  These queries contribute 96% to 98% of the gain.
- **NFCorpus.** With MiniLM the gain is +2.6 points for the 194 queries
  with more than ten relevant documents and −3.6 for the 23 queries with
  one. Feedback helps when the top of the ranking is already rich in relevant documents.
- **TREC-COVID with BGE.** +2.3 points of the gain are already present at β = 1, far
  below the transition. That is the query-independent limit: a prior on documents near the
  centre of the corpus, not feedback.

The whole sweep for MiniLM in one picture. Each cell is nDCG@10 minus dense retrieval, in
points. The right-hand column of every panel (α = 1) is dense retrieval, the blue floor is the
collapse described in the next section, and only ArguAna has a region of large gain.

![Heatmaps of nDCG@10 minus dense retrieval over the beta and alpha grid for six datasets with MiniLM](paper/figures/fig_heatmap_minilm.png)

<details>
<summary>The same sweep for BGE</summary>

The transition sits at larger β, so the collapsed region reaches higher.

![Heatmaps of nDCG@10 minus dense retrieval over the beta and alpha grid for six datasets with BGE](paper/figures/fig_heatmap_bge.png)

</details>

## 2. The temperature has a sharp transition

![Overlap of converged states and attractor-only nDCG@10 against beta for six datasets and two encoders](paper/figures/fig_transition.png)

*Top: overlap between the converged states of different queries, rescaled so that 1 means all
queries reach the same state and 0 is the value for the queries' nearest documents. Bottom:
nDCG@10 when ranking by the attractor alone (α = 0), relative to dense retrieval (grey line).*

Below a critical β the dynamics have a single attractor that every query reaches. At β = 2 it
has cosine of at least 0.987 with the corpus mean on every corpus, and ranking by
it scores near zero. Within about an octave of β the overlap falls to zero and attractor-only
ranking recovers to roughly the dense level. The number of updates needed to converge peaks at
the transition, so retrieval is slowest exactly where it is least reliable.

β<sub>c</sub> is defined as the β at which the rescaled overlap crosses one half, which needs
no relevance labels. Corpus geometry sets its scale:

| Dataset | Documents | Δ, MiniLM | β<sub>c</sub>, MiniLM | β<sub>c</sub>Δ, MiniLM | Δ, BGE | β<sub>c</sub>, BGE | β<sub>c</sub>Δ, BGE |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SciFact | 5,183 | 0.324 | 14.6 | 4.7 | 0.174 | 38.1 | 6.6 |
| NFCorpus | 3,633 | 0.261 | 19.1 | 5.0 | 0.137 | 51.3 | 7.1 |
| ArguAna | 8,674 | 0.229 | 11.4 | 2.6 | 0.175 | 26.1 | 4.6 |
| FiQA | 57,638 | 0.341 | 17.5 | 6.0 | 0.179 | 56.9 | 10.2 |
| SCIDOCS | 25,657 | 0.316 | 13.7 | 4.3 | 0.164 | 43.7 | 7.2 |
| TREC-COVID | 171,332 | 0.176 | 30.4 | 5.3 | 0.110 | 65.4 | 7.2 |

Δ is one minus the mean cosine between a document and its nearest neighbour.

- **BGE needs a larger β because its embeddings are more crowded.** The mean pairwise cosine
  between documents is 0.51 to 0.64 for BGE against
  0.06 to 0.21 for MiniLM, and nearest neighbours sit at cosine
  0.82 to 0.89 against 0.66 to 0.82.
- **Scaling by the separation removes most of the gap.** The product β<sub>c</sub>Δ has
  geometric mean 5.6 and lies between 2.6 and 10.2, so β<sub>c</sub> is
  within a factor of 2.2 of 5.6 / Δ on all twelve pairs (panel c above).
- **The rule is rough.** The pooled correlation between log β<sub>c</sub> and log(1/Δ) is
  r = 0.86, but within one encoder it is only 0.56 and
  0.63. Δ explains the difference between encoders more firmly than differences
  between corpora.
- **Real corpora leave the collapsed phase earlier than theory for idealised patterns says.**
  For N equidistant patterns, Koulischer et al. (2023) derive a threshold on βΔ that depends
  only on N. For corpora of these sizes it is 11.5 to 15.7, and the observed
  β<sub>c</sub>Δ is below it on every pair, by a factor of 1.4 to 4.8.

<details>
<summary>Self-recall and convergence time across the transition</summary>

![Self-recall and mean number of iterations against beta for six datasets and two encoders](paper/figures/fig_dynamics.png)

*Top: self-recall, the fraction of queries whose converged state has the same nearest document
as the query. Bottom: mean number of updates until convergence, capped at 30.*

</details>

## 3. Energy does not tell you when to abstain

A retriever should know when the corpus holds nothing relevant, and the Hopfield energy is an
obvious candidate signal. It was tested in two settings against the standard baseline, the
maximum cosine between the query and any document.

![Cross-domain abstention AUROC against beta for max cosine, query energy and fixed-point energy](paper/figures/fig_abstention.png)

*Cross-domain abstention AUROC against β. Max cosine does not depend on β. The grey line is
chance.*

**Across domains.** The task is to separate a corpus's own queries from the queries of the
other five datasets.

| Corpus | Encoder | Max cosine | Query energy vs max cosine | Selected β | Fixed-point energy |
|:--|:--|--:|--:|--:|--:|
| SciFact | MiniLM | 0.962 | **+0.012** ± 0.003 | 16 | 0.563 |
|  | BGE | 0.945 | 0.000 ± 0.001 | 64 | 0.515 |
| NFCorpus | MiniLM | 0.850 | +0.001 ± 0.002 | 64 | 0.536 |
|  | BGE | 0.875 | +0.001 ± 0.002 | 128 | 0.739 |
| ArguAna | MiniLM | 1.000 | 0.000 ± 0.000 | 24 | 0.650 |
|  | BGE | 1.000 | 0.000 ± 0.000 | 24 | 0.539 |
| FiQA | MiniLM | 0.952 | **+0.012** ± 0.002 | 24 | 0.819 |
|  | BGE | 0.929 | +0.001 ± 0.001 | 128 | 0.628 |
| SCIDOCS | MiniLM | 0.956 | **+0.034** ± 0.003 | 16 | 0.814 |
|  | BGE | 0.985 | **+0.007** ± 0.002 | 32 | 0.745 |
| TREC-COVID | MiniLM | 0.995 | **+0.005** ± 0.001 | 16 | 0.887 |
|  | BGE | 0.975 | **+0.021** ± 0.006 | 24 | 0.776 |

Query energy is shown as its AUROC difference to max cosine, with β chosen on half of the
queries and scored on the other half (mean ± s.d. over 50 splits, bold when positive in at
least 95% of them). Selected β is the value chosen most often. Fixed-point energy is shown at
its best β, which favours it.

- **Fixed-point energy is far worse than max cosine**, by 0.11 to 0.46
  AUROC. The fixed point is an attractor whatever the query was, so its energy describes the
  attractor and not the query.
- **Query energy helps a little.** It is reliably better than max cosine on
  4 of the 6 corpora for MiniLM and 2 of the 6 for BGE, by
  at most 0.034 AUROC. Where it helps, the selected β lies between
  0.4 and 1.4 times β<sub>c</sub>, in the transition region.

**Within a domain.** The harder question is whether a query from the right domain has an
answer in the corpus. Every document relevant to a random half of a dataset's queries is
removed (a tenth for NFCorpus, whose queries share most of their relevant documents), and each
signal has to separate those queries from the rest. Every signal is weak:
max cosine reaches AUROC 0.53 to 0.73, and neither energy
exceeds it by more than 0.009 on any dataset. Absolute energy says how
close the query is to some document, which is what max cosine already says.

## If you use a Hopfield retriever anyway

- **Use one update.** Iterating to the fixed point costs more and gains nothing.
- **Set β from the corpus, not from another paper.** Compute the mean nearest-neighbour cosine,
  take Δ as one minus that, and search β from a few times 5.6 / Δ upwards. A grid that is
  adequate for one encoder can sit entirely below the transition of another.
- **Keep the query in the score.** Outside ArguAna, the best α was 0.4 or higher on every pair,
  whether iterating to the fixed point or taking one step.
- **Expect what Rocchio feedback would give you.** Gains appear on the same datasets and are of
  the same size.
- **Abstain on max cosine.** The query energy adds at most 0.034 AUROC across domains and
  nothing within one, and the fixed-point energy is worse.

## Scope

Two encoders and six English datasets, at document level, with a parameter-free retriever.
Hopfield layers with learned projections, a per-query temperature, and the effect of the
retrieved context on generation are outside the study. TREC-COVID has 50 queries and its
estimates are noisy. The relation β<sub>c</sub> ≈ 5.6 / Δ is an empirical rule of thumb
that holds within about a factor of two on these twelve pairs and is not established beyond
them.

## Reproduce

Every table, figure and in-text number in the paper is generated from the CSVs in `results/`
by `scripts/make_paper_assets.py`. Python 3.12. A GPU is optional and only speeds up encoding
the corpora once.

```bash
pip install -r requirements.txt
```

```bash
python scripts/download_beir.py --datasets scifact nfcorpus arguana fiqa scidocs trec-covid
```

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
| `results/` | Summary CSVs behind every number; `published_mteb.csv` records the published scores and their sources |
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
