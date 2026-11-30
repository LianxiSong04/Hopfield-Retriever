# Paper outline: What does a Modern Hopfield Network buy you as a retriever?

> **Superseded (30 November 2026).** The paper is written: see `paper/main.pdf`. This outline is kept
> for history. Its numbers predate the final analysis; where they differ, the paper is correct.

Working title alternatives:
- *Hopfield retrieval is soft pseudo-relevance feedback: an equivalence, a phase transition, and a null result for energy-based abstention*
- *Associative retrieval over sentence embeddings: when iterated Hopfield updates help, and why beta has a cliff*

Target: workshop paper or arXiv preprint, 4 to 6 pages plus appendix. Every number below is
produced by scripts in this repository; placeholders in `[brackets]` are filled from
`results/analysis.md`, `results/critical_beta.csv`, `results/ood_auroc.csv` and
`results/unanswerable_auroc.csv` once the final runs complete.

## Abstract (draft)

Modern Hopfield networks (MHNs) are often proposed as a drop-in replacement for vector search in
retrieval-augmented generation, on the grounds that their associative dynamics perform pattern
completion over stored embeddings. We test this claim on six BEIR datasets with two embedding
models and three baselines. Three findings. First, iterated Hopfield retrieval is softmax-weighted
pseudo-relevance feedback: its best configuration lands within 0.01 nDCG@10 of Rocchio feedback on
every dataset, per-query gains correlate at 0.85 to 0.91, and one update step equals the fixed
point. Gains are therefore dataset properties, large on ArguAna, modest on NFCorpus, and absent on
SciFact, FiQA, SciDocs and TREC-COVID, and they shrink with a stronger encoder. Second, the inverse
temperature beta has a sharp phase transition: below a critical value every query converges to the
corpus-mean attractor, convergence is slowest at the transition, and the critical value is
predicted by the corpus's nearest-neighbour cosine (r = 0.88 between log(1/Delta) and the
observed transition over twelve corpus-encoder pairs; the transition sits at beta 15 to 34 for
MiniLM and 27 to 65 for bge-base). Third, the Hopfield energy at the fixed point is uninformative as an
abstention signal (AUROC about 0.5), while the energy at the query is a temperature-smoothed max
similarity that matches or marginally beats max cosine across domains but, like max cosine, fails
within domain. We conclude that the associative dynamics add a tunable feedback step and an
interpretable temperature, not a new retrieval capability.

## 1. Introduction

- RAG retrieval is dominated by dense nearest-neighbour search; MHNs are pitched as a more
  "integrated" associative alternative (cite Ramsauer et al. 2021 for attention = Hopfield update;
  cite the original project write-up's framing).
- The question is not whether an MHN *can* retrieve, it can, but whether the dynamics add anything
  over the one-step cosine lookup it reduces to at alpha = 1.
- Contributions: equivalence with PRF (empirical, with per-query evidence); phase transition and
  its predictor; abstention null result; open harness with proper baselines.

## 2. Method

- Memories and queries are unit-norm sentence embeddings. Update
  `s <- normalize(softmax(beta M s)^T M)` iterated to tolerance; score
  `(1 - alpha) cos(m_i, s*) + alpha cos(m_i, q)`. alpha = 1 is dense retrieval.
- Rocchio in embedding space: `q' = normalize(a q + b mean(top-m))`; the Hopfield update is the
  same with a softmax over all memories in place of a hard top-m, and iterated.
- Energy (Ramsauer eq. 3) and the signals derived from it (query energy, fixed-point energy,
  drift, entropy, iterations).
- Separation Delta_i = 1 - max_{j != i} cos(m_i, m_j) and the storage condition; the implicit
  bound is a sufficient condition, so the observed transition sits below it. [state the ratio]

## 3. Experimental setup

- Datasets: SciFact, NFCorpus, ArguAna, FiQA, SciDocs, TREC-COVID (BEIR test splits; note that
  ArguAna queries are corpus documents and identical ids are dropped, as in BEIR).
- Models: all-MiniLM-L6-v2 (384-d) and bge-base-en-v1.5 (768-d, with the query instruction).
- Baselines: BM25 (bm25s, Lucene parameters), dense cosine, Rocchio grid over m in {1,3,5,10}
  and b in {0.25,0.5,1,2}. Hopfield grid over beta in {1,...,64} and alpha in {0,...,1}, plus a
  one-step variant.
- Metrics: nDCG@10, Recall@100, MRR@10 under pytrec_eval conventions. Dense reproduces MTEB
  numbers for both models on every dataset (table in appendix), which validates the harness.
- Statistics: paired bootstrap CIs against dense; split-half configuration selection (choose on
  half A, score on half B, 50 repeats) so no number is tuned on its own test set.

## 4. Results

### 4.1 Hopfield retrieval behaves like PRF

- Table 1: nDCG@10 per dataset and model for BM25, dense, Rocchio best, Hopfield best, and the
  split-half deltas (the README has the filled table; split-half Hopfield deltas are
  MiniLM -0.004 / +0.012 / +0.093 / -0.002 / +0.005 / -0.017 and bge +0.005 / +0.006 / +0.061 /
  -0.001 / +0.003 / +0.028 for SciFact / NFCorpus / ArguAna / FiQA / SciDocs / TREC-COVID).
- Figure: per-query delta scatter, Hopfield vs Rocchio, with correlations (0.84 to 0.91 where
  either method has an effect).
- One-step vs fixed point: identical within noise everywhere.
- Soft vs hard feedback: ArguAna with MiniLM +0.011 [CI +0.005, +0.018]; SciFact with bge +0.004
  [+0.001, +0.008]; elsewhere the paired difference includes zero.
- Gains shrink with the stronger encoder except on ArguAna and TREC-COVID, and bge only reaches
  its Rocchio-equivalent configurations at beta 128 to 256, above its critical beta.
- Where it helps: NFCorpus gain concentrates on queries with more than five relevant documents.
  ArguAna's gain is explained by the query appearing in the corpus with a title.

### 4.2 The beta phase transition

- Figure: nDCG@10 at alpha = 0 and iteration count against beta, both models, six datasets.
- Below the transition every query converges to the same state (nDCG about 0); iteration count
  peaks at the transition; above it attractors are local but still below dense at alpha = 0.
- Table: observed critical beta (half-max, iteration peak) against mean nearest-neighbour
  cosine and the implicit bound; r = 0.88. bge's anisotropy (mean pairwise cosine 0.51 to 0.64
  vs 0.06 to 0.21 for MiniLM; nearest-neighbour cosine 0.82 to 0.89 vs 0.66 to 0.82) moves
  the half-max transition from 15 to 34 up to 27 to 65. The Ramsauer storage bound is 6 to 20
  times the observed transition, consistent with it being a sufficient condition.
- Connect to the original heatmap discontinuities at beta 12 to 16.

### 4.3 Energy as an abstention signal

- Cross-dataset: table of AUROC for max cosine, query energy, fixed-point energy, with
  bootstrap CIs of the difference. Query energy beats max cosine significantly on three of six
  corpora for MiniLM (SciFact +0.013, FiQA +0.012, SciDocs +0.032) and two of six for bge
  (SciDocs +0.007, TREC-COVID +0.021), ties elsewhere; its best beta is near the critical beta.
  Fixed-point energy is 0.11 to 0.46 AUROC below max cosine everywhere.
- Within domain (relevant documents removed, 5 splits, both encoders): all signals weak, max
  cosine 0.53 to 0.73, query energy equal or slightly worse (0.52 to 0.69), fixed-point energy
  0.51 to 0.56 except TREC-COVID with 25 queries per group. A null result for every
  Hopfield-derived signal.
- Interpretation: the dynamics erase the query's position; the only usable quantity is a
  smoothed max similarity, and its benefit is bounded by what max similarity already captures.

## 5. Discussion and limitations

- What an MHN retriever is: a cosine index with a one-parameter feedback step. The temperature
  is interpretable through Delta, which gives practitioners a way to set beta from corpus
  statistics rather than by grid search.
- Limitations: two encoders, six datasets, no learned PRF baselines (ANCE-PRF style), no
  generation-side evaluation, chunk-level retrieval not studied.
- Future: learned beta per query; energy with a reference distribution (contrastive to a
  background corpus) rather than absolute.

## 6. Related work (to verify before citing)

- Ramsauer et al. 2021, Hopfield Networks is All You Need.
- Rocchio 1971; vector PRF for dense retrievers: Li et al. 2021/2022 (pseudo-relevance feedback
  with dense retrievers), Yu et al. 2021 (ANCE-PRF).
- BEIR (Thakur et al. 2021), MTEB (Muennighoff et al. 2022), bm25s (Lù 2024).
- Energy-based OOD detection with Hopfield networks (Hofmann et al. 2024, Hopfield Boosting).
- Anisotropy of sentence embeddings (Ethayarajh 2019).

## Figures and tables checklist

| Item | Source |
|---|---|
| Table 1 main results | `results/analysis.md`, `results/beir_summary.csv` |
| Table 2 MTEB reproduction | dense rows of `beir_summary.csv` vs published |
| Fig 1 phase transition | `results/figures/fig_phase_transition.*` |
| Fig 2 delta heatmaps | `results/figures/fig_delta_heatmap_*.*` |
| Fig 3 Hopfield vs Rocchio scatter | `results/figures/fig_hopfield_vs_rocchio.*` |
| Fig 4 abstention AUROC | `results/figures/fig_abstention_*.*` |
| Table 3 critical beta vs Delta | `results/critical_beta.csv` |
