# Associative memory for LLMs: from the HRAG project to a retrieval analysis paper

> **Update (30 November 2026).** The paper now exists at `paper/main.pdf`. Final numbers differ slightly
> from this October summary: best Hopfield and Rocchio configurations are within 1.1 nDCG@10 points, the
> critical beta is 11 to 30 (MiniLM) and 26 to 65 (BGE) and lies within a factor of about two of
> 5.6 / Delta, and query energy beats max cosine by at most 0.034 AUROC across domains.

*Status as of 12 October 2026.*

## Where it came from

The project began as a two-part research report with Henson Li, *Associative Long-Term Memory
in LLMs via Modern Hopfield Networks and Representation Engineering* (March 2026). Its thesis
was that an LLM's memory should be an associative latent state rather than text pasted into the
prompt. Part one, Hopfield-RAG, replaced the vector database in a retrieve-and-read pipeline
with a Modern Hopfield Network and was evaluated on two chapters of *Frankenstein* with forty
LLM-written questions graded by an LLM. Part two, the Neural Sidecar, stored pooled hidden
states of Qwen3.5-4B in a Hopfield memory and injected retrieved vectors into four decoder
layers during generation. The report was candid that the Sidecar did not work: generation
stopped early, stored memories decoded to generic tokens, and representations mismatched
across layers.

## What the review found

A code and report review on 10 October reached two conclusions. The HRAG evaluation could not
support its claims: no pure-retrieval baseline, no deterministic metric, five out-of-domain
questions, and unexplained cliffs in the heatmaps. The Sidecar had four verified defects: raw
hidden-state dot products made the softmax one-hot at every temperature, stored memories shared
one dominant direction, the importance scores never updated, and one memory bank was injected
into four different layers. With a one-month deadline for a publishable result, the decision
was to keep the Sidecar repository as a documented, parked prototype and to narrow the
retrieval half to one question with real baselines.

## What was built

The Hopfield-RAG repository now holds a BEIR evaluation harness: batched Hopfield updates with
energy diagnostics, BM25, dense and Rocchio pseudo-relevance-feedback baselines, pytrec_eval-
style metrics, paired bootstrap intervals, split-half configuration selection so no number is
tuned on its own test set, two abstention experiments, a critical-temperature analysis, figures,
and a paper outline. It covers six datasets (SciFact, NFCorpus, ArguAna, FiQA, SciDocs,
TREC-COVID) and two encoders (all-MiniLM-L6-v2, bge-base-en-v1.5). The dense baseline
reproduces the published MTEB numbers for both encoders on every dataset.

## What was found

| Question | Answer |
|---|---|
| Does Hopfield retrieval beat dense retrieval? | Only where pseudo-relevance feedback does. Best Hopfield is within 0.01 nDCG@10 of best Rocchio on all twelve dataset-encoder pairs; per-query gains correlate 0.84 to 0.91; one update step equals the fixed point. |
| What does the temperature do? | It has a sharp phase transition. Below it every query collapses to the corpus mean; above it attractors are local. The transition is predicted by the corpus's nearest-neighbour cosine (r = 0.88) and sits at 15 to 34 for MiniLM and 27 to 65 for bge. |
| Is Hopfield energy an abstention signal? | At the fixed point, no: 0.11 to 0.46 AUROC below max cosine everywhere. At the query it is a smoothed max similarity that beats max cosine marginally across domains and not at all within domain. |

## Where it stands

Two repositories, both committed locally and not yet pushed. `C:\HRAG` is the parked Sidecar
with a README listing its defects and the fixes to try. `C:\Hopfield2` is the harness, all
results, five figures and the outline in `docs/paper_outline.md`. The paper writes itself as an
analysis: *What does a Modern Hopfield Network buy you as a retriever?* with three
contributions, the equivalence with feedback, the predictable transition, and the energy null
result. Remaining work before submission: verify the MTEB values and citations flagged in the
outline, draft the LaTeX, and target a workshop or arXiv by about 10 November 2026.
