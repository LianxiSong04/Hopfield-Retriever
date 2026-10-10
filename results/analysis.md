# BEIR sweep analysis

Dense = cosine top-k with the same embeddings. Deltas are paired per query.

## scifact  (300 queries, metric ndcg@10)

dense ndcg@10: 0.6451

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.6863 | +0.0412 | [+0.0072, +0.0762] |
| rocchio | rocchio m=3 w=0.25 | 0.6417 | -0.0034 | [-0.0125, +0.0052] |
| mhn | mhn b=1 a=0.8 | 0.6466 | +0.0015 | [-0.0101, +0.0140] |
| mhn_onestep | mhn_onestep b=2 a=0.8 | 0.6474 | +0.0023 | [-0.0087, +0.0137] |

### Hopfield vs Rocchio on the same queries

mhn b=1 a=0.8 minus rocchio m=3 w=0.25: +0.0049 [-0.0068, +0.0175]
Pearson correlation of per-query deltas against dense: 0.353

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | -0.0086 | 0.0053 | 0.00 | rocchio m=3 w=0.25 |
| mhn | -0.0027 | 0.0048 | 0.14 | mhn b=1 a=0.8 |
| mhn_onestep | -0.0033 | 0.0053 | 0.16 | mhn_onestep b=8 a=0.8 |

### Beta phase transition of the Hopfield dynamics

| beta | mean iterations | fraction converged | ndcg@10 at alpha=0 | best alpha | ndcg@10 at best alpha |
|---|---|---|---|---|---|
| 1 | 6.5 | 1.00 | 0.0011 | 0.8 | 0.6466 |
| 2 | 8.2 | 1.00 | 0.0010 | 0.8 | 0.6458 |
| 4 | 11.0 | 1.00 | 0.0010 | 1 | 0.6451 |
| 8 | 20.1 | 1.00 | 0.0000 | 1 | 0.6451 |
| 12 | 29.4 | 0.04 | 0.0382 | 1 | 0.6451 |
| 16 | 24.6 | 0.33 | 0.2389 | 1 | 0.6451 |
| 24 | 8.0 | 0.99 | 0.5525 | 1 | 0.6451 |
| 32 | 5.2 | 0.99 | 0.5962 | 1 | 0.6451 |
| 64 | 3.3 | 1.00 | 0.6056 | 1 | 0.6451 |

### Delta of mhn b=1 a=0.8 vs dense by number of relevant documents per query

| relevant docs | queries | mean delta |
|---|---|---|
| 1 | 277 | +0.0030 |
| 2 | 14 | +0.0012 |
| 3-5 | 9 | -0.0432 |

## nfcorpus  (323 queries, metric ndcg@10)

dense ndcg@10: 0.3160

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.3216 | +0.0057 | [-0.0166, +0.0284] |
| rocchio | rocchio m=1 w=0.5 | 0.3343 | +0.0183 | [+0.0093, +0.0278] |
| mhn | mhn b=64 a=0.6 | 0.3327 | +0.0167 | [+0.0053, +0.0284] |
| mhn_onestep | mhn_onestep b=64 a=0.6 | 0.3342 | +0.0182 | [+0.0087, +0.0278] |

### Hopfield vs Rocchio on the same queries

mhn b=64 a=0.6 minus rocchio m=1 w=0.5: -0.0016 [-0.0062, +0.0036]
Pearson correlation of per-query deltas against dense: 0.913

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | +0.0162 | 0.0051 | 0.98 | rocchio m=1 w=0.5 |
| mhn | +0.0128 | 0.0062 | 0.98 | mhn b=64 a=0.6 |
| mhn_onestep | +0.0147 | 0.0058 | 0.98 | mhn_onestep b=64 a=0.6 |

### Beta phase transition of the Hopfield dynamics

| beta | mean iterations | fraction converged | ndcg@10 at alpha=0 | best alpha | ndcg@10 at best alpha |
|---|---|---|---|---|---|
| 1 | 5.8 | 1.00 | 0.0112 | 1 | 0.3160 |
| 2 | 7.0 | 1.00 | 0.0120 | 1 | 0.3160 |
| 4 | 9.9 | 1.00 | 0.0134 | 1 | 0.3160 |
| 8 | 16.3 | 1.00 | 0.0126 | 1 | 0.3160 |
| 12 | 30.0 | 0.00 | 0.0150 | 1 | 0.3160 |
| 16 | 28.6 | 0.10 | 0.0714 | 1 | 0.3160 |
| 24 | 16.9 | 0.65 | 0.2672 | 0.8 | 0.3164 |
| 32 | 7.6 | 1.00 | 0.3143 | 0.8 | 0.3300 |
| 64 | 3.7 | 1.00 | 0.3120 | 0.6 | 0.3327 |

### Delta of mhn b=64 a=0.6 vs dense by number of relevant documents per query

| relevant docs | queries | mean delta |
|---|---|---|
| 1 | 23 | -0.0361 |
| 2 | 23 | +0.0067 |
| 3-5 | 40 | -0.0007 |
| 6-10 | 43 | +0.0234 |
| >10 | 194 | +0.0263 |

## arguana  (1406 queries, metric ndcg@10)

dense ndcg@10: 0.5023

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.4948 | -0.0075 | [-0.0251, +0.0100] |
| rocchio | rocchio m=1 w=2 | 0.5848 | +0.0825 | [+0.0723, +0.0929] |
| mhn | mhn b=64 a=0 | 0.5956 | +0.0933 | [+0.0800, +0.1060] |
| mhn_onestep | mhn_onestep b=64 a=0 | 0.5955 | +0.0932 | [+0.0799, +0.1059] |

### Hopfield vs Rocchio on the same queries

mhn b=64 a=0 minus rocchio m=1 w=2: +0.0108 [+0.0039, +0.0179]
Pearson correlation of per-query deltas against dense: 0.849

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | +0.0832 | 0.0056 | 1.00 | rocchio m=1 w=2 |
| mhn | +0.0921 | 0.0052 | 1.00 | mhn b=64 a=0 |
| mhn_onestep | +0.0920 | 0.0058 | 1.00 | mhn_onestep b=64 a=0 |

### Beta phase transition of the Hopfield dynamics

| beta | mean iterations | fraction converged | ndcg@10 at alpha=0 | best alpha | ndcg@10 at best alpha |
|---|---|---|---|---|---|
| 1 | 6.0 | 1.00 | 0.0004 | 1 | 0.5023 |
| 2 | 8.2 | 1.00 | 0.0002 | 1 | 0.5023 |
| 4 | 13.3 | 1.00 | 0.0002 | 1 | 0.5023 |
| 8 | 29.3 | 0.23 | 0.0000 | 1 | 0.5023 |
| 12 | 26.9 | 0.36 | 0.0602 | 1 | 0.5023 |
| 16 | 23.3 | 0.59 | 0.3431 | 0.8 | 0.5103 |
| 24 | 11.5 | 0.87 | 0.5762 | 0.2 | 0.5764 |
| 32 | 5.7 | 0.98 | 0.5933 | 0 | 0.5933 |
| 64 | 2.7 | 1.00 | 0.5956 | 0 | 0.5956 |

## fiqa  (648 queries, metric ndcg@10)

dense ndcg@10: 0.3687

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.2514 | -0.1173 | [-0.1423, -0.0934] |
| rocchio | rocchio m=3 w=0.25 | 0.3663 | -0.0024 | [-0.0062, +0.0014] |
| mhn | mhn b=1 a=1 | 0.3687 | +0.0000 | [+0.0000, +0.0000] |
| mhn_onestep | mhn_onestep b=1 a=1 | 0.3687 | +0.0000 | [+0.0000, +0.0000] |

### Hopfield vs Rocchio on the same queries

mhn b=1 a=1 minus rocchio m=3 w=0.25: +0.0024 [-0.0014, +0.0062]
Pearson correlation of per-query deltas against dense: n/a (one method equals dense)

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | -0.0039 | 0.0026 | 0.06 | rocchio m=3 w=0.25 |
| mhn | -0.0007 | 0.0023 | 0.00 | mhn b=1 a=1 |
| mhn_onestep | -0.0007 | 0.0021 | 0.00 | mhn_onestep b=1 a=1 |

### Beta phase transition of the Hopfield dynamics

| beta | mean iterations | fraction converged | ndcg@10 at alpha=0 | best alpha | ndcg@10 at best alpha |
|---|---|---|---|---|---|
| 1 | 6.2 | 1.00 | 0.0000 | 1 | 0.3687 |
| 2 | 8.4 | 1.00 | 0.0000 | 1 | 0.3687 |
| 4 | 14.6 | 1.00 | 0.0000 | 1 | 0.3687 |
| 8 | 30.0 | 0.01 | 0.0000 | 1 | 0.3687 |
| 12 | 30.0 | 0.00 | 0.0000 | 1 | 0.3687 |
| 16 | 29.7 | 0.05 | 0.0085 | 1 | 0.3687 |
| 24 | 15.4 | 0.72 | 0.2348 | 1 | 0.3687 |
| 32 | 6.4 | 0.98 | 0.2882 | 1 | 0.3687 |
| 64 | 3.5 | 1.00 | 0.3086 | 1 | 0.3687 |

### Delta of mhn b=1 a=1 vs dense by number of relevant documents per query

| relevant docs | queries | mean delta |
|---|---|---|
| 1 | 220 | +0.0000 |
| 2 | 184 | +0.0000 |
| 3-5 | 188 | +0.0000 |
| 6-10 | 50 | +0.0000 |
| >10 | 6 | +0.0000 |
