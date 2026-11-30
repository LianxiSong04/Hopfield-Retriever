# BEIR sweep analysis

Dense = cosine top-k with the same embeddings. Deltas are paired per query. Every family
includes the no-feedback configuration (Hopfield alpha = 1; dense added to Rocchio).

## scifact / sentence-transformers/all-MiniLM-L6-v2  (300 queries, metric ndcg@10)

dense ndcg@10: 0.6451

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.6863 | +0.0412 | [+0.0072, +0.0762] |
| rocchio | dense | 0.6451 | +0.0000 | [+0.0000, +0.0000] |
| mhn | mhn b=1 a=0.8 | 0.6466 | +0.0015 | [-0.0101, +0.0140] |
| mhn_onestep | mhn_onestep b=2 a=0.8 | 0.6474 | +0.0023 | [-0.0087, +0.0137] |

### Hopfield against Rocchio and against one step, same queries

best Hopfield (mhn b=1 a=0.8) minus best Rocchio (dense): +0.0015 [-0.0101, +0.0140]
best Hopfield minus best one-step (mhn_onestep b=2 a=0.8): -0.0008 [-0.0041, +0.0022]
per-query delta correlation, best non-dense configurations (mhn b=1 a=0.8 vs rocchio m=3 w=0.25): 0.353
matched configurations (mhn_onestep b=256 a=0.5 vs rocchio m=1 w=1): mean |difference| 0.0069, identical on 96.0% of queries, delta correlation 0.959

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | -0.0044 | 0.0070 | 0.00 | dense |
| mhn | -0.0036 | 0.0055 | 0.10 | mhn b=1 a=0.8 |
| mhn_onestep | -0.0037 | 0.0066 | 0.16 | mhn_onestep b=8 a=0.8 |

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
| 128 | 2.8 | 1.00 | 0.6088 | 1 | 0.6451 |
| 256 | 2.5 | 1.00 | 0.6088 | 1 | 0.6451 |

### Delta of mhn b=1 a=0.8 vs dense by number of relevant documents per query

| relevant docs | queries | mean delta |
|---|---|---|
| 1 | 277 | +0.0030 |
| 2 | 14 | +0.0012 |
| 3-5 | 9 | -0.0432 |

## nfcorpus / sentence-transformers/all-MiniLM-L6-v2  (323 queries, metric ndcg@10)

dense ndcg@10: 0.3160

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.3216 | +0.0057 | [-0.0166, +0.0284] |
| rocchio | rocchio m=1 w=0.5 | 0.3343 | +0.0183 | [+0.0093, +0.0278] |
| mhn | mhn b=64 a=0.6 | 0.3327 | +0.0167 | [+0.0053, +0.0284] |
| mhn_onestep | mhn_onestep b=64 a=0.6 | 0.3342 | +0.0182 | [+0.0087, +0.0278] |

### Hopfield against Rocchio and against one step, same queries

best Hopfield (mhn b=64 a=0.6) minus best Rocchio (rocchio m=1 w=0.5): -0.0016 [-0.0062, +0.0036]
best Hopfield minus best one-step (mhn_onestep b=64 a=0.6): -0.0015 [-0.0063, +0.0032]
per-query delta correlation, best non-dense configurations (mhn b=64 a=0.6 vs rocchio m=1 w=0.5): 0.913
matched configurations (mhn_onestep b=256 a=0.5 vs rocchio m=1 w=1): mean |difference| 0.0052, identical on 89.8% of queries, delta correlation 0.970

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | +0.0162 | 0.0051 | 0.98 | rocchio m=1 w=0.5 |
| mhn | +0.0122 | 0.0065 | 0.98 | mhn b=64 a=0.6 |
| mhn_onestep | +0.0140 | 0.0058 | 0.98 | mhn_onestep b=64 a=0.6 |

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
| 128 | 3.0 | 1.00 | 0.3087 | 0.6 | 0.3307 |
| 256 | 2.7 | 1.00 | 0.3074 | 0.6 | 0.3308 |

### Delta of mhn b=64 a=0.6 vs dense by number of relevant documents per query

| relevant docs | queries | mean delta |
|---|---|---|
| 1 | 23 | -0.0361 |
| 2 | 23 | +0.0067 |
| 3-5 | 40 | -0.0007 |
| 6-10 | 43 | +0.0234 |
| >10 | 194 | +0.0263 |

## arguana / sentence-transformers/all-MiniLM-L6-v2  (1406 queries, metric ndcg@10)

dense ndcg@10: 0.5023

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.4948 | -0.0075 | [-0.0251, +0.0100] |
| rocchio | rocchio m=1 w=2 | 0.5848 | +0.0825 | [+0.0723, +0.0929] |
| mhn | mhn b=256 a=0 | 0.5962 | +0.0939 | [+0.0804, +0.1065] |
| mhn_onestep | mhn_onestep b=256 a=0 | 0.5962 | +0.0939 | [+0.0804, +0.1064] |

### Hopfield against Rocchio and against one step, same queries

best Hopfield (mhn b=256 a=0) minus best Rocchio (rocchio m=1 w=2): +0.0114 [+0.0047, +0.0181]
best Hopfield minus best one-step (mhn_onestep b=256 a=0): +0.0000 [+0.0000, +0.0000]
per-query delta correlation, best non-dense configurations (mhn b=256 a=0 vs rocchio m=1 w=2): 0.852
matched configurations (mhn_onestep b=256 a=0.5 vs rocchio m=1 w=1): mean |difference| 0.0005, identical on 99.7% of queries, delta correlation 0.998

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | +0.0832 | 0.0056 | 1.00 | rocchio m=1 w=2 |
| mhn | +0.0929 | 0.0057 | 1.00 | mhn b=128 a=0 |
| mhn_onestep | +0.0924 | 0.0056 | 1.00 | mhn_onestep b=256 a=0 |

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
| 128 | 2.2 | 1.00 | 0.5961 | 0 | 0.5961 |
| 256 | 2.1 | 1.00 | 0.5962 | 0 | 0.5962 |

## fiqa / sentence-transformers/all-MiniLM-L6-v2  (648 queries, metric ndcg@10)

dense ndcg@10: 0.3687

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.2514 | -0.1173 | [-0.1423, -0.0934] |
| rocchio | dense | 0.3687 | +0.0000 | [+0.0000, +0.0000] |
| mhn | mhn b=1 a=1 | 0.3687 | +0.0000 | [+0.0000, +0.0000] |
| mhn_onestep | mhn_onestep b=1 a=1 | 0.3687 | +0.0000 | [+0.0000, +0.0000] |

### Hopfield against Rocchio and against one step, same queries

best Hopfield (mhn b=1 a=1) minus best Rocchio (dense): +0.0000 [+0.0000, +0.0000]
best Hopfield minus best one-step (mhn_onestep b=1 a=1): +0.0000 [+0.0000, +0.0000]
per-query delta correlation, best non-dense configurations (mhn b=256 a=0.8 vs rocchio m=3 w=0.25): 0.541
matched configurations (mhn_onestep b=256 a=0.5 vs rocchio m=1 w=1): mean |difference| 0.0068, identical on 92.3% of queries, delta correlation 0.961

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | -0.0018 | 0.0032 | 0.00 | dense |
| mhn | -0.0015 | 0.0031 | 0.00 | mhn b=1 a=1 |
| mhn_onestep | -0.0010 | 0.0024 | 0.00 | mhn_onestep b=1 a=1 |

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
| 128 | 3.0 | 1.00 | 0.3081 | 1 | 0.3687 |
| 256 | 2.7 | 1.00 | 0.3090 | 1 | 0.3687 |

### Delta of mhn b=256 a=0.8 vs dense by number of relevant documents per query

| relevant docs | queries | mean delta |
|---|---|---|
| 1 | 220 | -0.0110 |
| 2 | 184 | -0.0007 |
| 3-5 | 188 | -0.0012 |
| 6-10 | 50 | +0.0023 |
| >10 | 6 | +0.0979 |

## scidocs / sentence-transformers/all-MiniLM-L6-v2  (1000 queries, metric ndcg@10)

dense ndcg@10: 0.2164

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.1578 | -0.0586 | [-0.0689, -0.0484] |
| rocchio | rocchio m=1 w=0.25 | 0.2206 | +0.0042 | [+0.0010, +0.0073] |
| mhn | mhn b=64 a=0.8 | 0.2223 | +0.0059 | [+0.0027, +0.0091] |
| mhn_onestep | mhn_onestep b=64 a=0.6 | 0.2229 | +0.0065 | [+0.0025, +0.0104] |

### Hopfield against Rocchio and against one step, same queries

best Hopfield (mhn b=64 a=0.8) minus best Rocchio (rocchio m=1 w=0.25): +0.0017 [+0.0003, +0.0031]
best Hopfield minus best one-step (mhn_onestep b=64 a=0.6): -0.0006 [-0.0034, +0.0020]
per-query delta correlation, best non-dense configurations (mhn b=64 a=0.8 vs rocchio m=1 w=0.25): 0.905
matched configurations (mhn_onestep b=256 a=0.5 vs rocchio m=1 w=1): mean |difference| 0.0072, identical on 88.6% of queries, delta correlation 0.931

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | +0.0013 | 0.0025 | 0.66 | rocchio m=1 w=0.25 |
| mhn | +0.0050 | 0.0026 | 0.96 | mhn b=64 a=0.8 |
| mhn_onestep | +0.0043 | 0.0023 | 0.96 | mhn_onestep b=64 a=0.6 |

### Beta phase transition of the Hopfield dynamics

| beta | mean iterations | fraction converged | ndcg@10 at alpha=0 | best alpha | ndcg@10 at best alpha |
|---|---|---|---|---|---|
| 1 | 6.8 | 1.00 | 0.0036 | 1 | 0.2164 |
| 2 | 9.1 | 1.00 | 0.0038 | 1 | 0.2164 |
| 4 | 15.4 | 1.00 | 0.0040 | 1 | 0.2164 |
| 8 | 29.8 | 0.05 | 0.0006 | 1 | 0.2164 |
| 12 | 27.2 | 0.48 | 0.0084 | 1 | 0.2164 |
| 16 | 27.3 | 0.39 | 0.0779 | 1 | 0.2164 |
| 24 | 12.1 | 0.89 | 0.1839 | 1 | 0.2164 |
| 32 | 6.1 | 1.00 | 0.1998 | 0.8 | 0.2190 |
| 64 | 3.6 | 1.00 | 0.2034 | 0.8 | 0.2223 |
| 128 | 3.1 | 1.00 | 0.2001 | 0.8 | 0.2212 |
| 256 | 2.8 | 1.00 | 0.1991 | 0.8 | 0.2208 |

### Delta of mhn b=64 a=0.8 vs dense by number of relevant documents per query

| relevant docs | queries | mean delta |
|---|---|---|
| 2 | 1 | +0.0000 |
| 3-5 | 999 | +0.0059 |

## trec-covid / sentence-transformers/all-MiniLM-L6-v2  (50 queries, metric ndcg@10)

dense ndcg@10: 0.4721

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.6213 | +0.1492 | [+0.0775, +0.2197] |
| rocchio | rocchio m=1 w=0.5 | 0.4840 | +0.0118 | [-0.0072, +0.0324] |
| mhn | mhn b=128 a=0.6 | 0.4838 | +0.0116 | [-0.0086, +0.0338] |
| mhn_onestep | mhn_onestep b=128 a=0.4 | 0.4799 | +0.0078 | [-0.0143, +0.0312] |

### Hopfield against Rocchio and against one step, same queries

best Hopfield (mhn b=128 a=0.6) minus best Rocchio (rocchio m=1 w=0.5): -0.0002 [-0.0113, +0.0122]
best Hopfield minus best one-step (mhn_onestep b=128 a=0.4): +0.0038 [-0.0076, +0.0155]
per-query delta correlation, best non-dense configurations (mhn b=128 a=0.6 vs rocchio m=1 w=0.5): 0.837
matched configurations (mhn_onestep b=256 a=0.5 vs rocchio m=1 w=1): mean |difference| 0.0122, identical on 66.0% of queries, delta correlation 0.942

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | -0.0076 | 0.0142 | 0.36 | rocchio m=1 w=0.5 |
| mhn | -0.0173 | 0.0217 | 0.20 | mhn b=24 a=0.6 |
| mhn_onestep | -0.0153 | 0.0254 | 0.20 | mhn_onestep b=1 a=1 |

### Beta phase transition of the Hopfield dynamics

| beta | mean iterations | fraction converged | ndcg@10 at alpha=0 | best alpha | ndcg@10 at best alpha |
|---|---|---|---|---|---|
| 1 | 5.9 | 1.00 | 0.0108 | 1 | 0.4721 |
| 2 | 7.8 | 1.00 | 0.0120 | 1 | 0.4721 |
| 4 | 11.3 | 1.00 | 0.0121 | 1 | 0.4721 |
| 8 | 19.1 | 1.00 | 0.0112 | 1 | 0.4721 |
| 12 | 28.1 | 0.68 | 0.0098 | 0.8 | 0.4735 |
| 16 | 27.7 | 0.58 | 0.0138 | 0.8 | 0.4784 |
| 24 | 27.5 | 0.48 | 0.0594 | 0.6 | 0.4796 |
| 32 | 25.0 | 0.62 | 0.2039 | 1 | 0.4721 |
| 64 | 10.6 | 0.92 | 0.4391 | 1 | 0.4721 |
| 128 | 6.0 | 0.98 | 0.4512 | 0.6 | 0.4838 |
| 256 | 5.8 | 0.94 | 0.4468 | 0.6 | 0.4792 |

## scifact / BAAI/bge-base-en-v1.5  (300 queries, metric ndcg@10)

dense ndcg@10: 0.7404

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.6863 | -0.0541 | [-0.0854, -0.0243] |
| rocchio | rocchio m=1 w=0.25 | 0.7448 | +0.0044 | [-0.0028, +0.0116] |
| mhn | mhn b=128 a=0.8 | 0.7485 | +0.0081 | [-0.0001, +0.0164] |
| mhn_onestep | mhn_onestep b=128 a=0.6 | 0.7466 | +0.0062 | [-0.0036, +0.0164] |

### Hopfield against Rocchio and against one step, same queries

best Hopfield (mhn b=128 a=0.8) minus best Rocchio (rocchio m=1 w=0.25): +0.0037 [+0.0006, +0.0078]
best Hopfield minus best one-step (mhn_onestep b=128 a=0.6): +0.0019 [-0.0034, +0.0083]
per-query delta correlation, best non-dense configurations (mhn b=128 a=0.8 vs rocchio m=1 w=0.25): 0.897
matched configurations (mhn_onestep b=256 a=0.5 vs rocchio m=1 w=1): mean |difference| 0.0146, identical on 91.3% of queries, delta correlation 0.875

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | -0.0014 | 0.0081 | 0.48 | rocchio m=1 w=0.25 |
| mhn | +0.0050 | 0.0059 | 0.76 | mhn b=128 a=0.8 |
| mhn_onestep | -0.0000 | 0.0097 | 0.66 | mhn_onestep b=256 a=0.8 |

### Beta phase transition of the Hopfield dynamics

| beta | mean iterations | fraction converged | ndcg@10 at alpha=0 | best alpha | ndcg@10 at best alpha |
|---|---|---|---|---|---|
| 1 | 4.4 | 1.00 | 0.0000 | 1 | 0.7404 |
| 2 | 5.1 | 1.00 | 0.0000 | 1 | 0.7404 |
| 4 | 6.3 | 1.00 | 0.0000 | 1 | 0.7404 |
| 8 | 8.5 | 1.00 | 0.0019 | 1 | 0.7404 |
| 12 | 10.7 | 1.00 | 0.0020 | 1 | 0.7404 |
| 16 | 13.0 | 1.00 | 0.0019 | 1 | 0.7404 |
| 24 | 18.0 | 1.00 | 0.0010 | 1 | 0.7404 |
| 32 | 24.5 | 0.77 | 0.1162 | 1 | 0.7404 |
| 64 | 4.8 | 1.00 | 0.6886 | 0.8 | 0.7433 |
| 128 | 3.1 | 1.00 | 0.7091 | 0.8 | 0.7485 |
| 256 | 2.7 | 1.00 | 0.6999 | 0.8 | 0.7448 |

### Delta of mhn b=128 a=0.8 vs dense by number of relevant documents per query

| relevant docs | queries | mean delta |
|---|---|---|
| 1 | 277 | +0.0046 |
| 2 | 14 | +0.0559 |
| 3-5 | 9 | +0.0398 |

## nfcorpus / BAAI/bge-base-en-v1.5  (323 queries, metric ndcg@10)

dense ndcg@10: 0.3737

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.3216 | -0.0521 | [-0.0708, -0.0327] |
| rocchio | rocchio m=3 w=0.5 | 0.3833 | +0.0096 | [+0.0020, +0.0173] |
| mhn | mhn b=256 a=0.6 | 0.3828 | +0.0091 | [+0.0007, +0.0181] |
| mhn_onestep | mhn_onestep b=256 a=0.6 | 0.3827 | +0.0090 | [+0.0011, +0.0168] |

### Hopfield against Rocchio and against one step, same queries

best Hopfield (mhn b=256 a=0.6) minus best Rocchio (rocchio m=3 w=0.5): -0.0005 [-0.0084, +0.0081]
best Hopfield minus best one-step (mhn_onestep b=256 a=0.6): +0.0001 [-0.0034, +0.0042]
per-query delta correlation, best non-dense configurations (mhn b=256 a=0.6 vs rocchio m=3 w=0.5): 0.477
matched configurations (mhn_onestep b=256 a=0.5 vs rocchio m=1 w=1): mean |difference| 0.0139, identical on 77.4% of queries, delta correlation 0.889

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | +0.0076 | 0.0036 | 0.98 | rocchio m=3 w=0.5 |
| mhn | +0.0059 | 0.0034 | 0.98 | mhn b=256 a=0.6 |
| mhn_onestep | +0.0064 | 0.0042 | 0.90 | mhn_onestep b=256 a=0.6 |

### Beta phase transition of the Hopfield dynamics

| beta | mean iterations | fraction converged | ndcg@10 at alpha=0 | best alpha | ndcg@10 at best alpha |
|---|---|---|---|---|---|
| 1 | 4.0 | 1.00 | 0.0116 | 1 | 0.3737 |
| 2 | 4.4 | 1.00 | 0.0117 | 1 | 0.3737 |
| 4 | 5.0 | 1.00 | 0.0116 | 1 | 0.3737 |
| 8 | 6.1 | 1.00 | 0.0107 | 1 | 0.3737 |
| 12 | 7.1 | 1.00 | 0.0116 | 1 | 0.3737 |
| 16 | 8.0 | 1.00 | 0.0118 | 1 | 0.3737 |
| 24 | 10.0 | 1.00 | 0.0117 | 1 | 0.3737 |
| 32 | 13.2 | 1.00 | 0.0185 | 1 | 0.3737 |
| 64 | 14.4 | 0.64 | 0.2948 | 1 | 0.3737 |
| 128 | 3.6 | 1.00 | 0.3342 | 0.6 | 0.3807 |
| 256 | 3.0 | 1.00 | 0.3354 | 0.6 | 0.3828 |

### Delta of mhn b=256 a=0.6 vs dense by number of relevant documents per query

| relevant docs | queries | mean delta |
|---|---|---|
| 1 | 23 | +0.0000 |
| 2 | 23 | +0.0350 |
| 3-5 | 40 | +0.0020 |
| 6-10 | 43 | +0.0097 |
| >10 | 194 | +0.0085 |

## arguana / BAAI/bge-base-en-v1.5  (1406 queries, metric ndcg@10)

dense ndcg@10: 0.6392

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.4948 | -0.1444 | [-0.1619, -0.1267] |
| rocchio | rocchio m=1 w=2 | 0.6978 | +0.0585 | [+0.0484, +0.0680] |
| mhn | mhn b=128 a=0 | 0.7028 | +0.0636 | [+0.0516, +0.0754] |
| mhn_onestep | mhn_onestep b=64 a=0.2 | 0.7030 | +0.0638 | [+0.0526, +0.0744] |

### Hopfield against Rocchio and against one step, same queries

best Hopfield (mhn b=128 a=0) minus best Rocchio (rocchio m=1 w=2): +0.0050 [-0.0007, +0.0112]
best Hopfield minus best one-step (mhn_onestep b=64 a=0.2): -0.0003 [-0.0046, +0.0045]
per-query delta correlation, best non-dense configurations (mhn b=128 a=0 vs rocchio m=1 w=2): 0.869
matched configurations (mhn_onestep b=256 a=0.5 vs rocchio m=1 w=1): mean |difference| 0.0008, identical on 99.5% of queries, delta correlation 0.996

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | +0.0590 | 0.0052 | 1.00 | rocchio m=1 w=2 |
| mhn | +0.0605 | 0.0056 | 1.00 | mhn b=128 a=0 |
| mhn_onestep | +0.0613 | 0.0055 | 1.00 | mhn_onestep b=64 a=0.2 |

### Beta phase transition of the Hopfield dynamics

| beta | mean iterations | fraction converged | ndcg@10 at alpha=0 | best alpha | ndcg@10 at best alpha |
|---|---|---|---|---|---|
| 1 | 4.0 | 1.00 | 0.0003 | 1 | 0.6394 |
| 2 | 5.0 | 1.00 | 0.0003 | 1 | 0.6394 |
| 4 | 5.9 | 1.00 | 0.0003 | 1 | 0.6394 |
| 8 | 7.8 | 1.00 | 0.0003 | 1 | 0.6394 |
| 12 | 9.8 | 1.00 | 0.0003 | 1 | 0.6394 |
| 16 | 12.2 | 1.00 | 0.0003 | 1 | 0.6394 |
| 24 | 21.0 | 0.97 | 0.0420 | 1 | 0.6394 |
| 32 | 7.4 | 0.97 | 0.7009 | 0 | 0.7009 |
| 64 | 2.9 | 1.00 | 0.7026 | 0 | 0.7026 |
| 128 | 2.1 | 1.00 | 0.7028 | 0 | 0.7028 |
| 256 | 2.1 | 1.00 | 0.7028 | 0 | 0.7028 |

## fiqa / BAAI/bge-base-en-v1.5  (648 queries, metric ndcg@10)

dense ndcg@10: 0.4062

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.2514 | -0.1548 | [-0.1778, -0.1335] |
| rocchio | rocchio m=3 w=0.25 | 0.4097 | +0.0035 | [-0.0007, +0.0079] |
| mhn | mhn b=256 a=0.8 | 0.4076 | +0.0014 | [-0.0046, +0.0074] |
| mhn_onestep | mhn_onestep b=128 a=0.8 | 0.4063 | +0.0001 | [-0.0053, +0.0050] |

### Hopfield against Rocchio and against one step, same queries

best Hopfield (mhn b=256 a=0.8) minus best Rocchio (rocchio m=3 w=0.25): -0.0021 [-0.0080, +0.0030]
best Hopfield minus best one-step (mhn_onestep b=128 a=0.8): +0.0013 [-0.0018, +0.0047]
per-query delta correlation, best non-dense configurations (mhn b=256 a=0.8 vs rocchio m=3 w=0.25): 0.478
matched configurations (mhn_onestep b=256 a=0.5 vs rocchio m=1 w=1): mean |difference| 0.0161, identical on 84.3% of queries, delta correlation 0.915

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | +0.0016 | 0.0026 | 0.72 | rocchio m=3 w=0.25 |
| mhn | -0.0006 | 0.0022 | 0.36 | mhn b=256 a=0.8 |
| mhn_onestep | -0.0022 | 0.0030 | 0.02 | mhn_onestep b=1 a=1 |

### Beta phase transition of the Hopfield dynamics

| beta | mean iterations | fraction converged | ndcg@10 at alpha=0 | best alpha | ndcg@10 at best alpha |
|---|---|---|---|---|---|
| 1 | 4.2 | 1.00 | 0.0000 | 1 | 0.4062 |
| 2 | 5.0 | 1.00 | 0.0000 | 1 | 0.4062 |
| 4 | 6.3 | 1.00 | 0.0000 | 1 | 0.4062 |
| 8 | 8.6 | 1.00 | 0.0000 | 1 | 0.4062 |
| 12 | 11.0 | 1.00 | 0.0000 | 1 | 0.4062 |
| 16 | 13.4 | 1.00 | 0.0000 | 1 | 0.4062 |
| 24 | 17.9 | 1.00 | 0.0004 | 1 | 0.4062 |
| 32 | 25.6 | 0.99 | 0.0007 | 1 | 0.4062 |
| 64 | 13.9 | 0.65 | 0.2913 | 1 | 0.4062 |
| 128 | 3.4 | 1.00 | 0.3416 | 0.8 | 0.4069 |
| 256 | 2.9 | 1.00 | 0.3410 | 0.8 | 0.4076 |

### Delta of mhn b=256 a=0.8 vs dense by number of relevant documents per query

| relevant docs | queries | mean delta |
|---|---|---|
| 1 | 220 | -0.0023 |
| 2 | 184 | +0.0008 |
| 3-5 | 188 | +0.0018 |
| 6-10 | 50 | +0.0117 |
| >10 | 6 | +0.0529 |

## scidocs / BAAI/bge-base-en-v1.5  (1000 queries, metric ndcg@10)

dense ndcg@10: 0.2172

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.1578 | -0.0595 | [-0.0695, -0.0488] |
| rocchio | rocchio m=3 w=1 | 0.2230 | +0.0058 | [+0.0015, +0.0101] |
| mhn | mhn b=128 a=0.8 | 0.2214 | +0.0042 | [+0.0009, +0.0074] |
| mhn_onestep | mhn_onestep b=128 a=0.6 | 0.2225 | +0.0053 | [+0.0014, +0.0092] |

### Hopfield against Rocchio and against one step, same queries

best Hopfield (mhn b=128 a=0.8) minus best Rocchio (rocchio m=3 w=1): -0.0016 [-0.0058, +0.0025]
best Hopfield minus best one-step (mhn_onestep b=128 a=0.6): -0.0011 [-0.0037, +0.0016]
per-query delta correlation, best non-dense configurations (mhn b=128 a=0.8 vs rocchio m=3 w=1): 0.411
matched configurations (mhn_onestep b=256 a=0.5 vs rocchio m=1 w=1): mean |difference| 0.0124, identical on 80.4% of queries, delta correlation 0.897

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | +0.0033 | 0.0020 | 0.92 | rocchio m=5 w=1 |
| mhn | +0.0029 | 0.0025 | 0.82 | mhn b=128 a=0.8 |
| mhn_onestep | +0.0028 | 0.0021 | 0.94 | mhn_onestep b=128 a=0.5 |

### Beta phase transition of the Hopfield dynamics

| beta | mean iterations | fraction converged | ndcg@10 at alpha=0 | best alpha | ndcg@10 at best alpha |
|---|---|---|---|---|---|
| 1 | 4.4 | 1.00 | 0.0008 | 1 | 0.2172 |
| 2 | 5.0 | 1.00 | 0.0009 | 1 | 0.2172 |
| 4 | 6.4 | 1.00 | 0.0012 | 1 | 0.2172 |
| 8 | 8.6 | 1.00 | 0.0013 | 1 | 0.2172 |
| 12 | 11.3 | 1.00 | 0.0014 | 1 | 0.2172 |
| 16 | 14.5 | 1.00 | 0.0016 | 1 | 0.2172 |
| 24 | 27.2 | 0.69 | 0.0018 | 1 | 0.2172 |
| 32 | 29.8 | 0.01 | 0.0063 | 1 | 0.2172 |
| 64 | 7.4 | 0.98 | 0.1925 | 0.8 | 0.2176 |
| 128 | 3.6 | 1.00 | 0.2041 | 0.8 | 0.2214 |
| 256 | 3.0 | 1.00 | 0.2024 | 0.8 | 0.2213 |

### Delta of mhn b=128 a=0.8 vs dense by number of relevant documents per query

| relevant docs | queries | mean delta |
|---|---|---|
| 2 | 1 | +0.0000 |
| 3-5 | 999 | +0.0042 |

## trec-covid / BAAI/bge-base-en-v1.5  (50 queries, metric ndcg@10)

dense ndcg@10: 0.7807

### Best configuration per family, tuned on the full test set (optimistic)

| family | best config | mean | delta vs dense | 95% CI |
|---|---|---|---|---|
| bm25 | bm25 | 0.6213 | -0.1594 | [-0.2149, -0.1050] |
| rocchio | rocchio m=10 w=2 | 0.8185 | +0.0378 | [+0.0135, +0.0656] |
| mhn | mhn b=64 a=0.8 | 0.8186 | +0.0379 | [+0.0115, +0.0659] |
| mhn_onestep | mhn_onestep b=64 a=0.4 | 0.8190 | +0.0383 | [+0.0045, +0.0734] |

### Hopfield against Rocchio and against one step, same queries

best Hopfield (mhn b=64 a=0.8) minus best Rocchio (rocchio m=10 w=2): +0.0001 [-0.0187, +0.0197]
best Hopfield minus best one-step (mhn_onestep b=64 a=0.4): -0.0004 [-0.0259, +0.0231]
per-query delta correlation, best non-dense configurations (mhn b=64 a=0.8 vs rocchio m=10 w=2): 0.740
matched configurations (mhn_onestep b=256 a=0.5 vs rocchio m=1 w=1): mean |difference| 0.0263, identical on 50.0% of queries, delta correlation 0.927

### Split-half selection (50 random halves): choose config on half A, score delta vs dense on half B

| family | mean delta | std | fraction of halves with delta > 0 | most often chosen |
|---|---|---|---|---|
| rocchio | +0.0209 | 0.0164 | 0.88 | rocchio m=10 w=2 |
| mhn | +0.0276 | 0.0136 | 0.98 | mhn b=64 a=0.8 |
| mhn_onestep | +0.0236 | 0.0134 | 0.94 | mhn_onestep b=64 a=0.4 |

### Beta phase transition of the Hopfield dynamics

| beta | mean iterations | fraction converged | ndcg@10 at alpha=0 | best alpha | ndcg@10 at best alpha |
|---|---|---|---|---|---|
| 1 | 4.7 | 1.00 | 0.0054 | 0.8 | 0.8041 |
| 2 | 5.6 | 1.00 | 0.0057 | 0.8 | 0.8055 |
| 4 | 6.7 | 1.00 | 0.0057 | 0.8 | 0.8047 |
| 8 | 9.7 | 1.00 | 0.0057 | 0.8 | 0.8042 |
| 12 | 12.5 | 1.00 | 0.0040 | 0.8 | 0.8024 |
| 16 | 13.3 | 1.00 | 0.0048 | 0.8 | 0.8017 |
| 24 | 15.3 | 1.00 | 0.0072 | 0.8 | 0.8009 |
| 32 | 21.3 | 1.00 | 0.0053 | 0.8 | 0.8013 |
| 64 | 25.1 | 0.28 | 0.3517 | 0.8 | 0.8186 |
| 128 | 6.8 | 1.00 | 0.7070 | 0.8 | 0.8029 |
| 256 | 6.7 | 0.92 | 0.7118 | 0.8 | 0.8074 |
