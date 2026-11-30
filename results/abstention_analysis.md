# Cross-dataset abstention: AUROC(signal) - AUROC(max cosine)

Best beta is tuned on the scored data (optimistic). Split half chooses beta on one half of
the queries and scores the other half, 50 repeats.

| encoder | target | signal | max cosine | best beta | best-beta diff [95% CI] | split-half diff (std) | halves > 0 | modal beta |
|---|---|---|---|---|---|---|---|---|
| bge-base-en-v1.5 | arguana | neg_energy_query | 1.000 | 24 | +0.000 [+0.000, +0.000] | -0.000 (0.000) | 0.00 | 24 |
| bge-base-en-v1.5 | arguana | neg_energy_state | 1.000 | 64 | -0.461 [-0.490, -0.432] | -0.476 (0.014) | 0.00 | 64 |
| bge-base-en-v1.5 | arguana | neg_drift | 1.000 | 32 | +0.000 [+0.000, +0.000] | +0.000 (0.000) | 0.00 | 32 |
| bge-base-en-v1.5 | arguana | neg_entropy | 1.000 | 32 | -0.005 [-0.010, -0.002] | -0.005 (0.002) | 0.00 | 32 |
| bge-base-en-v1.5 | fiqa | neg_energy_query | 0.929 | 128 | +0.001 [+0.000, +0.002] | +0.001 (0.001) | 0.72 | 128 |
| bge-base-en-v1.5 | fiqa | neg_energy_state | 0.929 | 64 | -0.301 [-0.330, -0.273] | -0.299 (0.013) | 0.00 | 64 |
| bge-base-en-v1.5 | fiqa | neg_drift | 0.929 | 256 | +0.000 [-0.000, +0.000] | -0.000 (0.003) | 0.42 | 256 |
| bge-base-en-v1.5 | fiqa | neg_entropy | 0.929 | 12 | -0.080 [-0.104, -0.058] | -0.080 (0.011) | 0.00 | 12 |
| bge-base-en-v1.5 | nfcorpus | neg_energy_query | 0.875 | 128 | +0.001 [-0.000, +0.002] | +0.001 (0.002) | 0.90 | 128 |
| bge-base-en-v1.5 | nfcorpus | neg_energy_state | 0.875 | 64 | -0.136 [-0.172, -0.101] | -0.137 (0.020) | 0.00 | 64 |
| bge-base-en-v1.5 | nfcorpus | neg_drift | 0.875 | 256 | -0.000 [-0.001, +0.000] | -0.001 (0.003) | 0.36 | 256 |
| bge-base-en-v1.5 | nfcorpus | neg_entropy | 0.875 | 64 | -0.203 [-0.238, -0.170] | -0.204 (0.019) | 0.00 | 64 |
| bge-base-en-v1.5 | scidocs | neg_energy_query | 0.985 | 32 | +0.007 [+0.004, +0.011] | +0.007 (0.002) | 0.98 | 32 |
| bge-base-en-v1.5 | scidocs | neg_energy_state | 0.985 | 64 | -0.240 [-0.264, -0.217] | -0.238 (0.010) | 0.00 | 64 |
| bge-base-en-v1.5 | scidocs | neg_drift | 0.985 | 256 | -0.000 [-0.000, +0.000] | -0.000 (0.002) | 0.02 | 256 |
| bge-base-en-v1.5 | scidocs | neg_entropy | 0.985 | 16 | -0.266 [-0.296, -0.234] | -0.272 (0.013) | 0.00 | 16 |
| bge-base-en-v1.5 | scifact | neg_energy_query | 0.945 | 64 | +0.001 [-0.002, +0.003] | +0.000 (0.001) | 0.62 | 64 |
| bge-base-en-v1.5 | scifact | neg_energy_state | 0.945 | 128 | -0.430 [-0.467, -0.394] | -0.440 (0.018) | 0.00 | 128 |
| bge-base-en-v1.5 | scifact | neg_drift | 0.945 | 256 | +0.000 [+0.000, +0.000] | -0.000 (0.000) | 0.00 | 256 |
| bge-base-en-v1.5 | scifact | neg_entropy | 0.945 | 32 | -0.298 [-0.340, -0.257] | -0.311 (0.015) | 0.00 | 32 |
| bge-base-en-v1.5 | trec-covid | neg_energy_query | 0.975 | 24 | +0.021 [+0.010, +0.036] | +0.021 (0.006) | 1.00 | 24 |
| bge-base-en-v1.5 | trec-covid | neg_energy_state | 0.975 | 128 | -0.200 [-0.282, -0.126] | -0.207 (0.037) | 0.00 | 128 |
| bge-base-en-v1.5 | trec-covid | neg_drift | 0.975 | 24 | +0.022 [+0.010, +0.038] | +0.021 (0.008) | 1.00 | 24 |
| bge-base-en-v1.5 | trec-covid | neg_entropy | 0.975 | 12 | -0.123 [-0.188, -0.057] | -0.148 (0.045) | 0.00 | 8 |
| all-MiniLM-L6-v2 | arguana | neg_energy_query | 1.000 | 32 | +0.000 [+0.000, +0.000] | -0.000 (0.000) | 0.00 | 24 |
| all-MiniLM-L6-v2 | arguana | neg_energy_state | 1.000 | 64 | -0.350 [-0.378, -0.324] | -0.347 (0.012) | 0.00 | 64 |
| all-MiniLM-L6-v2 | arguana | neg_drift | 1.000 | 64 | +0.000 [+0.000, +0.000] | -0.000 (0.000) | 0.00 | 32 |
| all-MiniLM-L6-v2 | arguana | neg_entropy | 1.000 | 16 | -0.109 [-0.126, -0.094] | -0.108 (0.008) | 0.00 | 16 |
| all-MiniLM-L6-v2 | fiqa | neg_energy_query | 0.952 | 24 | +0.012 [+0.007, +0.016] | +0.012 (0.002) | 1.00 | 24 |
| all-MiniLM-L6-v2 | fiqa | neg_energy_state | 0.952 | 8 | -0.133 [-0.160, -0.108] | -0.133 (0.013) | 0.00 | 8 |
| all-MiniLM-L6-v2 | fiqa | neg_drift | 0.952 | 256 | +0.000 [+0.000, +0.000] | -0.000 (0.000) | 0.00 | 256 |
| all-MiniLM-L6-v2 | fiqa | neg_entropy | 0.952 | 8 | -0.133 [-0.158, -0.108] | -0.133 (0.013) | 0.00 | 8 |
| all-MiniLM-L6-v2 | nfcorpus | neg_energy_query | 0.850 | 64 | +0.002 [-0.000, +0.003] | +0.001 (0.002) | 0.80 | 64 |
| all-MiniLM-L6-v2 | nfcorpus | neg_energy_state | 0.850 | 4 | -0.314 [-0.346, -0.279] | -0.325 (0.024) | 0.00 | 64 |
| all-MiniLM-L6-v2 | nfcorpus | neg_drift | 0.850 | 64 | +0.001 [+0.000, +0.001] | +0.001 (0.000) | 0.96 | 64 |
| all-MiniLM-L6-v2 | nfcorpus | neg_entropy | 0.850 | 24 | -0.132 [-0.155, -0.107] | -0.132 (0.014) | 0.00 | 24 |
| all-MiniLM-L6-v2 | scidocs | neg_energy_query | 0.956 | 16 | +0.032 [+0.026, +0.039] | +0.034 (0.003) | 1.00 | 16 |
| all-MiniLM-L6-v2 | scidocs | neg_energy_state | 0.956 | 32 | -0.143 [-0.162, -0.124] | -0.145 (0.009) | 0.00 | 32 |
| all-MiniLM-L6-v2 | scidocs | neg_drift | 0.956 | 256 | +0.000 [+0.000, +0.000] | -0.000 (0.000) | 0.24 | 256 |
| all-MiniLM-L6-v2 | scidocs | neg_entropy | 0.956 | 16 | -0.307 [-0.334, -0.280] | -0.317 (0.011) | 0.00 | 16 |
| all-MiniLM-L6-v2 | scifact | neg_energy_query | 0.962 | 16 | +0.013 [+0.004, +0.021] | +0.012 (0.003) | 1.00 | 16 |
| all-MiniLM-L6-v2 | scifact | neg_energy_state | 0.962 | 32 | -0.399 [-0.430, -0.366] | -0.403 (0.022) | 0.00 | 32 |
| all-MiniLM-L6-v2 | scifact | neg_drift | 0.962 | 64 | +0.000 [-0.000, +0.000] | -0.001 (0.007) | 0.10 | 64 |
| all-MiniLM-L6-v2 | scifact | neg_entropy | 0.962 | 16 | -0.339 [-0.381, -0.297] | -0.343 (0.022) | 0.00 | 16 |
| all-MiniLM-L6-v2 | trec-covid | neg_energy_query | 0.995 | 16 | +0.005 [+0.002, +0.008] | +0.005 (0.001) | 1.00 | 16 |
| all-MiniLM-L6-v2 | trec-covid | neg_energy_state | 0.995 | 64 | -0.107 [-0.153, -0.070] | -0.106 (0.030) | 0.00 | 64 |
| all-MiniLM-L6-v2 | trec-covid | neg_drift | 0.995 | 12 | +0.004 [+0.002, +0.007] | +0.004 (0.001) | 1.00 | 12 |
| all-MiniLM-L6-v2 | trec-covid | neg_entropy | 0.995 | 4 | -0.369 [-0.425, -0.313] | -0.382 (0.045) | 0.00 | 4 |
