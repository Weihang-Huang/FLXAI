# Replication report: FL-XAI intrusion detection on NSL-KDD

## Executive summary

The long manuscript (`FL XAI for IIoT ver01E_clean(2).docx`) was treated as the
authoritative specification. The short manuscript
(`FL_Edge_IDS_ICDSEC2026_ver03(2).docx`) supplied exact protocol details where
the long manuscript is silent. Both manuscripts were read in full; the original
files were not modified.

The replication was run with five seeds, ten simulated clients and twenty
communication rounds. The main outcomes are:

- The evaluation protocol dominates every modelling choice. A binary compact
  FedAvg detector reaches **98.85%** on a random 80/20 split and **78.41%** on
  the official KDDTest+, a gap of about **20 points**. This closely reproduces
  the short manuscript's 99.2%/78.2%.
- The long manuscript's FedAvg figure of **89.0%** is not reproduced. Five-class
  FedAvg reaches 97.41% on the random split and 75.57% on KDDTest+ with PCA;
  with log transforms and no PCA it reaches 98.93% and 77.45%.
- **FedProx does not improve on FedAvg** (97.31% vs 97.41% on the random split;
  75.65% vs 75.57% on KDDTest+). The long manuscript's 91.7% claim is not
  supported.
- **FedMA is statistically indistinguishable from FedAvg** (97.39% vs 97.41%)
  and uses the same payload; the claimed 23% communication saving is not
  reproduced.
- Ten PCA components retain **86.96%** of variance, not 95%. Twenty-nine
  components are needed for 95% on the 122-input encoding.
- The long manuscript's top features, `L4_DST_PORT` and `SHORTEST_FLOW`, are
  not NSL-KDD fields. The actual leading features are `service`, `flag`,
  `dst_host_srv_count` and related host-level statistics.
- Client-level explanations are not identical: pairwise permutation-importance
  agreement falls from **0.875** with IID clients to **0.445** at Dirichlet
  alpha=0.5 and **0.322** at alpha=0.1.
- The compact binary model has **10,018 parameters**, **40.1 kB** and
  **80.1 kB** of client traffic per round, matching the short manuscript's
  footprint.

The overall picture is that the long manuscript's architecture is implementable
and its qualitative concerns are real, but several of its headline numbers and
one of its feature claims are not supported. The short manuscript's
protocol-controlled findings are largely reproduced.

## 1. Authority and deviations

The precedence rule was: long manuscript wins on design and claims; short
manuscript fills gaps. The detailed conflict table is in
`reports/discrepancy_register.md`. The main deviations forced by missing or
contradictory information are:

- DNN: 122-160-128-5 (40,933 parameters), the smallest fully connected network
  matching the long manuscript's 41k-parameter statement. A compact
  122-64-32-5 model (10,117 five-class parameters) is used for short-manuscript
  comparisons. The short manuscript's 10,018-parameter figure refers to a
  two-output binary head; the binary arm here uses exactly 10,018 parameters.
- Autoencoder: 122-64-32-64-122 with a 32-5 head, trained with a joint
  reconstruction and classification loss.
- LSTM: the encoded input is treated as a sequence of length 122 with one
  channel and 64 hidden units.
- Random forest: 100 trees. XGBoost: 200 histogram trees. Logistic regression:
  multinomial, 2,000 iterations.
- Centralized neural models use 40 epochs to match 20 rounds x 2 local epochs.
  The LSTM and autoencoder use 20 epochs. The LSTM uses Adam (learning rate
  0.001) because SGD did not train it; all other federated models use SGD with
  learning rate 0.1 and no momentum.
- FedMA is implemented as activation-matched layer-wise averaging for fully
  connected hidden layers, with Hungarian assignment. It is validated on a
  permutation-recovery test.
- RF and XGBoost cannot be averaged as parameters; their federated variants
  would be prediction ensembles and are not presented as FedAvg. The primary
  federated comparison uses the parametric models.
- All timings are one-thread server CPU measurements. The long manuscript's
  Jetson AGX Xavier timings cannot be reproduced here.

## 2. Data verification

The original NSL-KDD files were downloaded from the public mirror and verified
against the short manuscript's MD5 hashes:

| File | MD5 | Rows |
|---|---|---|
| `KDDTrain+.txt` | `f5592a95d1d1428348dfa6ca9652a800` | 125,973 |
| `KDDTest+.txt` | `7c6d1b1af246690766394920d6b4c751` | 22,544 |

The category counts match the short manuscript exactly:

| Category | KDDTrain+ | KDDTest+ |
|---|---:|---:|
| Normal | 67,343 | 9,711 |
| DoS | 45,927 | 7,458 |
| Probe | 11,656 | 2,421 |
| R2L | 995 | 2,754 |
| U2R | 52 | 200 |
| Total | 125,973 | 22,544 |

The test set contains 3,750 records (16.6%) from 17 attack types absent from
training, confirming the protocol hazard described in the short manuscript.
To obtain the published R2L/U2R counts, `httptunnel` is grouped with U2R and
`worm` with R2L; this is documented in `src/flxai/data.py`.

## 3. Preprocessing

The primary arm follows the long manuscript: one-hot encoding of
`protocol_type`, `service` and `flag` over the vocabulary found in both files,
MinMax scaling, and PCA to ten components. The encoded space has 122 inputs.
A secondary arm uses log1p on `duration`, `src_bytes` and `dst_bytes`, MinMax
scaling and no PCA, matching the short manuscript's preprocessing.

**PCA check.** Ten components retain **86.96%** of variance. The first 29
components reach **95.14%**. The long manuscript's claim that ten components
retain 95% is therefore false for this encoding.

Splits:

- Random: stratified 80/20 hold-out of KDDTrain+, five seeds.
- Official: all KDDTrain+ for training, KDDTest+ for testing, five seeds.

All preprocessing is fitted on training data only. No test data is used for
model selection or scaling.

## 4. Centralized results and the protocol effect

Five-class accuracy (%), mean +/- sample standard deviation over five seeds.
PCA-10 is the long manuscript's primary preprocessing.

| Model | Random | Official KDDTest+ | Gap |
|---|---:|---:|---:|
| Logistic regression | 96.13 +/- 0.09 | 74.94 +/- 0.00 | 21.2 |
| Random forest | 99.54 +/- 0.02 | 77.17 +/- 0.16 | 22.4 |
| XGBoost | 99.49 +/- 0.02 | 76.70 +/- 0.56 | 22.8 |
| DNN | 98.53 +/- 0.15 | 75.74 +/- 1.12 | 22.8 |
| Autoencoder | 96.92 +/- 0.08 | 72.32 +/- 0.93 | 24.6 |
| LSTM | 98.16 +/- 0.19 | 73.79 +/- 1.62 | 24.4 |

The DNN arms show the same effect:

| DNN preprocessing | Random | Official | Binary random | Binary official |
|---|---:|---:|---:|---:|
| PCA-10 | 98.53 +/- 0.15 | 75.74 +/- 1.12 | 98.64 | 77.67 |
| No PCA | 99.23 +/- 0.04 | 77.00 +/- 0.76 | 99.25 | 78.45 |
| Log + no PCA | 99.66 +/- 0.05 | 76.54 +/- 0.89 | 99.69 | 78.43 |

Every model gains about twenty points when the test data are a random hold-out
of the training file. The random forest is the strongest random-split model,
which is consistent with the long manuscript's qualitative claim, but its 99.5%
is above the claimed 96%.

## 5. Federated results

Five-class accuracy (%), mean +/- sample standard deviation over five seeds.
All runs use ten clients, full participation, twenty rounds and two local
epochs.

### 5.1 Random split, PCA-10, IID clients

| Method | Accuracy | Macro-F1 | Binary accuracy |
|---|---:|---:|---:|
| FedAvg-DNN | 97.41 +/- 0.26 | 0.661 | 97.81 |
| FedProx-DNN, mu=0.01 | 97.31 +/- 0.22 | 0.639 | 97.72 |
| FedProx-DNN, mu=0.1 | 96.95 +/- 0.07 | 0.578 | 97.51 |
| FedMA-DNN | 97.39 +/- 0.24 | 0.651 | 97.78 |

FedProx mu=0.01 is not better than FedAvg. Mu=0.1 is worse. FedMA is
indistinguishable from FedAvg. The long manuscript's 89.0%, 91.7% and 90.8%
values are not reproduced under this protocol.

### 5.2 Official KDDTest+, PCA-10, IID clients

| Method | Accuracy | Macro-F1 | Binary accuracy |
|---|---:|---:|---:|
| FedAvg-DNN | 75.57 +/- 1.23 | 0.480 | 77.67 |
| FedProx-DNN, mu=0.01 | 75.65 +/- 1.20 | 0.481 | 77.70 |
| FedProx-DNN, mu=0.1 | 72.77 +/- 0.43 | 0.467 | 74.70 |
| FedMA-DNN | 75.53 +/- 1.27 | 0.479 | 77.64 |

Again, FedProx gives no meaningful gain, and mu=0.1 hurts. FedMA is the same
as FedAvg. The official-split results are about twenty points below the random
split.

### 5.3 Other federated arms

| Setting | Accuracy | Binary accuracy |
|---|---:|---:|
| FedAvg, no PCA, log, random | 98.93 +/- 0.10 | 98.97 |
| FedAvg, no PCA, log, official | 77.45 +/- 0.43 | 78.50 |
| FedAvg, compact binary, log, random | 98.85 +/- 0.16 | 98.85 |
| FedAvg, compact binary, log, official | 78.41 +/- 0.75 | 78.41 |
| FedAvg-LR, PCA, random | 95.45 +/- 0.13 | 96.23 |

The compact binary arm is the closest reproduction of the short manuscript:
98.85% vs 99.2% on the random split and 78.41% vs 78.2% on KDDTest+. Its model
has exactly 10,018 parameters and 40.1 kB, and its payload is 80.1 kB per
client per round, matching the short manuscript's 80.1 kB. A single-seed
binary Dirichlet check reached 98.60% at alpha=0.5 and 96.01% at alpha=0.1;
these values are used only for the explanation-stability comparison.

### 5.4 Dirichlet label skew (random split, PCA-10)

| Method | alpha=0.5 | alpha=0.1 |
|---|---:|---:|
| FedAvg | 97.32 +/- 0.30 | 94.70 +/- 2.71 |
| FedProx mu=0.01 | 97.26 +/- 0.29 | 94.65 +/- 2.80 |
| FedProx mu=0.1 | 96.85 +/- 0.14 | 93.72 +/- 2.62 |
| FedMA | 97.31 +/- 0.29 | 94.28 +/- 2.90 |

The mean accuracy falls as skew increases, and the seed-to-seed spread grows
substantially at alpha=0.1. FedProx does not recover the loss. This supports
the short manuscript's qualitative conclusion and contradicts the long
manuscript's FedProx claim.

## 6. Explanation results

Explanations were computed for the seed-0 FedAvg model. The raw-feature model
uses the no-PCA, no-log arm; PCA-space results are projected back to the 41
original features through the PCA loadings.

### 6.1 Leading features (IID clients, raw features)

| Rank | SHAP (mean abs) | Permutation importance | LIME |
|---:|---|---|---|
| 1 | service | dst_host_srv_count | service |
| 2 | flag | service | flag |
| 3 | dst_host_srv_count | dst_host_same_src_port_rate | dst_host_srv_count |
| 4 | dst_host_serror_rate | flag | dst_host_rerror_rate |
| 5 | same_srv_rate | dst_host_rerror_rate | protocol_type |

SHAP and permutation importance agree with Spearman rho = 0.838 over all 41
features. PCA-space projections also put `service`, `flag` and
`protocol_type` at the top. None of the rankings contains `L4_DST_PORT` or
`SHORTEST_FLOW`, because those fields do not exist in NSL-KDD.

### 6.2 Client-level stability

Mean pairwise Spearman correlation between client permutation-importance
rankings:

| Partition | Five-class, raw features | Binary, raw features | PCA space (five-class) |
|---|---:|---:|---:|
| IID | 0.875 +/- 0.059 | 0.929 +/- 0.050 | 0.964 +/- 0.028 |
| Dirichlet alpha=0.5 | 0.445 +/- 0.255 | 0.510 +/- 0.246 | not run |
| Dirichlet alpha=0.1 | 0.322 +/- 0.276 | 0.385 +/- 0.294 | not run |

The binary arm is the closest match to the short manuscript, whose IID,
alpha=0.5 and alpha=0.1 values are 0.92, 0.69 and 0.42. The direction is the
same in both arms: agreement falls sharply as label skew increases. PCA
compresses the feature space and makes client rankings look much more
consistent than they are at the level of the original features. Under strong
label skew, some clients have near-zero or even negative rank agreement with
others. The long manuscript's statement that SHAP is additive and therefore
all clients receive identical explanations is not supported.

### 6.3 Deletion test

Top-k features were set to their training mean; accuracy was measured on 5,000
test records.

| k | SHAP order | Permutation order | Random order |
|---:|---:|---:|---:|
| 0 | 97.96 | 97.96 | 97.96 |
| 1 | 95.72 | 97.26 | 97.90 |
| 3 | 94.68 | 92.20 | 97.47 |
| 5 | 67.42 | 89.68 | 96.91 |
| 10 | 82.86 | 82.48 | 95.27 |
| 15 | 54.22 | 72.26 | 88.57 |

The SHAP ranking is more faithful than the permutation ranking at small k,
although the curve is not monotone. This direction agrees with the short
manuscript's finding that SHAP was the more faithful of the two rankings.

## 7. Edge-side cost

Measured on one server CPU thread with a PyTorch implementation.

| Quantity | 41k five-class model | 10k binary model |
|---|---:|---:|
| Parameters | 40,933 | 10,018 |
| Model size, float32 | 163.7 kB | 40.1 kB |
| Traffic per client per round | 327.5 kB | 80.1 kB |
| Traffic, 10 clients x 20 rounds | 65.5 MB | 16.0 MB |
| Local update, 2 epochs, 1,000 records | 20.2 ms | 16.4 ms |
| Local update, 2 epochs, 5,000 records | 101.5 ms | 79.1 ms |
| Local update, 2 epochs, 12,600 records | 246.9 ms | 198.3 ms |
| Inference latency, one record (median / p95) | 57 / 74 us | 54 / 98 us |
| Batch throughput, 1,024 records | 0.96 M records/s | 2.00 M records/s |

The long manuscript's 15.2 MB/round in Table 2 is inconsistent with its own
text (2.3 MB/round) and with the measured 3.27 MB/round for all ten clients
with the 41k model. The short manuscript's 80.1 kB/client/round is reproduced
exactly by the 10k binary model. The 43.2 s/round and Jetson AGX Xavier claims
are not comparable to a server CPU measurement and were not replicated.

## 8. Claim-by-claim verdicts

| ID | Claim | Observed | Verdict |
|---|---|---|---|
| C1 | PCA-10 retains 95% variance | 86.96%; 29 PCs needed for 95% | Not supported |
| C2 | RF is strongest, 96% | RF 99.54% random, 77.17% official; strongest on random | Partially replicated |
| C3 | FedAvg-DNN 89.0% after 20 rounds | 97.41% random, 75.57% official | Not supported |
| C4 | FedProx 91.7%, beats FedAvg | 97.31% vs 97.41%; official 75.65% vs 75.57% | Not supported |
| C5 | FedMA 90.8%, 23% less communication | 97.39% vs 97.41%; same payload | Not supported |
| C6 | SHAP/LIME top features are `L4_DST_PORT` and `SHORTEST_FLOW` | Fields absent from NSL-KDD; top are service/flag/dst_host_srv_count | Not supported |
| C7 | All clients receive identical explanations | rho = 0.875 IID, 0.445 alpha=0.5, 0.322 alpha=0.1 | Not supported |
| C8 | 41k parameters, 15.2 MB/round, 43.2 s/round | 40,933 no-PCA; 3.27 MB/round all clients; 0.25 s/update | Partially replicated |
| C9 | Digital twin +15% reliability, 40% lower latency | No implementation or experiment | Untestable |
| C10 | 85% operator comprehension | No human study | Untestable |

Short-manuscript claims:

| Claim | Observed | Verdict |
|---|---|---|
| Random split about 99.2%, official about 78.2% | 98.85% and 78.41% (compact binary FedAvg) | Replicated |
| Protocol gap about twenty points | 20.0-24.6 points across models | Replicated |
| FedProx gives no gain | 97.31% vs 97.41%; official 75.65% vs 75.57% | Replicated |
| Explanation agreement falls with label skew | five-class 0.875 -> 0.445 -> 0.322; binary 0.929 -> 0.510 -> 0.385 | Replicated directionally |
| Model 10,018 parameters, 40.1 kB | 10,018 parameters, 40.1 kB | Replicated |
| 80.1 kB per client per round | 80.1 kB | Replicated |

## 9. Why the long manuscript's numbers differ

1. **Protocol mixing.** The random split and the official test set differ by
   about twenty points. A figure of 89% sits between our random and official
   results, which suggests that the long manuscript's number came from a
   different split, a different preprocessing pipeline or a mixture of both.
2. **PCA versus model size.** A 122-input DNN with hidden layers 160/128 has
   40,933 parameters, matching the long manuscript's 41k claim. The same
   network on ten PCA inputs has only 23,013 parameters. The long manuscript
   simultaneously claims ten PCA components and 41k parameters; those two
   statements are inconsistent. The reported federated payload also depends on
   which model is used.
3. **FedProx and FedMA setting.** All ten clients participate in every round
   and run only two local epochs, so client drift is limited. This is exactly
   the setting in which a proximal term has little room to help. A strong
   proximal term (mu=0.1) mainly slows local fitting. The long manuscript's
   gains would require a different participation pattern, more local steps or
   a different non-IID partition.
4. **Feature names.** `L4_DST_PORT` and `SHORTEST_FLOW` belong to CICIDS2017,
   not NSL-KDD. The long manuscript's XAI discussion appears to have been
   carried over from a different dataset.
5. **Explanation aggregation.** A global SHAP plot describes an average over
   records. It does not establish that each client's model relies on the same
   evidence. PCA-space agreement (0.964) is much higher than raw-feature
   agreement (0.875) because PCA compresses many correlated features into a
   few components.
6. **Communication accounting.** The long manuscript reports 15.2 MB/round in
   one table and 2.3 MB/round in the text. The measured value for the 41k model
   is 3.27 MB/round for all ten clients. The 10k binary model moves 80.1 kB per
   client per round, or 0.80 MB/round for ten clients, matching the short
   manuscript.
7. **Hardware.** The long manuscript's 43.2 s/round and Jetson AGX Xavier
   claims cannot be compared with a one-thread server CPU. The short
   manuscript explicitly presents its timings as a server proxy, which is the
   approach followed here.

## 10. Limitations

- One dataset only. NSL-KDD is not edge or industrial traffic; it is used
  because it is public and widely used, which makes protocol effects easy to
  isolate.
- Clients are simulated on one machine with full participation.
- The primary model is a small MLP. The LSTM and autoencoder are secondary
  baselines with architecture choices that the long manuscript does not
  specify.
- The stability analysis uses one trained model per partition, permutation
  importance on up to 3,000 local records and 150 explained records for SHAP.
- PCA-space explanations are projected through loadings and are approximate.
- No differential privacy, secure aggregation or leakage attack is evaluated.
  Data stay local in the simulator, but no formal privacy claim is made.
- FedMA is a matched-averaging implementation for fully connected layers, not
  the full official FedMA codebase.
- The long manuscript's digital twin, 5G, edge-hardware and human-comprehension
  claims are not tested.

## 11. Reproduction

See `README.md` for commands. The main artifacts are:

- `results/aggregated/centralized_summary.csv`
- `results/aggregated/federated_summary.csv`
- `results/aggregated/paired_comparisons.csv`
- `results/aggregated/xai_summary.csv`
- `results/aggregated/edge_cost.json`
- `results/aggregated/claim_verdicts.csv`
- `results/figures/fig1_protocol_gap.png` ... `fig7_edge_cost.png`
- `results/runs/` for per-run JSON, predictions and final weights

Environment: Python 3.13.2, numpy 2.1.3, pandas 2.3.3, scikit-learn 1.9.0,
torch 2.9.0, xgboost 3.3.0, shap 0.52.0, lime 0.2.0.1, matplotlib 3.11.0,
scipy 1.18.0. Final runs used CPU with five seeds.

## 12. Data and code availability

The original NSL-KDD files are public. The copies used here are verified by the
MD5 hashes above. The replication code and result files are in this `research`
directory. The original manuscripts remain unchanged in `old_manuscript/`.

## 13. Extension: hybrid detector above 0.9 official macro-F1

A hybrid of a known-attack XGBoost classifier and a fixed expert-rule layer reaches **0.936 +/- 0.005** binary official macro-F1 (central, five seeds) and **0.909 +/- 0.005** (federated compact, five seeds). The full method, ablation, threshold sensitivity, random-split trade-off and leakage audit are in eports/hybrid_extension.md.
