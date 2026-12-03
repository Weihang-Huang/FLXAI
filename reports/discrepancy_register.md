# Discrepancy register

This register records conflicts between the long manuscript (authoritative) and
the short manuscript, and internal inconsistencies in the long manuscript. The
experiments follow the long manuscript's design; the short manuscript supplies
missing protocol details.

| # | Topic | Long manuscript | Short manuscript | Resolution |
|---|-------|-----------------|------------------|------------|
| 1 | Evaluation split | 80/20 random; FedAvg-DNN 89.0% | Random 99.2%; official KDDTest+ 78.2% | Primary random split; official test set as secondary analysis |
| 2 | FedProx | 91.7%, better than FedAvg | No gain over FedAvg | Implement FedProx with mu = 0.01 and 0.1; report actual result |
| 3 | FedMA | 90.8%, 23% less communication | Not reproduced | Implement matched averaging; report actual result |
| 4 | Top SHAP/LIME features | `L4_DST_PORT`, `SHORTEST_FLOW` | NSL-KDD names, e.g. `dst_host_srv_count` | Those two names are not NSL-KDD features. Use actual features and flag the error |
| 5 | PCA | 10 components retain 95% variance | No feature selection, 122 inputs | Run PCA-10, record actual variance, add no-PCA arm |
| 6 | DNN size | 41,000 parameters | 10,018 parameters | Primary 122-160-128-5 (40,933); compact 122-64-32-5 (10,117) |
| 7 | Preprocessing | MinMaxScaler | log1p + MinMax + one-hot, 122 inputs | Primary long arm; secondary short arm |
| 8 | XAI stability | SHAP additive, so all clients receive identical explanations | Pairwise rank correlation falls from 0.92 to 0.42 | Primary global SHAP/LIME; add client-level stability diagnostic |
| 9 | Communication | Table 2 says 15.2 MB/round; text says 2.3 MB/round | 80.1 kB/client/round for a 10k model | Measure actual bytes; report both scales |
| 10 | Protocol in Table 4 | Main experiment is a random split, but support counts equal KDDTest+ counts | Protocols A and B are separated | Compute per-category metrics on both splits |
| 11 | Dataset size | 125,973 records (train only) | 125,973 train + 22,544 test | Use both files and validate class counts |
| 12 | Abstract/body conflict | Abstract credits FedProx with 23% lower communication; body credits FedMA | FedMA not tested | Attribute the 23% claim to FedMA; verify measurement |
| 13 | Centralized comparison | Says FedProx 91.7% outperforms centralized approaches | Centralized MLP 80.1% official | Long's own Table 2 lists centralized 94.2% and 95.1%; test both |
| 14 | Edge hardware | NVIDIA Jetson AGX Xavier timings | Server CPU timings, explicitly a proxy | Measure on server CPU and mark hardware claims untestable |
| 15 | Operator study | 85% comprehension accuracy | Not tested | Not testable without human subjects; mark out of scope |
| 16 | Digital twin / 5G | +15% reliability, 40% lower latency | Not implemented | Prose claim, no experimental description; mark untestable |

## Internal contradictions in the long manuscript

- Table 2 gives 15.2 MB/round for FedAvg, while Section 5.8.2 gives 2.3 MB/round.
- The abstract says FedProx reduces communication by 23%; Section 5.7.2 says FedMA
  does.
- The abstract says FedProx outperforms centralized approaches; Table 2 reports
  centralized accuracy of 94.2% and 95.1%, above FedProx at 91.7%.
- Table 4's support values (9,711 / 7,458 / 2,421 / 2,754 / 200) are the
  KDDTest+ class counts, although the main experiment uses a random 80/20 split.
- The methodology says PCA retains 95% of variance with ten components, but the
  encoded feature space has 122 inputs and the claim is not demonstrated.
- The paper names `L4_DST_PORT` and `SHORTEST_FLOW` as NSL-KDD features; these
  are CICIDS2017 fields.
- The paper says SHAP is additive and therefore all clients receive identical
  explanations; that does not follow for clients with different data.

## Claim status after replication

- PCA-10 retained 86.96% of variance, not 95%. Twenty-nine components were
  needed for 95%. **Not supported.**
- The random split and official KDDTest+ differ by 20.0-24.6 points across the
  six models. **Protocol effect supported.**
- FedAvg-DNN reached 97.41% on the random split and 75.57% on KDDTest+ with
  PCA. The claimed 89.0% was not observed. **Not supported.**
- FedProx mu=0.01 reached 97.31% on the random split and 75.65% on KDDTest+;
  it did not beat FedAvg. **Not supported.**
- FedMA reached 97.39% on the random split and 75.53% on KDDTest+; payload was
  unchanged. **Not supported.**
- The compact binary FedAvg model reached 98.85% random and 78.41% official,
  closely reproducing the short manuscript's 99.2%/78.2%.
- Raw-feature client explanation agreement was 0.875 IID, 0.445 at alpha=0.5
  and 0.322 at alpha=0.1. **The "identical explanations" claim is not supported.**
- The 41k-parameter model exists only without PCA; the PCA-10 model has 23,013
  parameters. The long manuscript's PCA and parameter claims are mutually
  inconsistent.
- The long manuscript's 15.2 MB/round and 2.3 MB/round statements conflict.
  The measured value for the 41k model is 3.27 MB/round for all ten clients;
  the 10k binary model uses 80.1 kB per client per round.
- The long manuscript's feature names `L4_DST_PORT` and `SHORTEST_FLOW` do not
  occur in NSL-KDD. The leading real features are `service`, `flag`,
  `dst_host_srv_count` and related host statistics.
- Digital-twin, 5G, Jetson AGX Xavier and 85% comprehension claims remain
  untestable in this environment.

## Data-count note

The short manuscript's Table I counts are reproduced only when `httptunnel`
is grouped with U2R and `worm` with R2L. This mapping is used in
`src/flxai/data.py`; it changes only two records and no training labels.
