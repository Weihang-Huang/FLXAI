# Replication specification

## Authority

- Primary target: `old_manuscript/FL XAI for IIoT ver01E_clean(2).docx` (long manuscript).
- Secondary source: `old_manuscript/FL_Edge_IDS_ICDSEC2026_ver03(2).docx` (short manuscript).
- Precedence rule: where the two conflict, the long manuscript's design and claims win.
  The short manuscript is used only to fill in exact protocol details that the long
  manuscript leaves unspecified (for example batch size, local epochs, seeds and
  per-category metrics).
- No result will be forced to match a manuscript number. The long manuscript's
  numbers are treated as claims to test, not as expected outputs.

## Research questions

- RQ1: Can the long manuscript's centralized six-model comparison be reproduced
  on NSL-KDD with its stated 80/20 split and PCA preprocessing?
- RQ2: Does FedAvg with ten clients and twenty rounds reach the claimed accuracy,
  and do FedProx and FedMA improve on it?
- RQ3: Do SHAP and LIME identify the claimed influential features, and are global
  explanations valid for individual clients?
- RQ4: What are the communication, model-size and local-compute costs of the
  replicated federated detector?

## Primary design (long manuscript)

- Dataset: NSL-KDD `KDDTrain+.txt` / `KDDTest+.txt`.
- Prediction task: five classes (Normal, DoS, Probe, R2L, U2R). Binary
  normal-vs-attack metrics are derived by collapsing the attack classes.
- Split: stratified 80/20 hold-out of `KDDTrain+` (Protocol B in the short
  manuscript), five seeds.
- Preprocessing: one-hot encode the three categorical features over the
  vocabulary found in the two files, MinMax scale, PCA to ten components.
- Models: random forest, logistic regression, XGBoost, autoencoder, LSTM, DNN.
- Federated: ten clients, full participation, twenty rounds, two local epochs,
  batch size 128, SGD learning rate 0.1, no momentum.
- FL algorithms: FedAvg, FedProx (mu = 0.01 primary, 0.1 secondary) and FedMA.
- XAI: SHAP and LIME on the global model, mapped back to the 41 original features.

## Secondary analyses

- Protocol A: train on all of `KDDTrain+`, test on the official `KDDTest+`.
- No-PCA arm with log1p on duration/src_bytes/dst_bytes.
- Dirichlet label skew (alpha = 0.5 and 0.1) for FedAvg/FedProx/FedMA.
- Compact DNN (122-64-32-5) matching the short manuscript's 10k-parameter model.
- Client-level explanation stability and deletion test.
- Comparison of SHAP and permutation rankings.

## Claim-to-experiment map

| ID | Claim (long manuscript) | Experiment |
|----|-------------------------|------------|
| C1 | PCA with 10 components retains 95% variance | E1 |
| C2 | RF / XGBoost / DNN are the strongest centralized models (RF 96%) | E2 |
| C3 | FedAvg-DNN reaches 89.0% after 20 rounds | E3 |
| C4 | FedProx-DNN reaches 91.7% and beats FedAvg | E4 |
| C5 | FedMA-DNN reaches 90.8% with 23% less communication | E5 |
| C6 | SHAP/LIME identify `L4_DST_PORT` and `SHORTEST_FLOW` | E6 |
| C7 | SHAP explanations are identical for all clients | E7 |
| C8 | Model is 41k parameters, 15.2 MB/round, 43.2 s/round | E8 |
| C9 | Digital twin improves reliability 15%, latency falls 40% | Not testable here |
| C10 | Operator comprehension reaches 85% | Not testable here |

## Assumptions where the long manuscript is silent

1. DNN architecture is the smallest fully connected network matching the stated
   41k parameters: 122-160-128-5 (40,933 parameters).
2. Compact DNN is 122-64-32-5 (10,117 parameters). The short manuscript's
   10,018 figure refers to a two-output binary head; the difference is 99 output
   parameters.
3. Autoencoder is 122-64-32-64-122 with a 32-5 classifier head, trained with a
   joint reconstruction and classification loss.
4. LSTM treats the 122 encoded inputs as a sequence of length 122 with one
   channel, hidden size 64.
5. Random forest uses 100 trees; XGBoost uses 200 histogram trees.
6. Centralized neural models train for 40 epochs to match 20 rounds x 2 local
   epochs; LSTM and autoencoder use 20 epochs with a lower learning rate.
7. Class weighting is disabled in the primary arm. A class-balanced sensitivity
   arm may be added later.
8. RF and XGBoost cannot be weight-averaged. Their federated variants are
   prediction-averaging ensembles and are reported separately, not as FedAvg.
9. FedMA is implemented as activation-matched layer-wise averaging for fully
   connected hidden layers. Output neurons are class-aligned.
10. Timings are measured on one server CPU thread as a proxy. The long
    manuscript's Jetson AGX Xavier numbers cannot be reproduced on this machine.

## Metrics

- Accuracy, macro-F1, balanced accuracy.
- Per-class precision, recall, F1 and support.
- Binary attack recall, normal recall and per-category flag rate.
- Communication bytes per client per round and total.
- Model parameter count and float32 size.
- Local update time, inference latency and batch throughput.
- Mean and sample standard deviation over five seeds.
- Paired t-tests across seeds, reported as a rough guide given n = 5.

## Success criteria

A claim is:

- **Replicated**: observed direction and magnitude agree with the manuscript
  within one standard deviation or within two accuracy points.
- **Partially replicated**: direction agrees but magnitude differs materially.
- **Not supported**: direction is opposite or the effect is absent.
- **Untestable**: requires hardware, human subjects or an implementation that
  the manuscript does not describe.

## Reproduction rules

- Fix random seeds and record them.
- Fit all preprocessing on training data only.
- Never select or tune on test data.
- Save per-run predictions, metrics, weights and configuration.
- Save data MD5 hashes and environment versions.
- Keep the original manuscripts unchanged.
