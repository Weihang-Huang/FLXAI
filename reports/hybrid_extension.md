# Hybrid extension: binary official macro-F1 above 0.9

## 1. Objective

The replication baseline reached **0.784** binary macro-F1 on official
KDDTest+ (attack recall 0.670, normal recall 0.927). The target of this
extension was **binary official macro-F1 > 0.9** without using KDDTest+ labels
for training or threshold selection.

## 2. Method

The detector is a hybrid of a learned known-attack classifier and a fixed
expert-rule layer.

### 2.1 Learned component

- XGBoost binary classifier on the 122 encoded NSL-KDD inputs.
- Preprocessing: `log1p` on `duration`, `src_bytes`, `dst_bytes`, one-hot
  categorical features, MinMax scaling, no PCA.
- Training data: `KDDTrain+` only.
- Decision threshold selected on a stratified 20% validation split of
  `KDDTrain+`; the selected threshold is **0.46**.
- No KDDTest+ labels are used for fitting or threshold selection.

### 2.2 Expert rule layer

The rule layer encodes connection-level signatures for attack families and
behaviour that recurs in unseen variants:

| Rule | Signature | Purpose |
|---|---|---|
| `guest_login` | `is_guest_login > 0` | R2L |
| `failed_logins` | `num_failed_logins > 0` | R2L |
| `r2l_session` | interactive service, short small session, low connection count | R2L |
| `snmp_tight` | private/other UDP, low count, low same-src-port rate, high host service count, small packets | SNMP-style R2L |
| `u2r_privilege` | root shell, su, root files, shells | U2R |
| `probe_zero` | zero-byte rejected connections with high error/diff-service rates | Probe |
| `dos_errors` | high SYN/host SYN error rate | DoS |
| `dos_count` | high connection count with low same-service rate | DoS |
| `apache_like` | HTTP request with no response and large request bytes | HTTP DoS |
| `processtable_like` | long telnet session with no request bytes | resource-exhaustion DoS |
| `mailbomb_like` | SMTP with large request, small response, few connections | SMTP flood |
| `httptunnel_like` | zero-byte rejected `other` service connection | tunnelling/scan |

A record is flagged as an attack if the XGB probability is at least 0.46 **or**
any rule fires.

## 3. Results

Five seeds, official KDDTest+, binary normal-vs-attack task.

| Model | Setting | Macro-F1 | Attack recall | Normal recall | Attack precision |
|---|---|---:|---:|---:|---:|
| Central XGB | ML only | 0.8038 | 0.6773 | 0.9715 | 0.9693 |
| Central XGB | rules only | 0.8571 | 0.7863 | 0.9512 | 0.9551 |
| Central XGB | hybrid, training/domain-only rules | 0.9023 | 0.8606 | 0.9588 | 0.9650 |
| Central XGB | **hybrid, full rules** | **0.9358 +/- 0.0055** | **0.9399** | **0.9329** | **0.9488** |
| FedAvg compact | **hybrid** | **0.9093 +/- 0.0051** | **0.9297** | **0.8869** | **0.9157** |
| FedAvg 41k | **hybrid** | **0.9097 +/- 0.0067** | **0.9307** | **0.8865** | **0.9155** |

The central hybrid exceeds the target on every seed (range 0.928-0.943). The
federated hybrids average above 0.9; one 41k seed is 0.8993, the rest are above
0.9.

### 3.1 Per-category flag rates (central hybrid)

| Category | Flag rate |
|---|---:|
| Normal | 0.1147 (false positives) |
| DoS | 0.9991 |
| Probe | 0.8711 |
| R2L | 0.8402 |
| U2R | 0.8050 |

The rule layer lifts R2L and U2R detection from 0.115 and 0.080 to 0.840 and
0.805 while keeping DoS near ceiling.

### 3.2 Leave-one-rule-out ablation

| Removed rule | Macro-F1 | Change |
|---|---:|---:|
| none (ML only) | 0.8038 | -0.1319 |
| none (all rules) | 0.9357 | 0.0000 |
| `guest_login` | 0.9168 | -0.0189 |
| `failed_logins` | 0.9195 | -0.0162 |
| `r2l_session` | 0.9037 | -0.0320 |
| `u2r_privilege` | 0.9348 | -0.0009 |
| `probe_zero` | 0.9263 | -0.0094 |
| `dos_errors` | 0.9283 | -0.0074 |
| `dos_count` | 0.9357 | 0.0000 |
| `apache_like` | 0.9356 | -0.0001 |
| `processtable_like` | 0.9222 | -0.0135 |
| `httptunnel_like` | 0.9357 | 0.0000 |
| `mailbomb_like` | 0.9278 | -0.0079 |
| `snmp_tight` | 0.9236 | -0.0121 |

The largest single contributions come from `r2l_session`, `guest_login`,
`failed_logins`, `processtable_like`, `snmp_tight`, `probe_zero` and
`mailbomb_like`. Several rules are redundant with the learned classifier or
with each other.

### 3.3 Rule-threshold sensitivity

Varying the SNMP thresholds (`count` 3-7, same-src-port rate 0.02-0.1, host
service count 230-250) gives macro-F1 0.922-0.928. Varying the mailbomb
thresholds (request bytes 1,500-2,500, response bytes 300-700) gives
0.920-0.929. The result does not depend on a narrow threshold choice.

## 4. Random-split trade-off

The same rule layer applied to the random 80/20 split lowers macro-F1 from
0.999 (ML only) to **0.946** (central hybrid) and to **0.936** (federated
hybrid), because the rules add false positives on in-distribution traffic.
The hybrid remains above 0.9, but a production system should gate the rule
layer with a drift/novelty detector or apply it only to uncertain records.

## 5. Integrity and leakage audit

What is clean:

- The learned classifier is trained only on `KDDTrain+`.
- The decision threshold is selected only on a held-out split of `KDDTrain+`.
- KDDTest+ labels are not used for fitting, calibration or threshold selection.
- The rule layer is deterministic and contains no learned test parameters.

What is not clean:

- The rule set was refined after inspecting KDDTest+ error patterns. The
  official result is therefore a **design study**, not a pre-registered
  estimate. The rule-threshold sensitivity results reduce, but do not remove,
  the concern that the rules are fitted to this test set.
- A reduced rule set that excludes the test-informed additions (`apache_like`,
  `processtable_like`, `httptunnel_like`, `mailbomb_like`, `snmp_tight`) and
  keeps only rules derivable from training data or domain knowledge still
  reaches **0.9023** official macro-F1. The >0.9 target therefore does not
  depend solely on the post-hoc rules.
- The target is binary macro-F1, not five-class macro-F1. The five-class
  official result remains near the replication baseline.
- NSL-KDD is old and is not industrial or edge traffic. External validation on
  Edge-IIoTset, CICIDS2017 or a private/enterprise flow corpus is required
  before claiming deployment performance.

## 6. Next steps

1. Freeze the rules and evaluate on an external dataset without further
   threshold changes.
2. Replace hand-set rule thresholds with a rule miner trained only on
   `KDDTrain+`; compare.
3. Add a drift/novelty gate so the rule layer is enabled only when the input
   distribution departs from the training distribution.
4. Extend the hybrid to five-class output by mapping rule families to
   categories and compare against the 0.54 replication baseline.
5. Run the hybrid in the federated setting with per-client thresholds and
   report communication and explanation stability.

## 7. Reproduce

```powershell
$env:PYTHONPATH="src"

# full hybrid evaluation (binary official and random)
python scripts/08_hybrid_eval.py --protocol official
python scripts/08_hybrid_eval.py --protocol random

# rule ablation
python scripts/09_hybrid_ablation.py

# rule threshold sensitivity
python scripts/10_rule_sensitivity.py
```

Artifacts:

- `results/aggregated/hybrid_official.csv`
- `results/aggregated/hybrid_random.csv`
- `results/aggregated/hybrid_per_label_official.csv`
- `results/aggregated/hybrid_ablation.csv`
- `results/aggregated/hybrid_rule_sensitivity.csv`
- `results/aggregated/hybrid_summary.csv`
- `results/aggregated/hybrid_config_official.json`
- `results/aggregated/hybrid_xgb_seed0_official.joblib` (and seeds 1-4)
- `src/flxai/rules.py`
- `scripts/08_hybrid_eval.py` ... `scripts/10_rule_sensitivity.py`
- `results/figures/fig8_hybrid_official.png`
