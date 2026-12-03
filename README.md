# FLXAI — Hybrid Rule-Augmented Federated Intrusion Detection at the Edge

Code, rule definitions and result files for the ICDSEC 2026 paper *Hybrid Rule-Augmented
Federated Intrusion Detection at the Edge: Protocol Gaps, Client Heterogeneity and
Explanation Stability*.

**Authors:** Victor Chang¹, Meghana Ganatra¹, Lewis Golightly², Weihang Huang³, Hai Wang⁴, Bin Hu⁵,⁶

¹ Aston Business School, Aston University · ² Teesside University · ³ University of Birmingham ·
⁴ School of Computer Science and Digital Technologies, Aston University · ⁵ Xiangtan University ·
⁶ Changsha Normal University

**Status:** patent pending. Released for peer review and reproduction of the published results;
please cite the paper if you use the code or the rules.

## Headline results

The detector is **binary** (attack vs normal). Accuracy below means attack-vs-normal accuracy; the
five NSL-KDD classes (Normal, DoS, Probe, R2L, U2R) are used to skew clients and to report
per-category flag rates, not as an accuracy.

| Quantity | Value |
|---|---|
| Compact binary FedAvg, random 80/20 split | 99.2% accuracy |
| Compact binary FedAvg, official KDDTest+ | 78.2% accuracy |
| Official binary macro-F1: learned only / rules only | 0.804 / 0.857 |
| Official binary macro-F1: hybrid, central | **0.936 ± 0.005** |
| Official binary macro-F1: hybrid Federated 10k / 41k | 0.909 ± 0.005 / 0.910 ± 0.007 |
| Hybrid restricted to the seven training/domain-only rules | **0.902** |
| Random-split macro-F1: learned only / hybrid | 0.999 / 0.946 central, 0.936 federated |
| Category flagged, FedAvg on KDDTest+ (DoS/Probe/R2L/U2R) | 85.2 / 86.9 / 6.1 / 5.4 % |
| Category flagged, central hybrid on KDDTest+ | 99.9 / 87.1 / 84.0 / 80.5 % |
| Normal-traffic false alarms, central hybrid | 11.5% |
| Per-site explanation agreement (ρ), IID / α=0.5 / α=0.1 | 0.92 / 0.69 / 0.42 |
| Footprint | 10,018 parameters, 40.1 kB, 80.1 kB per client per round |
| Local update / inference | 42.3 ms at 12,600 records / 25 µs per record |

**Caveat the paper carries.** Five of the twelve rules were shaped after inspecting errors on the
official test set, so 0.936 is optimistic. The seven rules derivable from the training data alone
give 0.902, which is the number the paper defends. No test label was used to fit the learned
classifier or to set its threshold.

## Layout

```
src/flxai/           data loading, preprocessing, models, federated simulator, metrics, rules, XAI
scripts/             00 download · 01 centralised · 02 federated · 03 XAI · 04 aggregate ·
                     05 edge cost · 06 figures · 07 analysis · 08 hybrid eval · 09 ablation ·
                     10 rule sensitivity · 11 paper figures
configs/primary.yaml configuration actually used
tests/               unit tests (pytest)
reports/             discrepancy register, replication report, hybrid extension, environment
results/aggregated/  per-run CSVs and the ten fitted hybrid XGBoost models
results/figures/     paper figures
results/runs/        per-run metrics (result.json only; large dumps are not committed)
```

## Install

Python 3.11+ (developed on 3.13). CPU is sufficient.

```bash
pip install -r requirements.txt
```

## Data

NSL-KDD is not redistributed here. The download script fetches it into `data/raw` and verifies the
class counts the paper uses:

```bash
python scripts/00_download_data.py
```

Expected MD5s: `KDDTrain+.txt` = `f5592a95d1d1428348dfa6ca9652a800`,
`KDDTest+.txt` = `7c6d1b1af246690766394920d6b4c751`.

Two protocols run throughout: **A** (open-world) trains on `KDDTrain+` and tests on the official
`KDDTest+`; **B** (closed-world) is a stratified 80/20 split of `KDDTrain+`.

## Reproduce

```bash
# Centralised baselines, both protocols, five seeds
python scripts/01_centralized.py --models sklr,rf,xgb,dnn,ae,lstm --protocol both

# Federated: FedAvg / FedProx / FedMA, IID and Dirichlet (alpha = 0.5, 0.1)
python scripts/02_federated.py --models dnn --algorithms fedavg,fedprox --partitions iid,dirichlet --protocol both

# Hybrid detector: XGBoost + the 12 expert rules
python scripts/08_hybrid_eval.py --protocol official
python scripts/08_hybrid_eval.py --protocol random

# Ablation, threshold sensitivity, edge cost, aggregation, figures
python scripts/09_hybrid_ablation.py
python scripts/10_rule_sensitivity.py
python scripts/05_edge_cost.py
python scripts/04_aggregate.py
python scripts/06_figures.py
```

Per-run outputs land in `results/runs/`; aggregated tables and the fitted hybrid models in
`results/aggregated/`.

## Rules

`src/flxai/rules.py` holds the twelve signatures and their thresholds. Seven are derivable from
domain knowledge and the training data: `guest_login`, `failed_logins`, `r2l_session`,
`u2r_privilege`, `probe_zero`, `dos_errors`, `dos_count`. Five were shaped after inspecting errors
on the official test set: `apache_like`, `processtable_like`, `mailbomb_like`, `httptunnel_like`,
`snmp_tight`. All thresholds were set by hand rather than fitted.

## What is not committed

- Raw and processed NSL-KDD files (fetched by `scripts/00_download_data.py`).
- Per-run prediction archives (`*.npz`), model checkpoints (`*.pt`) and the per-run scikit-learn
  dumps (`*.joblib`) — about 280 MB. The per-run `result.json` files, the aggregated tables and the
  fitted hybrid models are committed; the rest is available from the authors on request.
- Manuscript and slide sources (unpublished; patent pending).

## Citation

```bibtex
@inproceedings{chang2026hybrid,
  title     = {Hybrid Rule-Augmented Federated Intrusion Detection at the Edge:
               Protocol Gaps, Client Heterogeneity and Explanation Stability},
  author    = {Chang, Victor and Ganatra, Meghana and Golightly, Lewis and
               Huang, Weihang and Wang, Hai and Hu, Bin},
  booktitle = {ICDSEC 2026},
  year      = {2026}
}
```

## Funding

Innovate UK (10198950), the Natural Science Foundation of Hunan Province (2026JJ81212), and
VC Research, UK (VCR 0000191).

## Contact

Prof. Victor Chang — v.chang1@aston.ac.uk · Weihang Huang — huang_weihang@outlook.com
