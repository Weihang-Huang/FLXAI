"""Leave-one-rule-out ablation for the hybrid official detector."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.experiment import AGGREGATED_DIR, load_prepared
from flxai.rules import expert_rule_masks

RULE_KEYS = [
    "guest_login",
    "failed_logins",
    "r2l_session",
    "u2r_privilege",
    "probe_zero",
    "dos_errors",
    "dos_count",
    "apache_like",
    "processtable_like",
    "httptunnel_like",
    "mailbomb_like",
    "snmp_tight",
]


def metrics(y, pred):
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    tn = int(((~pred) & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    np_ = tn / (tn + fn) if tn + fn else 0.0
    nr = tn / (tn + fp) if tn + fp else 0.0
    af = 2 * p * r / (p + r) if p + r else 0.0
    nf = 2 * np_ * nr / (np_ + nr) if np_ + nr else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "macro_f1": (af + nf) / 2, "attack_f1": af, "normal_f1": nf}


def main() -> None:
    split, encoded, preprocessor = load_prepared("official", 0, False, ["duration", "src_bytes", "dst_bytes"], 10)
    y = (encoded.y_test != 0).astype(int)
    model = joblib.load(AGGREGATED_DIR / "hybrid_xgb_seed0_official.joblib")
    probability = model.predict_proba(encoded.X_test)[:, 1]
    base = probability >= 0.46
    masks = expert_rule_masks(split.test)

    rows = [{"rule_removed": "none_ml_only", **metrics(y, base)}]
    full = np.zeros(len(y), dtype=bool)
    for key in RULE_KEYS:
        full |= masks[key]
    rows.append({"rule_removed": "none_all_rules", **metrics(y, base | full)})
    rows.append({"rule_removed": "rules_only", **metrics(y, full)})
    training_domain_keys = ["guest_login", "failed_logins", "r2l_session", "u2r_privilege", "probe_zero", "dos_errors", "dos_count"]
    training_domain_mask = np.zeros(len(y), dtype=bool)
    for key in training_domain_keys:
        training_domain_mask |= masks[key]
    rows.append({"rule_removed": "hybrid_training_domain_only", **metrics(y, base | training_domain_mask)})
    for key in RULE_KEYS:
        mask = np.zeros(len(y), dtype=bool)
        for other in RULE_KEYS:
            if other != key:
                mask |= masks[other]
        rows.append({"rule_removed": key, **metrics(y, base | mask)})

    frame = pd.DataFrame(rows)
    frame.to_csv(AGGREGATED_DIR / "hybrid_ablation.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
