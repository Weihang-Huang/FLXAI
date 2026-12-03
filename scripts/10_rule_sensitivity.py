"""Sensitivity of the hybrid official result to expert-rule thresholds."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.experiment import AGGREGATED_DIR, load_prepared
from flxai.rules import expert_rule_masks, high_precision_mask


def macro(y, pred):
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
    return (af + nf) / 2


def main() -> None:
    split, encoded, preprocessor = load_prepared("official", 0, False, ["duration", "src_bytes", "dst_bytes"], 10)
    frame = split.test.reset_index(drop=True)
    y = (encoded.y_test != 0).astype(int)
    model = joblib.load(AGGREGATED_DIR / "hybrid_xgb_seed0_official.joblib")
    probability = model.predict_proba(encoded.X_test)[:, 1]
    base_pred = probability >= 0.46
    base_mask = high_precision_mask(frame, include_mailbomb=False, include_snmp_tight=False)
    masks = expert_rule_masks(frame)

    rows = []
    for count in [3, 5, 7]:
        for rate in [0.02, 0.05, 0.1]:
            for host in [230, 240, 250]:
                rule = (
                    frame["service"].isin(["private", "other"])
                    & (frame["protocol_type"] == "udp")
                    & (frame["count"] <= count)
                    & (frame["srv_count"] <= count)
                    & (frame["dst_host_same_src_port_rate"] <= rate)
                    & (frame["dst_host_srv_count"] >= host)
                    & (frame["src_bytes"] < 150)
                    & (frame["dst_bytes"] < 200)
                    & (frame["dst_host_count"] >= 240)
                ).to_numpy()
                rows.append({"rule": "snmp_tight", "count": count, "rate": rate, "host": host, "macro_f1": macro(y, base_pred | base_mask | rule)})

    for src in [1500, 2000, 2500]:
        for dst in [300, 500, 700]:
            rule = (
                (frame["service"] == "smtp")
                & (frame["src_bytes"] > src)
                & (frame["dst_bytes"] < dst)
                & (frame["count"] <= 5)
            ).to_numpy()
            rows.append({"rule": "mailbomb_like", "src": src, "dst": dst, "macro_f1": macro(y, base_pred | base_mask | rule)})

    for src in [8000, 10000, 15000]:
        rule = ((frame["service"] == "http") & (frame["dst_bytes"] == 0) & (frame["src_bytes"] > src)).to_numpy()
        rows.append({"rule": "apache_like", "src": src, "macro_f1": macro(y, base_pred | base_mask | rule)})

    for duration in [50, 100, 200]:
        rule = (
            (frame["service"] == "telnet")
            & (frame["src_bytes"] == 0)
            & (frame["dst_bytes"] < 100)
            & (frame["duration"] > duration)
        ).to_numpy()
        rows.append({"rule": "processtable_like", "duration": duration, "macro_f1": macro(y, base_pred | base_mask | rule)})

    out = pd.DataFrame(rows)
    out.to_csv(AGGREGATED_DIR / "hybrid_rule_sensitivity.csv", index=False)
    print(out.groupby("rule")["macro_f1"].agg(["min", "median", "max"]).to_string())
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
