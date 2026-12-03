"""Per-label error analysis of the binary official detector."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.experiment import load_prepared


def main() -> None:
    split, encoded, preprocessor = load_prepared("official", 0, False, ["duration", "src_bytes", "dst_bytes"], 10)
    X_train, y_train_5 = encoded.X_train, encoded.y_train
    X_test, y_test_5 = encoded.X_test, encoded.y_test
    y_train = (y_train_5 != 0).astype(int)
    y_test = (y_test_5 != 0).astype(int)

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=0
    )
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        scale_pos_weight=float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1)),
        n_jobs=-1,
        random_state=0,
        eval_metric="logloss",
    )
    model.fit(X_fit, y_fit)
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)

    test = split.test.copy()
    test["pred"] = pred
    test["prob"] = prob
    print("per-label detection")
    grouped = test.groupby("label").agg(count=("pred", "size"), detected=("pred", "sum"), mean_prob=("prob", "mean"))
    grouped["rate"] = grouped["detected"] / grouped["count"]
    print(grouped.sort_values("count", ascending=False).to_string())

    print("\nper-category detection")
    cat = test.groupby("category").agg(count=("pred", "size"), detected=("pred", "sum"), mean_prob=("prob", "mean"))
    cat["rate"] = cat["detected"] / cat["count"]
    print(cat.to_string())

    print("\nservice distribution for selected labels")
    labels = ["normal", "snmpguess", "snmpgetattack", "httptunnel", "named", "worm", "xlock", "xsnoop", "ps", "xterm", "sqlattack"]
    for label in labels:
        subset = test[test.label == label]
        if subset.empty:
            continue
        print(f"\n{label} (n={len(subset)})")
        print(subset["service"].value_counts().head(8).to_string())
        print("flag:", subset["flag"].value_counts().head(6).to_dict())
        print("protocol:", subset["protocol_type"].value_counts().to_dict())
        print("src_bytes median/max:", subset["src_bytes"].median(), subset["src_bytes"].max())
        print("dst_bytes median/max:", subset["dst_bytes"].median(), subset["dst_bytes"].max())
        print("duration median/max:", subset["duration"].median(), subset["duration"].max())

    print("\nmissed vs detected within large unseen labels")
    for label in ["snmpguess", "snmpgetattack", "httptunnel", "mscan", "apache2", "processtable", "saint", "mailbomb"]:
        subset = test[test.label == label]
        if subset.empty:
            continue
        print(label, "n", len(subset), "detected", subset.pred.sum())
        print(subset.groupby("pred")[["src_bytes", "dst_bytes", "duration", "count", "srv_count", "dst_host_srv_count", "dst_host_same_src_port_rate", "rerror_rate", "same_srv_rate"]].median().to_string())


if __name__ == "__main__":
    main()
