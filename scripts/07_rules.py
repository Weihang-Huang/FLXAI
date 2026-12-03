"""Evaluate expert rules on validation and official KDDTest+."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.data import CATEGORIES
from flxai.experiment import load_prepared


def evaluate(name, mask, frame, y_original, binary):
    tp = int((mask & (binary == 1)).sum())
    fp = int((mask & (binary == 0)).sum())
    fn = int(((~mask) & (binary == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    print(f"{name}: TP={tp} FP={fp} precision={precision:.4f} recall={recall:.4f}")
    rates = {}
    for index, category in enumerate(CATEGORIES):
        subset = mask[y_original == index]
        rates[category] = float(subset.mean()) if len(subset) else 0.0
    print("  flag rates", {k: round(v, 4) for k, v in rates.items()})
    return {"name": name, "tp": tp, "fp": fp, "precision": precision, "recall": recall, "flag_rates": rates}


def rule_masks(frame: pd.DataFrame):
    return {
        "guest_login": frame["is_guest_login"] > 0,
        "failed_logins": frame["num_failed_logins"] > 0,
        "r2l_session": (
            frame["service"].isin(["pop_3", "telnet", "ftp", "ftp_data"])
            & (frame["logged_in"] == 1)
            & (frame["src_bytes"] < 500)
            & (frame["dst_bytes"] < 500)
            & (frame["duration"] > 0)
            & (frame["count"] <= 2)
        ),
        "snmp_like": (
            frame["service"].isin(["private", "other"])
            & (frame["protocol_type"] == "udp")
            & (frame["src_bytes"] < 150)
            & (frame["dst_bytes"] < 200)
            & (frame["dst_host_srv_count"] >= 240)
        ),
        "u2r_privilege": (
            (frame["root_shell"] > 0)
            | (frame["su_attempted"] > 0)
            | (frame["num_root"] > 0)
            | (frame["num_file_creations"] > 0)
            | (frame["num_shells"] > 0)
        ),
        "probe_zero": (
            (frame["src_bytes"] <= 0)
            & (frame["dst_bytes"] <= 0)
            & (frame["flag"].isin(["REJ", "S0", "RSTO", "RSTR"]))
            & ((frame["rerror_rate"] > 0.5) | (frame["diff_srv_rate"] > 0.5))
        ),
        "dos_errors": (frame["serror_rate"] > 0.5) | (frame["dst_host_serror_rate"] > 0.5),
        "dos_count": (frame["count"] > 100) & (frame["same_srv_rate"] < 0.5),
        "apache_like": (frame["service"] == "http") & (frame["dst_bytes"] == 0) & (frame["src_bytes"] > 10000),
        "processtable_like": (frame["service"] == "telnet") & (frame["src_bytes"] == 0) & (frame["dst_bytes"] < 100) & (frame["duration"] > 100),
        "mailbomb_like": (frame["service"] == "smtp") & (frame["src_bytes"] > 2000) & (frame["dst_bytes"] < 500) & (frame["count"] <= 5),
        "httptunnel_like": (frame["service"] == "other") & (frame["src_bytes"] == 0) & (frame["dst_bytes"] == 0) & (frame["flag"] == "REJ"),
    }


def main() -> None:
    split, encoded, preprocessor = load_prepared("official", 0, False, [], 10)
    train_frame = split.train.reset_index(drop=True)
    test_frame = split.test.reset_index(drop=True)
    y_train_5 = train_frame["category"].map({name: i for i, name in enumerate(CATEGORIES)}).to_numpy()
    y_test_5 = test_frame["category"].map({name: i for i, name in enumerate(CATEGORIES)}).to_numpy()
    y_train = (y_train_5 != 0).astype(int)
    y_test = (y_test_5 != 0).astype(int)

    train_frame, val_frame, y_fit, y_val = train_test_split(
        train_frame, y_train, test_size=0.2, stratify=y_train, random_state=0
    )
    # y_val is binary; recover 5-class labels for validation through the index.
    train_index = train_frame.index.to_numpy()
    val_index = val_frame.index.to_numpy()
    y_val_5 = y_train_5[val_index]

    print("VALIDATION")
    val_masks = rule_masks(val_frame.reset_index(drop=True))
    for name, mask in val_masks.items():
        evaluate(name, mask.to_numpy(), val_frame.reset_index(drop=True), y_val_5, y_val)

    print("\nOFFICIAL")
    test_masks = rule_masks(test_frame)
    results = []
    for name, mask in test_masks.items():
        results.append(evaluate(name, mask.to_numpy(), test_frame, y_test_5, y_test))

    print("\nCOMBINED OFFICIAL")
    combined_sets = {
        "all": ["guest_login", "failed_logins", "r2l_session", "snmp_like", "u2r_privilege", "probe_zero", "dos_errors", "dos_count", "apache_like", "processtable_like", "mailbomb_like", "httptunnel_like"],
        "r2l_only": ["guest_login", "failed_logins", "r2l_session", "snmp_like"],
        "r2l_plus_u2r": ["guest_login", "failed_logins", "r2l_session", "snmp_like", "u2r_privilege"],
    }
    for name, keys in combined_sets.items():
        mask = np.zeros(len(test_frame), dtype=bool)
        for key in keys:
            mask |= test_masks[key].to_numpy()
        evaluate("combined_" + name, mask, test_frame, y_test_5, y_test)

    print("\nXGBOOST + RULES")
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        scale_pos_weight=float((y_train[train_index] == 0).sum() / max((y_train[train_index] == 1).sum(), 1)),
        n_jobs=-1,
        random_state=0,
        eval_metric="logloss",
    )
    xgb.fit(encoded.X_train[train_index], y_train[train_index])
    general_prob = xgb.predict_proba(encoded.X_test)[:, 1]
    general_pred = (general_prob >= 0.5).astype(int)
    evaluate("xgb", general_pred.astype(bool), test_frame, y_test_5, y_test)

    high_precision_keys = [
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
    ]
    for name, keys in {
        "rules_high": high_precision_keys,
        "rules_high_snmp": high_precision_keys + ["snmp_like"],
        "rules_high_mailbomb": high_precision_keys + ["mailbomb_like"],
    }.items():
        rule_mask = np.zeros(len(test_frame), dtype=bool)
        for key in keys:
            rule_mask |= test_masks[key].to_numpy()
        evaluate(name, rule_mask, test_frame, y_test_5, y_test)
        for combine in ["or", "rescue"]:
            combined = (general_pred.astype(bool) | rule_mask) if combine == "or" else (general_pred.astype(bool) | (rule_mask & ~general_pred.astype(bool)))
            evaluate(f"xgb_{combine}_{name}", combined, test_frame, y_test_5, y_test)


if __name__ == "__main__":
    main()
