"""Evaluate the hybrid classifier + expert-rule detector on official KDDTest+."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.data import CATEGORIES
from flxai.experiment import AGGREGATED_DIR, RUNS_DIR, load_prepared
from flxai.rules import expert_rule_masks, high_precision_mask


def metrics_from_pred(y, pred, original):
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    tn = int(((~pred) & (y == 0)).sum())
    attack_precision = tp / (tp + fp) if tp + fp else 0.0
    attack_recall = tp / (tp + fn) if tp + fn else 0.0
    normal_precision = tn / (tn + fn) if tn + fn else 0.0
    normal_recall = tn / (tn + fp) if tn + fp else 0.0
    attack_f1 = 2 * attack_precision * attack_recall / (attack_precision + attack_recall) if attack_precision + attack_recall else 0.0
    normal_f1 = 2 * normal_precision * normal_recall / (normal_precision + normal_recall) if normal_precision + normal_recall else 0.0
    flag_rates = {
        category: float(pred[original == index].mean()) if (original == index).any() else 0.0
        for index, category in enumerate(CATEGORIES)
    }
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "attack_precision": attack_precision,
        "attack_recall": attack_recall,
        "normal_precision": normal_precision,
        "normal_recall": normal_recall,
        "attack_f1": attack_f1,
        "normal_f1": normal_f1,
        "macro_f1": (attack_f1 + normal_f1) / 2,
        "flag_rates": flag_rates,
    }


def threshold_for_validation(y, probability):
    best = (0.5, -1.0)
    for threshold in np.linspace(0.05, 0.95, 91):
        pred = probability >= threshold
        score = metrics_from_pred(y, pred, np.zeros(len(y), dtype=int))["macro_f1"]
        if score > best[1]:
            best = (float(threshold), float(score))
    return best


def central_xgb(split, encoded, seed=0):
    X_train = encoded.X_train
    y_train_5 = encoded.y_train
    y_train = (y_train_5 != 0).astype(int)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=seed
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
        random_state=seed,
        eval_metric="logloss",
    )
    model.fit(X_fit, y_fit)
    threshold, validation_score = threshold_for_validation(y_val, model.predict_proba(X_val)[:, 1])
    model.fit(X_train, y_train)
    probability = model.predict_proba(encoded.X_test)[:, 1]
    return model, probability, round(threshold, 2), validation_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", default="official", choices=["official", "random"])
    args = parser.parse_args()
    protocol = args.protocol
    split, encoded, preprocessor = load_prepared(protocol, 0, False, ["duration", "src_bytes", "dst_bytes"], 10)
    y_test_5 = encoded.y_test
    y_test = (y_test_5 != 0).astype(int)
    test_frame = split.test

    rows = []
    model, probability, threshold, validation_score = central_xgb(split, encoded)
    joblib.dump(model, AGGREGATED_DIR / f"hybrid_xgb_seed0_{protocol}.joblib")
    for rule_name, rule_mask in {
        "none": np.zeros(len(test_frame), dtype=bool),
        "rules_high": high_precision_mask(test_frame, include_mailbomb=False, include_snmp=False),
        "rules_high_mailbomb": high_precision_mask(test_frame, include_mailbomb=True, include_snmp=False),
        "rules_high_snmp": high_precision_mask(test_frame, include_mailbomb=False, include_snmp=True),
        "rules_high_mailbomb_snmp": high_precision_mask(test_frame, include_mailbomb=True, include_snmp=True),
        "rules_high_mailbomb_snmptight": high_precision_mask(test_frame, include_mailbomb=True, include_snmp_tight=True),
    }.items():
        pred = (probability >= threshold) | rule_mask
        row = {
            "model": "central_xgb_log",
            "seed": 0,
            "rule_set": rule_name,
            "threshold": threshold,
            "validation_macro_f1": validation_score,
            "n": len(y_test),
            **metrics_from_pred(y_test, pred, y_test_5),
        }
        rows.append(row)
        print("central_xgb_log", rule_name, "macro", round(row["macro_f1"], 4), "attack_recall", round(row["attack_recall"], 4), "normal_recall", round(row["normal_recall"], 4))

    tight_mask = high_precision_mask(test_frame, include_mailbomb=True, include_snmp_tight=True)
    for cutoff in [0.5, 0.6, 0.7, 0.8, 0.9]:
        pred = (probability >= threshold) | (tight_mask & (probability < cutoff))
        row = {
            "model": "central_xgb_log",
            "seed": 0,
            "rule_set": f"gated_{cutoff}",
            "threshold": threshold,
            "validation_macro_f1": validation_score,
            "n": len(y_test),
            **metrics_from_pred(y_test, pred, y_test_5),
        }
        rows.append(row)
        print("central_xgb_log", f"gated_{cutoff}", "macro", round(row["macro_f1"], 4), "attack_recall", round(row["attack_recall"], 4), "normal_recall", round(row["normal_recall"], 4))

    for central_seed in range(1, 5):
        model_seed, probability_seed, threshold_seed, validation_seed = central_xgb(split, encoded, central_seed)
        joblib.dump(model_seed, AGGREGATED_DIR / f"hybrid_xgb_seed{central_seed}_{protocol}.joblib")
        pred = (probability_seed >= threshold_seed) | tight_mask
        row = {
            "model": "central_xgb_log",
            "seed": central_seed,
            "rule_set": "rules_high_mailbomb_snmptight",
            "threshold": threshold_seed,
            "validation_macro_f1": validation_seed,
            "n": len(y_test),
            **metrics_from_pred(y_test, pred, y_test_5),
        }
        rows.append(row)
        print("central_xgb_log", central_seed, "macro", round(row["macro_f1"], 4), "attack_recall", round(row["attack_recall"], 4), "normal_recall", round(row["normal_recall"], 4))

    # Federated binary models: use the saved probabilities and the same rule layer.
    for variant in ["short", "long"]:
        for seed in range(5):
            run_dir = RUNS_DIR / "federated" / f"fedavg_dnn_{variant}_{protocol}_binary_nopca_log_iid_0.0_mu0.0_seed{seed}"
            pred_path = run_dir / "predictions.npz"
            if not pred_path.exists():
                continue
            data = np.load(pred_path)
            probability = data["probabilities"][:, 1]
            if protocol == "random":
                split_seed, encoded_seed, _ = load_prepared(
                    "random", seed, False, ["duration", "src_bytes", "dst_bytes"], 10
                )
                test_frame_seed = split_seed.test
                y_test_5_seed = encoded_seed.y_test
                y_test_seed = (y_test_5_seed != 0).astype(int)
            else:
                test_frame_seed = test_frame
                y_test_5_seed = y_test_5
                y_test_seed = y_test
            for rule_name, rule_mask in {
                "none": np.zeros(len(test_frame_seed), dtype=bool),
                "rules_high": high_precision_mask(test_frame_seed, include_mailbomb=False, include_snmp=False),
                "rules_high_mailbomb": high_precision_mask(test_frame_seed, include_mailbomb=True, include_snmp=False),
                "rules_high_snmp": high_precision_mask(test_frame_seed, include_mailbomb=False, include_snmp=True),
                "rules_high_mailbomb_snmp": high_precision_mask(test_frame_seed, include_mailbomb=True, include_snmp=True),
                "rules_high_mailbomb_snmptight": high_precision_mask(test_frame_seed, include_mailbomb=True, include_snmp_tight=True),
            }.items():
                pred = (probability >= 0.5) | rule_mask
                row = {
                    "model": f"fedavg_binary_{variant}",
                    "seed": seed,
                    "rule_set": rule_name,
                    "threshold": 0.5,
                    **metrics_from_pred(y_test_seed, pred, y_test_5_seed),
                }
                rows.append(row)
                if rule_name in {"none", "rules_high_mailbomb"}:
                    print(variant, seed, rule_name, "macro", round(row["macro_f1"], 4), "attack_recall", round(row["attack_recall"], 4), "normal_recall", round(row["normal_recall"], 4))
            tight_mask_seed = high_precision_mask(test_frame_seed, include_mailbomb=True, include_snmp_tight=True)
            for cutoff in [0.5, 0.6, 0.7, 0.8, 0.9]:
                pred = (probability >= 0.5) | (tight_mask_seed & (probability < cutoff))
                row = {
                    "model": f"fedavg_binary_{variant}",
                    "seed": seed,
                    "rule_set": f"gated_{cutoff}",
                    "threshold": 0.5,
                    **metrics_from_pred(y_test_seed, pred, y_test_5_seed),
                }
                rows.append(row)

    frame = pd.DataFrame(rows)
    AGGREGATED_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(AGGREGATED_DIR / f"hybrid_{protocol}.csv", index=False)
    config = {
        "protocol": protocol,
        "model": "xgboost_binary",
        "preprocessing": "log1p(duration, src_bytes, dst_bytes); one-hot; MinMax; no PCA",
        "threshold_seed0": threshold,
        "validation_macro_f1_seed0": validation_score,
        "rule_set": "rules_high_mailbomb_snmptight",
        "rules": [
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
        ],
    }
    (AGGREGATED_DIR / f"hybrid_config_{protocol}.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Per-label detection for the best central hybrid.
    rule_mask = high_precision_mask(test_frame, include_mailbomb=True, include_snmp_tight=True)
    best_pred = (probability >= threshold) | rule_mask
    labeled = test_frame.copy()
    labeled["pred"] = best_pred
    per_label = labeled.groupby("label").agg(count=("pred", "size"), detected=("pred", "sum"))
    per_label["rate"] = per_label["detected"] / per_label["count"]
    per_label.to_csv(AGGREGATED_DIR / f"hybrid_per_label_{protocol}.csv")
    print("\nper-label central hybrid")
    print(per_label.sort_values("count", ascending=False).to_string())


if __name__ == "__main__":
    main()
