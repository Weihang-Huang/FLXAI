"""Quick exploration of binary official-test performance and error patterns."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.experiment import load_prepared
from flxai.data import CATEGORIES


def score(name, model, X, y, original, seconds):
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)
    normal_recall = float((pred[y == 0] == 0).mean())
    attack_recall = float((pred[y == 1] == 1).mean())
    macro_f1 = float(f1_score(y, pred, average="macro", zero_division=0))
    flag_rates = {}
    if original is not None:
        for index, category in enumerate(CATEGORIES):
            mask = original == index
            flag_rates[category] = float((pred[mask] == 1).mean()) if mask.any() else 0.0
    return {
        "model": name,
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": macro_f1,
        "attack_recall": attack_recall,
        "normal_recall": normal_recall,
        "auc": float(roc_auc_score(y, prob)),
        "average_precision": float(average_precision_score(y, prob)),
        "flag_rates": flag_rates,
        "seconds": seconds,
    }


def main() -> None:
    split, encoded, preprocessor = load_prepared("official", 0, False, [], 10)
    X_train, y_train_5 = encoded.X_train, encoded.y_train
    X_test, y_test_5 = encoded.X_test, encoded.y_test
    y_train = (y_train_5 != 0).astype(int)
    y_test = (y_test_5 != 0).astype(int)

    # Validation split from KDDTrain+ only.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=0
    )

    models = {
        "logreg_balanced": LogisticRegression(max_iter=3000, class_weight="balanced", n_jobs=-1),
        "rf_300_balanced": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=0
        ),
        "extra_300_balanced": ExtraTreesClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=0
        ),
        "hist_300_balanced": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=0
        ),
        "xgb_300_balanced": XGBClassifier(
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
        ),
    }

    rows = []
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_fit, y_fit)
        seconds = time.perf_counter() - start
        rows.append(score(name, model, X_val, y_val, None, seconds))
        rows[-1]["split"] = "validation"
        test_row = score(name, model, X_test, y_test, y_test_5, seconds)
        test_row["split"] = "official"
        rows.append(test_row)
        print(name, "validation", rows[-2]["macro_f1"], "official", test_row["macro_f1"], "attack_recall", test_row["attack_recall"])

    frame = pd.DataFrame(rows)
    out = Path("results/aggregated/hybrid_explore.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
