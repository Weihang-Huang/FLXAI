"""Test one-vs-rest specialists for rare attack categories."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.data import CATEGORIES
from flxai.experiment import load_prepared


def binary_scores(y, pred):
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {
        "precision": float(precision[1]),
        "recall": float(recall[1]),
        "f1": float(f1[1]),
        "normal_recall": float(recall[0]),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    }


def flag_rates(original, pred):
    return {
        category: float((pred[original == index] == 1).mean()) if (original == index).any() else 0.0
        for index, category in enumerate(CATEGORIES)
    }


def main() -> None:
    split, encoded, preprocessor = load_prepared("official", 0, False, ["duration", "src_bytes", "dst_bytes"], 10)
    X_train, y_train_5 = encoded.X_train, encoded.y_train
    X_test, y_test_5 = encoded.X_test, encoded.y_test
    y_train = (y_train_5 != 0).astype(int)
    y_test = (y_test_5 != 0).astype(int)

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=0
    )
    _, _, cat_fit, cat_val = train_test_split(
        X_train, y_train_5, test_size=0.2, stratify=y_train_5, random_state=0
    )

    models = {}
    models["general"] = XGBClassifier(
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
    models["general"].fit(X_fit, y_fit)

    for category in ["DoS", "Probe", "R2L", "U2R"]:
        index = CATEGORIES.index(category)
        target = (cat_fit == index).astype(int)
        model = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            scale_pos_weight=float((target == 0).sum() / max((target == 1).sum(), 1)),
            n_jobs=-1,
            random_state=0,
            eval_metric="logloss",
        )
        model.fit(X_fit, target)
        models[category] = model

    print("validation scores")
    for name, model in models.items():
        prob = model.predict_proba(X_val)[:, 1]
        pred = (prob >= 0.5).astype(int)
        if name == "general":
            print(name, binary_scores(y_val, pred))
        else:
            index = CATEGORIES.index(name)
            target = (cat_val == index).astype(int)
            print(name, binary_scores(target, pred))

    print("\nofficial per-category flag rates at threshold 0.5")
    for name, model in models.items():
        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        print(name, "macro", round(f1_score(y_test, pred, average="macro"), 4), "attack_recall", round((pred[y_test == 1] == 1).mean(), 4), "normal_recall", round((pred[y_test == 0] == 0).mean(), 4), flag_rates(y_test_5, pred))

    # Combine general with specialist max / sum.
    general_prob = models["general"].predict_proba(X_test)[:, 1]
    specialist_probs = {name: models[name].predict_proba(X_test)[:, 1] for name in ["DoS", "Probe", "R2L", "U2R"]}
    for combine in ["or", "max", "mean"]:
        if combine == "or":
            pred = ((general_prob >= 0.5) | np.max(np.column_stack(list(specialist_probs.values())), axis=1) >= 0.5).astype(int)
        elif combine == "max":
            pred = (np.maximum(general_prob, np.max(np.column_stack(list(specialist_probs.values())), axis=1)) >= 0.5).astype(int)
        else:
            pred = ((general_prob + np.mean(np.column_stack(list(specialist_probs.values())), axis=1)) / 2 >= 0.5).astype(int)
        print("\ncombine", combine, binary_scores(y_test, pred), flag_rates(y_test_5, pred))

    # Shallow interpretable tree for rare categories.
    for category in ["R2L", "U2R"]:
        index = CATEGORIES.index(category)
        target = (cat_fit == index).astype(int)
        tree = DecisionTreeClassifier(max_depth=4, class_weight="balanced", min_samples_leaf=5, random_state=0)
        tree.fit(X_fit, target)
        pred = tree.predict(X_test)
        print(f"\ntree {category}", binary_scores((y_test_5 == index).astype(int), pred))
        print(export_text(tree, feature_names=list(encoded.feature_names), max_depth=4)[:4000])


if __name__ == "__main__":
    main()
