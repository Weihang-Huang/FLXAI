"""Explanation methods: permutation, SHAP, LIME, stability and deletion."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score

from .data import CATEGORIES


def aggregate_by_groups(values: np.ndarray, groups: Mapping[str, Sequence[int]]) -> Dict[str, float]:
    values = np.asarray(values, dtype=float)
    return {name: float(np.sum(np.abs(values[list(indices)]))) for name, indices in groups.items()}


def normalized_ranking(importance: Mapping[str, float]) -> List[Tuple[str, float]]:
    return sorted(importance.items(), key=lambda item: item[1], reverse=True)


def permutation_importance_grouped(
    model,
    X: np.ndarray,
    y: np.ndarray,
    groups: Mapping[str, Sequence[int]],
    n_repeats: int = 5,
    seed: int = 0,
    max_samples: Optional[int] = 5000,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    if max_samples is not None and len(X) > max_samples:
        indices = rng.choice(len(X), size=max_samples, replace=False)
        X = X[indices]
        y = y[indices]
    baseline = float(accuracy_score(y, model.predict(X)))
    importances: Dict[str, List[float]] = {name: [] for name in groups}
    for name, group in groups.items():
        columns = list(group)
        for _ in range(n_repeats):
            shuffled = X.copy()
            order = rng.permutation(len(shuffled))
            shuffled[:, columns] = shuffled[order][:, columns]
            score = float(accuracy_score(y, model.predict(shuffled)))
            importances[name].append(baseline - score)
    summary = {
        name: {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}
        for name, values in importances.items()
    }
    mean_importance = {name: values["mean"] for name, values in summary.items()}
    return {
        "baseline_accuracy": baseline,
        "importance": mean_importance,
        "summary": summary,
        "ranking": normalized_ranking(mean_importance),
        "n_samples": int(len(X)),
    }


def attack_probability(model, X: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(np.asarray(X, dtype=np.float32))
    return 1.0 - probabilities[:, 0]


def shap_importance(
    model,
    background: np.ndarray,
    explain: np.ndarray,
    groups: Mapping[str, Sequence[int]],
    nsamples: int = 500,
    seed: int = 0,
    max_explain: Optional[int] = 150,
    max_background: Optional[int] = 50,
) -> Dict[str, object]:
    import shap

    rng = np.random.default_rng(seed)
    if max_explain is not None and len(explain) > max_explain:
        explain = explain[rng.choice(len(explain), max_explain, replace=False)]
    if max_background is not None and len(background) > max_background:
        background = background[rng.choice(len(background), max_background, replace=False)]
    start = time.perf_counter()
    explainer = shap.KernelExplainer(lambda data: attack_probability(model, data), background)
    values = explainer.shap_values(explain, nsamples=nsamples, l1_reg=0.0)
    values = np.asarray(values)
    if values.ndim == 3:
        values = np.abs(values).sum(axis=0)
    mean_abs = np.abs(values).mean(axis=0)
    grouped = aggregate_by_groups(mean_abs, groups)
    return {
        "values": values,
        "mean_abs": mean_abs,
        "importance": grouped,
        "ranking": normalized_ranking(grouped),
        "seconds": time.perf_counter() - start,
        "n_explain": int(len(explain)),
        "n_background": int(len(background)),
        "nsamples": int(nsamples),
    }


def pca_group_importance(
    pca,
    pc_importance: Mapping[str, float],
    groups: Mapping[str, Sequence[int]],
    feature_names: Sequence[str],
) -> Dict[str, float]:
    importance_vector = np.array([pc_importance[name] for name in pca_feature_names(pca)], dtype=float)
    loadings = np.abs(pca.components_)
    weighted = loadings.T @ importance_vector
    grouped = {}
    for name, indices in groups.items():
        grouped[name] = float(np.sum(weighted[list(indices)]))
    return grouped


def pca_feature_names(pca) -> List[str]:
    return [f"PC{i + 1}" for i in range(pca.n_components_)]


def lime_importance(
    model,
    X_train: np.ndarray,
    X_explain: np.ndarray,
    feature_names: Sequence[str],
    groups: Mapping[str, Sequence[int]],
    num_samples: int = 5000,
    seed: int = 0,
    max_instances: int = 30,
) -> Dict[str, object]:
    from lime.lime_tabular import LimeTabularExplainer

    rng = np.random.default_rng(seed)
    if len(X_explain) > max_instances:
        X_explain = X_explain[rng.choice(len(X_explain), max_instances, replace=False)]
    def predict_attack(data: np.ndarray) -> np.ndarray:
        probability = attack_probability(model, data)
        return np.column_stack([1.0 - probability, probability])

    explainer = LimeTabularExplainer(
        np.asarray(X_train, dtype=float),
        feature_names=list(feature_names),
        class_names=["Normal", "Attack"],
        mode="classification",
        discretize_continuous=False,
        random_state=seed,
    )
    per_instance: List[Dict[str, float]] = []
    start = time.perf_counter()
    for row in X_explain:
        explanation = explainer.explain_instance(
            np.asarray(row, dtype=float),
            predict_attack,
            num_features=len(feature_names),
            num_samples=num_samples,
        )
        values = np.zeros(len(feature_names), dtype=float)
        for index, weight in explanation.local_exp[1]:
            values[index] = weight
        per_instance.append(aggregate_by_groups(values, groups))
    mean_importance = {
        name: float(np.mean([instance[name] for instance in per_instance]))
        for name in groups
    }
    return {
        "per_instance": per_instance,
        "importance": mean_importance,
        "ranking": normalized_ranking(mean_importance),
        "seconds": time.perf_counter() - start,
        "n_instances": int(len(X_explain)),
        "num_samples": int(num_samples),
    }


def pairwise_spearman(importances: Sequence[Mapping[str, float]]) -> Dict[str, object]:
    names = sorted(importances[0])
    matrix = np.array([[instance[name] for name in names] for instance in importances])
    correlations = []
    for i in range(len(matrix)):
        for j in range(i + 1, len(matrix)):
            rho, _ = spearmanr(matrix[i], matrix[j])
            if not np.isnan(rho):
                correlations.append(float(rho))
    return {
        "mean": float(np.mean(correlations)) if correlations else float("nan"),
        "std": float(np.std(correlations, ddof=1)) if len(correlations) > 1 else 0.0,
        "min": float(np.min(correlations)) if correlations else float("nan"),
        "max": float(np.max(correlations)) if correlations else float("nan"),
        "n_pairs": len(correlations),
        "correlations": correlations,
        "feature_names": names,
        "matrix": matrix.tolist(),
    }


def rank_correlation(a: Mapping[str, float], b: Mapping[str, float]) -> Dict[str, float]:
    names = sorted(a)
    rho, p = spearmanr([a[name] for name in names], [b[name] for name in names])
    return {"rho": float(rho), "p": float(p)}


def deletion_curve(
    model,
    X: np.ndarray,
    y: np.ndarray,
    groups: Mapping[str, Sequence[int]],
    ranking: Sequence[Tuple[str, float]],
    fill_values: Mapping[str, np.ndarray],
    ks: Sequence[int] = (0, 1, 2, 3, 5, 10, 15),
    max_samples: Optional[int] = 5000,
    seed: int = 0,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    if max_samples is not None and len(X) > max_samples:
        indices = rng.choice(len(X), max_samples, replace=False)
        X = X[indices]
        y = y[indices]
    accuracies = []
    for k in ks:
        modified = X.copy()
        for name, _ in ranking[:k]:
            modified[:, list(groups[name])] = fill_values[name]
        accuracies.append(float(accuracy_score(y, model.predict(modified))))
    return {"ks": list(ks), "accuracies": accuracies, "n_samples": int(len(X))}
