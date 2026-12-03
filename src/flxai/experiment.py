"""Shared experiment orchestration and result persistence."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from .data import CATEGORIES, load_datasets
from .federated import FederatedSimulator, RoundRecord
from .metrics import binary_metrics, category_flag_rates, classification_metrics
from .models import SklearnModel, TorchModel, build_model
from .preprocess import (
    build_vocabulary,
    dirichlet_partition,
    iid_partition,
    make_split,
    partition_stats,
    prepare_encoded,
)

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
RUNS_DIR = ROOT / "results" / "runs"
AGGREGATED_DIR = ROOT / "results" / "aggregated"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def save_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=2, sort_keys=True)


def load_prepared(protocol: str, seed: int, use_pca: bool, log_features: Sequence[str], n_components: int | float):
    train, official_test = load_datasets(RAW_DIR)
    vocabulary = build_vocabulary(train, official_test)
    split = make_split(train, official_test, protocol, seed)
    encoded, preprocessor = prepare_encoded(
        split,
        vocabulary,
        use_pca=use_pca,
        n_components=n_components,
        log_features=log_features,
        seed=seed,
    )
    return split, encoded, preprocessor


def run_centralized(
    model_name: str,
    protocol: str,
    seed: int,
    use_pca: bool,
    log_features: Sequence[str],
    n_components: int | float,
    variant: str,
    device: str,
    epochs: Optional[int] = None,
    class_balanced: bool = False,
) -> Dict[str, object]:
    seed_everything(seed)
    split, encoded, preprocessor = load_prepared(protocol, seed, use_pca, log_features, n_components)
    class_weights = None
    if class_balanced:
        counts = np.bincount(encoded.y_train, minlength=len(CATEGORIES)).astype(float)
        class_weights = counts.sum() / (len(CATEGORIES) * np.maximum(counts, 1.0))
    model = build_model(model_name, encoded.X_train.shape[1], len(CATEGORIES), variant=variant, seed=seed, device=device)
    if isinstance(model, TorchModel):
        if model_name.lower() in {"lstm", "ae"}:
            model.batch_size = 128
        fit_result = model.fit(
            encoded.X_train,
            encoded.y_train,
            epochs=epochs,
            class_weights=class_weights,
        )
        seconds = fit_result.seconds
        losses = fit_result.losses
    else:
        fit_result = model.fit(encoded.X_train, encoded.y_train)
        seconds = fit_result.seconds
        losses = []
    start = time.perf_counter()
    probabilities = model.predict_proba(encoded.X_test)
    predictions = probabilities.argmax(axis=1)
    inference_seconds = time.perf_counter() - start
    metrics = classification_metrics(encoded.y_test, predictions)
    metrics["flag_rates"] = category_flag_rates(encoded.y_test, predictions)
    result = {
        "experiment": "centralized",
        "model": model_name,
        "variant": variant,
        "protocol": protocol,
        "seed": seed,
        "use_pca": use_pca,
        "n_components": n_components,
        "log_features": list(log_features),
        "pca_cumulative_variance": encoded.cumulative_variance,
        "pca_components": encoded.pca_components,
        "input_dim": int(encoded.X_train.shape[1]),
        "n_train": int(len(encoded.y_train)),
        "n_test": int(len(encoded.y_test)),
        "fit_seconds": seconds,
        "inference_seconds": inference_seconds,
        "losses": losses,
        "metrics": metrics,
    }
    if isinstance(model, TorchModel):
        result["parameters"] = model.n_params
        result["model_bytes"] = model.size_bytes
    else:
        result["parameters"] = None
        result["model_bytes"] = None
    run_dir = RUNS_DIR / "centralized" / (
        f"{model_name}_{variant}_{protocol}_{'pca' if use_pca else 'nopca'}_"
        f"{'log' if log_features else 'nolog'}_seed{seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "result.json", result)
    if isinstance(model, TorchModel):
        torch.save(model.get_state(), run_dir / "final_state.pt")
    else:
        import joblib

        joblib.dump(model.model, run_dir / "final_model.joblib")
    np.savez_compressed(
        run_dir / "predictions.npz",
        y_true=encoded.y_test,
        y_pred=predictions,
        probabilities=probabilities,
    )
    return result


def run_federated(
    model_name: str,
    protocol: str,
    seed: int,
    use_pca: bool,
    log_features: Sequence[str],
    n_components: int | float,
    variant: str,
    algorithm: str,
    partition: str,
    alpha: float,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    device: str,
    proximal_mu: float = 0.0,
    learning_rate: Optional[float] = None,
    task: str = "five",
) -> Dict[str, object]:
    seed_everything(seed)
    split, encoded, preprocessor = load_prepared(protocol, seed, use_pca, log_features, n_components)
    if task == "binary":
        train_labels = (encoded.y_train != 0).astype(int)
        test_labels = (encoded.y_test != 0).astype(int)
        num_classes = 2
    else:
        train_labels = encoded.y_train
        test_labels = encoded.y_test
        num_classes = len(CATEGORIES)
    if partition == "iid":
        partitions = iid_partition(train_labels, 10, seed)
    elif partition == "dirichlet":
        partitions = dirichlet_partition(train_labels, 10, alpha, seed)
    else:
        raise ValueError(f"unknown partition: {partition}")
    stats = partition_stats(train_labels, partitions)
    simulator = FederatedSimulator(
        model_name=model_name,
        variant=variant,
        input_dim=encoded.X_train.shape[1],
        num_classes=num_classes,
        algorithm=algorithm,
        proximal_mu=proximal_mu,
        rounds=rounds,
        local_epochs=local_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        device=device,
    )
    fed_result = simulator.run(
        encoded.X_train,
        train_labels,
        partitions,
        encoded.X_test,
        test_labels,
    )
    final_model = simulator._new_model()
    final_model.set_state(fed_result.final_state)
    probabilities = final_model.predict_proba(encoded.X_test)
    predictions = probabilities.argmax(axis=1)
    if task == "binary":
        metrics = binary_metrics(test_labels, predictions, encoded.y_test)
    else:
        metrics = classification_metrics(encoded.y_test, predictions)
        metrics["flag_rates"] = category_flag_rates(encoded.y_test, predictions)
    result = {
        "experiment": "federated",
        "model": model_name,
        "variant": variant,
        "task": task,
        "protocol": protocol,
        "seed": seed,
        "use_pca": use_pca,
        "n_components": n_components,
        "log_features": list(log_features),
        "pca_cumulative_variance": encoded.cumulative_variance,
        "pca_components": encoded.pca_components,
        "input_dim": int(encoded.X_train.shape[1]),
        "algorithm": algorithm,
        "proximal_mu": proximal_mu,
        "partition": partition,
        "alpha": alpha,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "parameters": final_model.n_params,
        "model_bytes": fed_result.model_size_bytes,
        "communication_bytes": fed_result.communication_bytes,
        "total_seconds": fed_result.total_seconds,
        "convergence_round": fed_result.convergence_round,
        "client_stats": fed_result.client_stats,
        "partition_stats": stats,
        "rounds_log": [
            {
                "round": record.round,
                "loss": record.loss,
                "accuracy": record.accuracy,
                "macro_f1": record.macro_f1,
                "seconds": record.seconds,
                "communication_bytes": record.communication_bytes,
            }
            for record in fed_result.rounds
        ],
        "metrics": metrics,
    }
    task_suffix = "_binary" if task == "binary" else ""
    run_dir = RUNS_DIR / "federated" / (
        f"{algorithm}_{model_name}_{variant}_{protocol}{task_suffix}_{'pca' if use_pca else 'nopca'}_"
        f"{'log' if log_features else 'nolog'}_{partition}_{alpha}_mu{proximal_mu}_seed{seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "result.json", result)
    torch.save(fed_result.final_state, run_dir / "final_state.pt")
    np.savez_compressed(
        run_dir / "predictions.npz",
        y_true=encoded.y_test,
        y_pred=predictions,
        probabilities=probabilities,
    )
    return result
