"""Aggregate per-run results into tables and paired comparisons."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.experiment import AGGREGATED_DIR, RUNS_DIR
from flxai.metrics import mean_std, paired_test


def collect(kind: str) -> pd.DataFrame:
    rows = []
    for path in sorted((RUNS_DIR / kind).glob("**/result.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload.get("metrics", {})
        row = {
            "run_dir": str(path.parent),
            "experiment": payload.get("experiment"),
            "model": payload.get("model"),
            "variant": payload.get("variant"),
            "task": payload.get("task", "five"),
            "protocol": payload.get("protocol"),
            "seed": payload.get("seed"),
            "use_pca": payload.get("use_pca"),
            "log_features": ",".join(payload.get("log_features", [])),
            "input_dim": payload.get("input_dim"),
            "parameters": payload.get("parameters"),
            "model_bytes": payload.get("model_bytes"),
            "fit_seconds": payload.get("fit_seconds"),
            "inference_seconds": payload.get("inference_seconds"),
            "total_seconds": payload.get("total_seconds"),
            "algorithm": payload.get("algorithm"),
            "proximal_mu": payload.get("proximal_mu"),
            "partition": payload.get("partition"),
            "alpha": payload.get("alpha"),
            "rounds": payload.get("rounds"),
            "local_epochs": payload.get("local_epochs"),
            "communication_bytes": payload.get("communication_bytes"),
            "convergence_round": payload.get("convergence_round"),
            "accuracy": metrics.get("accuracy"),
            "macro_f1": metrics.get("macro_f1"),
            "balanced_accuracy": metrics.get("balanced_accuracy"),
            "attack_recall": metrics.get("attack_recall"),
            "binary_attack_recall": metrics.get("binary_attack_recall"),
            "binary_normal_recall": metrics.get("binary_normal_recall"),
            "binary_accuracy": metrics.get("binary_accuracy"),
            "pca_cumulative_variance": payload.get("pca_cumulative_variance"),
        }
        for category in ["Normal", "DoS", "Probe", "R2L", "U2R"]:
            row[f"recall_{category}"] = metrics.get("per_class", {}).get(category, {}).get("recall")
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if frame.empty:
        return frame
    grouped = frame.groupby(keys, dropna=False)
    records = []
    for name, group in grouped:
        record = dict(zip(keys, name if isinstance(name, tuple) else (name,)))
        for metric in ["accuracy", "macro_f1", "balanced_accuracy", "attack_recall", "binary_accuracy", "model_bytes"]:
            values = group[metric].dropna().to_numpy()
            if len(values):
                stats = mean_std(values)
                record[f"{metric}_mean"] = stats["mean"]
                record[f"{metric}_std"] = stats["std"]
                record[f"{metric}_n"] = stats["n"]
        records.append(record)
    return pd.DataFrame(records).sort_values(keys)


def paired(frame: pd.DataFrame, keys: list[str], metric: str, left: dict, right: dict) -> pd.DataFrame:
    rows = []
    for name, group in frame.groupby(keys, dropna=False):
        name = name if isinstance(name, tuple) else (name,)
        base = dict(zip(keys, name))
        left_rows = group
        right_rows = group
        for key, value in left.items():
            left_rows = left_rows[left_rows[key] == value]
        for key, value in right.items():
            right_rows = right_rows[right_rows[key] == value]
        merged = left_rows[["seed", metric]].merge(right_rows[["seed", metric]], on="seed", suffixes=("_left", "_right"))
        if len(merged) >= 2:
            test = paired_test(merged[f"{metric}_left"], merged[f"{metric}_right"])
            rows.append({**base, "metric": metric, "n": len(merged), **test})
    return pd.DataFrame(rows)


def main() -> None:
    AGGREGATED_DIR.mkdir(parents=True, exist_ok=True)
    centralized = collect("centralized")
    federated = collect("federated")
    centralized.to_csv(AGGREGATED_DIR / "centralized_runs.csv", index=False)
    federated.to_csv(AGGREGATED_DIR / "federated_runs.csv", index=False)

    centralized_summary = summarize(
        centralized,
        ["model", "variant", "protocol", "use_pca", "log_features"],
    )
    centralized_summary.to_csv(AGGREGATED_DIR / "centralized_summary.csv", index=False)

    federated_summary = summarize(
        federated,
        ["algorithm", "model", "variant", "task", "protocol", "use_pca", "log_features", "partition", "alpha", "proximal_mu"],
    )
    federated_summary.to_csv(AGGREGATED_DIR / "federated_summary.csv", index=False)

    # Paired comparisons use FedAvg-IID as the reference where possible.
    comparisons = []
    if not federated.empty:
        for metric in ["accuracy", "macro_f1"]:
            for mu in [0.01, 0.1]:
                comparison = paired(
                    federated,
                    ["model", "variant", "task", "protocol", "use_pca", "log_features", "partition", "alpha"],
                    metric,
                    {"algorithm": "fedavg", "proximal_mu": 0.0},
                    {"algorithm": "fedprox", "proximal_mu": mu},
                )
                comparison["right_algorithm"] = f"fedprox_mu{mu}"
                comparisons.append(comparison)
            comparison = paired(
                federated,
                ["model", "variant", "task", "protocol", "use_pca", "log_features", "partition", "alpha"],
                metric,
                {"algorithm": "fedavg", "proximal_mu": 0.0},
                {"algorithm": "fedma", "proximal_mu": 0.0},
            )
            comparison["right_algorithm"] = "fedma"
            comparisons.append(comparison)
    if comparisons:
        pd.concat(comparisons, ignore_index=True).to_csv(AGGREGATED_DIR / "paired_comparisons.csv", index=False)

    # XAI summaries.
    xai_rows = []
    for path in sorted((RUNS_DIR / "federated").glob("**/xai.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = {
            "run_dir": str(path.parent),
            "model": payload.get("model"),
            "variant": payload.get("variant"),
            "task": payload.get("task", "five"),
            "use_pca": payload.get("use_pca"),
            "protocol": payload.get("protocol"),
            "partition": payload.get("partition"),
            "alpha": payload.get("alpha"),
            "seed": payload.get("seed"),
            "feature_space": payload.get("feature_space"),
        }
        shap_ranking = payload.get("shap", {}).get("ranking", [])
        perm_ranking = payload.get("permutation", {}).get("ranking", [])
        lime_ranking = payload.get("lime", {}).get("ranking", [])
        for prefix, ranking in [("shap", shap_ranking), ("permutation", perm_ranking), ("lime", lime_ranking)]:
            for index, (name, value) in enumerate(ranking[:10], start=1):
                row[f"{prefix}_top{index}"] = name
                row[f"{prefix}_top{index}_value"] = value
        row["shap_vs_permutation_rho"] = payload.get("shap_vs_permutation", {}).get("rho")
        row["stability_mean_rho"] = payload.get("stability", {}).get("mean")
        row["stability_min_rho"] = payload.get("stability", {}).get("min")
        xai_rows.append(row)
    xai_summary = pd.DataFrame(xai_rows)
    xai_summary.to_csv(AGGREGATED_DIR / "xai_summary.csv", index=False)

    print("centralized summary:")
    print(centralized_summary.to_string(index=False))
    print("\nfederated summary:")
    print(federated_summary.to_string(index=False))
    if comparisons:
        print("\npaired comparisons:")
        print(pd.concat(comparisons, ignore_index=True).to_string(index=False))
    print("\nxai summary:")
    print(xai_summary.to_string(index=False))


if __name__ == "__main__":
    main()
