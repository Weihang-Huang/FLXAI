"""Generate the main replication figures from saved results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.experiment import AGGREGATED_DIR, RUNS_DIR

FIGURES = Path(__file__).resolve().parents[1] / "results" / "figures"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def protocol_gap() -> None:
    summary = pd.read_csv(AGGREGATED_DIR / "centralized_summary.csv")
    summary = summary[(summary["use_pca"] == True) & (summary["log_features"].isna())]
    models = ["sklr", "rf", "xgb", "dnn", "ae", "lstm"]
    labels = ["LR", "RF", "XGB", "DNN", "AE", "LSTM"]
    random = [summary[(summary.model == m) & (summary.protocol == "random")]["accuracy_mean"].values[0] for m in models]
    official = [summary[(summary.model == m) & (summary.protocol == "official")]["accuracy_mean"].values[0] for m in models]
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - 0.2, np.array(random) * 100, width=0.4, label="Random 80/20 split", color="#4C72B0")
    ax.bar(x + 0.2, np.array(official) * 100, width=0.4, label="Official KDDTest+", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Five-class accuracy (%)")
    ax.set_ylim(60, 101)
    ax.set_title("Evaluation protocol moves accuracy by about twenty points")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_protocol_gap.png", dpi=200)
    plt.close(fig)


def convergence() -> None:
    base = RUNS_DIR / "federated"
    configurations = {
        "FedAvg": "fedavg_dnn_long_random_pca_nolog_iid_0.0_mu0.0_seed{seed}",
        "FedProx (mu=0.01)": "fedprox_dnn_long_random_pca_nolog_iid_0.0_mu0.01_seed{seed}",
        "FedMA": "fedma_dnn_long_random_pca_nolog_iid_0.0_mu0.0_seed{seed}",
    }
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, pattern in configurations.items():
        runs = []
        for seed in range(5):
            path = base / pattern.format(seed=seed) / "result.json"
            if path.exists():
                runs.append(load_json(path)["rounds_log"])
        if not runs:
            continue
        rounds = np.array([entry["round"] for entry in runs[0]])
        accuracy = np.array([[entry["accuracy"] for entry in run] for run in runs]) * 100
        ax.plot(rounds, accuracy.mean(axis=0), label=label)
        ax.fill_between(rounds, accuracy.mean(axis=0) - accuracy.std(axis=0, ddof=1), accuracy.mean(axis=0) + accuracy.std(axis=0, ddof=1), alpha=0.15)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Five-class accuracy (%)")
    ax.set_title("FedAvg, FedProx and FedMA on the random split (IID clients)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_convergence.png", dpi=200)
    plt.close(fig)


def dirichlet() -> None:
    summary = pd.read_csv(AGGREGATED_DIR / "federated_summary.csv")
    summary = summary[
        (summary.model == "dnn")
        & (summary.protocol == "random")
        & (summary.use_pca == True)
        & (summary.partition == "dirichlet")
        & (summary.log_features.isna())
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for algorithm, mu, label, color in [
        ("fedavg", 0.0, "FedAvg", "#4C72B0"),
        ("fedprox", 0.01, "FedProx (mu=0.01)", "#DD8452"),
        ("fedma", 0.0, "FedMA", "#55A868"),
    ]:
        rows = summary[(summary.algorithm == algorithm) & (summary.proximal_mu == mu)].sort_values("alpha")
        ax.errorbar(rows["alpha"].astype(str), rows["accuracy_mean"] * 100, yerr=rows["accuracy_std"] * 100, marker="o", capsize=4, label=label, color=color)
    ax.set_xlabel("Dirichlet concentration alpha (smaller = stronger label skew)")
    ax.set_ylabel("Five-class accuracy (%)")
    ax.set_title("Accuracy under simulated client label skew")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_dirichlet.png", dpi=200)
    plt.close(fig)


def stability() -> None:
    paths = {
        "5-class IID": RUNS_DIR / "federated" / "fedavg_dnn_long_random_nopca_nolog_iid_0.0_mu0.0_seed0" / "xai.json",
        "5-class a=0.5": RUNS_DIR / "federated" / "fedavg_dnn_long_random_nopca_nolog_dirichlet_0.5_mu0.0_seed0" / "xai.json",
        "5-class a=0.1": RUNS_DIR / "federated" / "fedavg_dnn_long_random_nopca_nolog_dirichlet_0.1_mu0.0_seed0" / "xai.json",
        "binary IID": RUNS_DIR / "federated" / "fedavg_dnn_short_random_binary_nopca_log_iid_0.0_mu0.0_seed0" / "xai.json",
        "binary a=0.5": RUNS_DIR / "federated" / "fedavg_dnn_short_random_binary_nopca_log_dirichlet_0.5_mu0.0_seed0" / "xai.json",
        "binary a=0.1": RUNS_DIR / "federated" / "fedavg_dnn_short_random_binary_nopca_log_dirichlet_0.1_mu0.0_seed0" / "xai.json",
        "PCA IID": RUNS_DIR / "federated" / "fedavg_dnn_long_random_pca_nolog_iid_0.0_mu0.0_seed0" / "xai.json",
    }
    labels, means, stds, colors = [], [], [], []
    palette = ["#4C72B0", "#4C72B0", "#4C72B0", "#DD8452", "#DD8452", "#DD8452", "#55A868"]
    for (label, path), color in zip(paths.items(), palette):
        if not path.exists():
            continue
        payload = load_json(path)
        labels.append(label)
        means.append(payload["stability"]["mean"])
        stds.append(payload["stability"]["std"])
        colors.append(color)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(labels, means, yerr=stds, capsize=5, color=colors)
    ax.set_ylabel("Mean pairwise Spearman rho")
    ax.set_ylim(-0.1, 1.05)
    ax.set_title("Client-level permutation-importance agreement")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_stability.png", dpi=200)
    plt.close(fig)


def xai_features() -> None:
    path = RUNS_DIR / "federated" / "fedavg_dnn_long_random_nopca_nolog_iid_0.0_mu0.0_seed0" / "xai.json"
    payload = load_json(path)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, key, title in zip(axes, ["shap", "permutation"], ["SHAP (mean |phi|)", "Permutation importance"]):
        ranking = payload[key]["ranking"][:10][::-1]
        names = [name for name, _ in ranking]
        values = [value for _, value in ranking]
        ax.barh(names, values, color="#4C72B0" if key == "shap" else "#DD8452")
        ax.set_title(title)
        ax.set_xlabel("Importance")
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Global explanations of the FedAvg detector (no PCA, IID clients)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_xai_features.png", dpi=200)
    plt.close(fig)


def deletion() -> None:
    path = RUNS_DIR / "federated" / "fedavg_dnn_long_random_nopca_nolog_iid_0.0_mu0.0_seed0" / "xai.json"
    payload = load_json(path)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for key, label, color in [("deletion_shap", "SHAP ranking", "#4C72B0"), ("deletion_permutation", "Permutation ranking", "#DD8452")]:
        curve = payload[key]
        ax.plot(curve["ks"], np.array(curve["accuracies"]) * 100, marker="o", label=label, color=color)
    random = payload["deletion_random"]
    ks = payload["deletion_shap"]["ks"]
    mean = np.array(random["mean"]) * 100
    std = np.array(random["std"]) * 100
    ax.plot(ks, mean, linestyle="--", color="grey", label="Random ranking")
    ax.fill_between(ks, mean - std, mean + std, color="grey", alpha=0.15)
    ax.set_xlabel("Number of top features neutralised")
    ax.set_ylabel("Five-class accuracy (%)")
    ax.set_title("Deletion test on the FedAvg detector")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig6_deletion.png", dpi=200)
    plt.close(fig)


def edge_cost() -> None:
    path = AGGREGATED_DIR / "edge_cost.json"
    if not path.exists():
        return
    payload = load_json(path)
    labels = ["41k-parameter model", "10k-parameter model"]
    keys = ["long", "short"]
    parameters = [payload[key]["parameters"] for key in keys]
    payload_kb = [payload[key]["communication_bytes_per_client_round"] / 1024 for key in keys]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].bar(labels, parameters, color=["#4C72B0", "#55A868"])
    axes[0].set_ylabel("Parameters")
    axes[0].set_title("Model size")
    axes[1].bar(labels, payload_kb, color=["#4C72B0", "#55A868"])
    axes[1].set_ylabel("kB per client per round")
    axes[1].set_title("Communication payload")
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig7_edge_cost.png", dpi=200)
    plt.close(fig)


def hybrid_results() -> None:
    path = AGGREGATED_DIR / "hybrid_summary.csv"
    if not path.exists():
        return
    summary = pd.read_csv(path)
    wanted = [
        ("central_xgb_log", "ML only"),
        ("central_xgb_log", "rules only"),
        ("central_xgb_log", "hybrid (training/domain-only rules)"),
        ("central_xgb_log", "hybrid (XGB + rules)"),
        ("fedavg_binary_short", "hybrid (FedAvg + rules)"),
        ("fedavg_binary_long", "hybrid (FedAvg + rules)"),
    ]
    labels, means, stds = [], [], []
    for model, setting in wanted:
        row = summary[(summary.model == model) & (summary.setting == setting)]
        if row.empty:
            continue
        labels.append(setting if model == "central_xgb_log" else f"{model.replace('fedavg_binary_', 'FedAvg ')}")
        means.append(float(row["macro_f1_mean"].values[0]))
        std = row["macro_f1_std"].values[0]
        stds.append(float(std) if not pd.isna(std) else 0.0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(labels, means, yerr=stds, capsize=5, color=["#4C72B0", "#DD8452", "#55A868", "#55A868", "#C44E52", "#C44E52"])
    ax.axhline(0.9, color="black", linestyle="--", linewidth=1, label="0.9 target")
    ax.set_ylabel("Official binary macro-F1")
    ax.set_ylim(0.75, 1.0)
    ax.set_title("Hybrid detector on official KDDTest+")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig8_hybrid_official.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    protocol_gap()
    convergence()
    dirichlet()
    stability()
    xai_features()
    deletion()
    edge_cost()
    hybrid_results()
    print(f"figures written to {FIGURES}")


if __name__ == "__main__":
    main()
