"""Run SHAP, LIME, permutation, stability and deletion analyses for one run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.data import CATEGORIES
from flxai.experiment import load_prepared, save_json
from flxai.preprocess import dirichlet_partition, iid_partition
from flxai.models import build_model
from flxai.xai import (
    deletion_curve,
    lime_importance,
    pairwise_spearman,
    pca_feature_names,
    pca_group_importance,
    permutation_importance_grouped,
    rank_correlation,
    shap_importance,
)


def load_run(run_dir: Path):
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    split, encoded, preprocessor = load_prepared(
        result["protocol"],
        result["seed"],
        result["use_pca"],
        result.get("log_features", []),
        result.get("n_components", 10),
    )
    num_classes = 2 if result.get("task") == "binary" else len(CATEGORIES)
    model = build_model(
        result["model"],
        encoded.X_train.shape[1],
        num_classes,
        variant=result["variant"],
        seed=result["seed"],
        device="cpu",
    )
    state_path = run_dir / "final_state.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        model.set_state(state)
    else:
        model.model = joblib.load(run_dir / "final_model.joblib")
    partitions = None
    if result["experiment"] == "federated":
        if result["partition"] == "iid":
            partitions = iid_partition(encoded.y_train, 10, result["seed"])
        else:
            partitions = dirichlet_partition(encoded.y_train, 10, result["alpha"], result["seed"])
    return result, model, encoded, preprocessor, partitions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-test", type=int, default=5000)
    parser.add_argument("--shap-explain", type=int, default=150)
    parser.add_argument("--shap-background", type=int, default=50)
    parser.add_argument("--shap-samples", type=int, default=500)
    parser.add_argument("--lime-instances", type=int, default=30)
    parser.add_argument("--lime-samples", type=int, default=5000)
    parser.add_argument("--client-samples", type=int, default=3000)
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--skip-lime", action="store_true")
    parser.add_argument("--skip-stability", action="store_true")
    parser.add_argument("--skip-deletion", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    result, model, encoded, preprocessor, partitions = load_run(run_dir)
    if result.get("task") == "binary":
        train_labels = (encoded.y_train != 0).astype(int)
        test_labels = (encoded.y_test != 0).astype(int)
    else:
        train_labels = encoded.y_train
        test_labels = encoded.y_test
    if result["use_pca"]:
        groups = {name: [index] for index, name in enumerate(pca_feature_names(preprocessor.pca))}
        feature_names = pca_feature_names(preprocessor.pca)
    else:
        groups = encoded.groups
        feature_names = encoded.feature_names

    output = {
        "run": str(run_dir),
        "model": result["model"],
        "variant": result["variant"],
        "task": result.get("task", "five"),
        "use_pca": result["use_pca"],
        "protocol": result["protocol"],
        "partition": result.get("partition"),
        "alpha": result.get("alpha"),
        "seed": result["seed"],
        "feature_space": "pca" if result["use_pca"] else "raw",
    }

    permutation = permutation_importance_grouped(
        model,
        encoded.X_test,
        test_labels,
        groups,
        n_repeats=5,
        seed=args.seed,
        max_samples=args.max_test,
    )
    output["permutation"] = permutation
    if result["use_pca"]:
        output["permutation_projected"] = pca_group_importance(
            preprocessor.pca, permutation["importance"], encoded.groups, encoded.feature_names
        )
        output["permutation_projected_ranking"] = sorted(
            output["permutation_projected"].items(), key=lambda item: item[1], reverse=True
        )

    shap_result = None
    if not args.skip_shap:
        shap_result = shap_importance(
            model,
            encoded.X_train,
            encoded.X_test,
            groups,
            nsamples=args.shap_samples,
            seed=args.seed,
            max_explain=args.shap_explain,
            max_background=args.shap_background,
        )
        output["shap"] = {key: value for key, value in shap_result.items() if key != "values"}
        np.savez_compressed(run_dir / "shap_values.npz", values=shap_result["values"], mean_abs=shap_result["mean_abs"])
        if result["use_pca"]:
            output["shap_projected"] = pca_group_importance(
                preprocessor.pca, shap_result["importance"], encoded.groups, encoded.feature_names
            )
            output["shap_projected_ranking"] = sorted(
                output["shap_projected"].items(), key=lambda item: item[1], reverse=True
            )
        output["shap_vs_permutation"] = rank_correlation(shap_result["importance"], permutation["importance"])

    if not args.skip_lime:
        lime_result = lime_importance(
            model,
            encoded.X_train,
            encoded.X_test,
            feature_names,
            groups,
            num_samples=args.lime_samples,
            seed=args.seed,
            max_instances=args.lime_instances,
        )
        output["lime"] = {key: value for key, value in lime_result.items() if key != "per_instance"}
        output["lime"]["per_instance"] = lime_result["per_instance"]
        if result["use_pca"]:
            output["lime_projected"] = pca_group_importance(
                preprocessor.pca, lime_result["importance"], encoded.groups, encoded.feature_names
            )
            output["lime_projected_ranking"] = sorted(
                output["lime_projected"].items(), key=lambda item: item[1], reverse=True
            )

    if partitions is not None and not args.skip_stability:
        client_importances = []
        for client, partition in enumerate(partitions):
            client_result = permutation_importance_grouped(
                model,
                encoded.X_train[partition],
                train_labels[partition],
                groups,
                n_repeats=5,
                seed=args.seed + 100 + client,
                max_samples=args.client_samples,
            )
            client_importances.append(client_result["importance"])
        stability = pairwise_spearman(client_importances)
        stability["client_importances"] = client_importances
        global_ranking = permutation["importance"]
        stability["client_vs_global"] = [rank_correlation(instance, global_ranking)["rho"] for instance in client_importances]
        output["stability"] = stability

    if not args.skip_deletion:
        ranking = permutation["ranking"]
        fill_values = {name: encoded.X_train[:, indices].mean(axis=0) for name, indices in groups.items()}
        output["deletion_permutation"] = deletion_curve(
            model,
            encoded.X_test,
            test_labels,
            groups,
            ranking,
            fill_values,
            max_samples=args.max_test,
            seed=args.seed,
        )
        if shap_result is not None:
            output["deletion_shap"] = deletion_curve(
                model,
                encoded.X_test,
                test_labels,
                groups,
                shap_result["ranking"],
                fill_values,
                max_samples=args.max_test,
                seed=args.seed,
            )
        rng = np.random.default_rng(args.seed)
        random_curves = []
        names = list(groups)
        for _ in range(20):
            shuffled = rng.permutation(names)
            random_ranking = [(name, 0.0) for name in shuffled]
            random_curves.append(
                deletion_curve(
                    model,
                    encoded.X_test,
                    test_labels,
                    groups,
                    random_ranking,
                    fill_values,
                    max_samples=args.max_test,
                    seed=args.seed,
                )["accuracies"]
            )
        output["deletion_random"] = {
            "mean": np.mean(random_curves, axis=0).tolist(),
            "std": np.std(random_curves, axis=0, ddof=1).tolist(),
            "curves": random_curves,
        }

    save_json(run_dir / "xai.json", output)
    print(f"saved {run_dir / 'xai.json'}")


if __name__ == "__main__":
    main()
