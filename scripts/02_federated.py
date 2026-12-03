"""Run federated FedAvg, FedProx and FedMA experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.experiment import run_federated


def parse_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="dnn")
    parser.add_argument("--algorithms", default="fedavg,fedprox,fedma")
    parser.add_argument("--protocol", default="random", choices=["random", "official"])
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--partitions", default="iid")
    parser.add_argument("--alphas", default="0.5,0.1")
    parser.add_argument("--mus", default="0.01,0.1")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--variant", default="long", choices=["long", "short"])
    parser.add_argument("--task", default="five", choices=["five", "binary"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-pca", action="store_true")
    parser.add_argument("--log", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    models = parse_list(args.models)
    algorithms = parse_list(args.algorithms)
    seeds = [int(seed) for seed in parse_list(args.seeds)]
    partitions = parse_list(args.partitions)
    alphas = [float(alpha) for alpha in parse_list(args.alphas)]
    mus = [float(mu) for mu in parse_list(args.mus)]
    use_pca = not args.no_pca
    log_features = ["duration", "src_bytes", "dst_bytes"] if args.log else []

    for model_name in models:
        for algorithm in algorithms:
            if algorithm == "fedma" and model_name != "dnn":
                continue
            for partition in partitions:
                partition_alphas = [0.0] if partition == "iid" else alphas
                for alpha in partition_alphas:
                    algorithm_mus = mus if algorithm == "fedprox" else [0.0]
                    for mu in algorithm_mus:
                        for seed in seeds:
                            task_suffix = "_binary" if args.task == "binary" else ""
                            run_dir = (
                                Path("results/runs/federated")
                                / (
                                    f"{algorithm}_{model_name}_{args.variant}_{args.protocol}{task_suffix}_"
                                    f"{'pca' if use_pca else 'nopca'}_"
                                    f"{'log' if log_features else 'nolog'}_{partition}_{alpha}_mu{mu}_seed{seed}"
                                )
                            )
                            if args.skip_existing and (run_dir / "result.json").exists():
                                print(f"skip {run_dir}")
                                continue
                            print(
                                f"\n=== federated {algorithm} {model_name} {partition} alpha={alpha} "
                                f"mu={mu} seed={seed} pca={use_pca} ==="
                            )
                            result = run_federated(
                                model_name=model_name,
                                protocol=args.protocol,
                                seed=seed,
                                use_pca=use_pca,
                                log_features=log_features,
                                n_components=10,
                                variant=args.variant,
                                algorithm=algorithm,
                                partition=partition,
                                alpha=alpha,
                                rounds=args.rounds,
                                local_epochs=args.local_epochs,
                                batch_size=args.batch_size,
                                device=args.device,
                                proximal_mu=mu,
                                task=args.task,
                            )
                            print(
                                f"{algorithm} {model_name} {partition} alpha={alpha} mu={mu} seed={seed}: "
                                f"acc={result['metrics']['accuracy']:.4f} "
                                f"f1={result['metrics']['macro_f1']:.4f} "
                                f"rounds={result['rounds']} time={result['total_seconds']:.1f}s"
                            )


if __name__ == "__main__":
    main()
