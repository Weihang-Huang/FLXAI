"""Run centralized model benchmarks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.data import CATEGORIES
from flxai.experiment import run_centralized


def parse_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="sklr,rf,xgb,dnn,ae,lstm")
    parser.add_argument("--protocol", default="random", choices=["random", "official", "both"])
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--variant", default="long", choices=["long", "short"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-pca", action="store_true")
    parser.add_argument("--log", action="store_true", help="log1p transform duration/src_bytes/dst_bytes")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--class-balanced", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    models = parse_list(args.models)
    seeds = [int(seed) for seed in parse_list(args.seeds)]
    protocols = ["random", "official"] if args.protocol == "both" else [args.protocol]
    log_features = ["duration", "src_bytes", "dst_bytes"] if args.log else []
    use_pca = not args.no_pca

    for protocol in protocols:
        for model_name in models:
            for seed in seeds:
                if model_name in {"rf", "xgb", "sklr"} and args.epochs is not None:
                    epochs = None
                else:
                    epochs = args.epochs
                run_dir = (
                    Path("results/runs/centralized")
                    / (
                        f"{model_name}_{args.variant}_{protocol}_{'pca' if use_pca else 'nopca'}_"
                        f"{'log' if log_features else 'nolog'}_seed{seed}"
                    )
                )
                if args.skip_existing and (run_dir / "result.json").exists():
                    print(f"skip {run_dir}")
                    continue
                print(f"\n=== centralized {model_name} {protocol} seed={seed} pca={use_pca} log={bool(log_features)} ===")
                result = run_centralized(
                    model_name=model_name,
                    protocol=protocol,
                    seed=seed,
                    use_pca=use_pca,
                    log_features=log_features,
                    n_components=10,
                    variant=args.variant,
                    device=args.device,
                    epochs=epochs,
                    class_balanced=args.class_balanced,
                )
                print(
                    f"{model_name} {protocol} seed={seed}: "
                    f"acc={result['metrics']['accuracy']:.4f} f1={result['metrics']['macro_f1']:.4f} "
                    f"params={result['parameters']} time={result['fit_seconds']:.1f}s"
                )


if __name__ == "__main__":
    main()
