"""Measure model size, local update time, inference latency and payload."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.experiment import AGGREGATED_DIR, seed_everything
from flxai.models import build_model


def measure_update(model_name: str, variant: str, n_records: int, repeats: int = 5) -> dict:
    seed_everything(0)
    X = np.random.rand(n_records, 122).astype(np.float32)
    y = np.random.randint(0, 5, n_records)
    times = []
    for _ in range(repeats):
        model = build_model(model_name, 122, 5, variant=variant, seed=0, device="cpu")
        result = model.fit(X, y, epochs=2)
        times.append(result.seconds)
    return {
        "records": n_records,
        "repeats": repeats,
        "median_seconds": float(np.median(times)),
        "times": times,
    }


def measure_inference(model_name: str, variant: str, repeats: int = 5) -> dict:
    seed_everything(0)
    model = build_model(model_name, 122, 5, variant=variant, seed=0, device="cpu")
    single = np.random.rand(1, 122).astype(np.float32)
    batch = np.random.rand(1024, 122).astype(np.float32)
    latencies = []
    for _ in range(200):
        start = time.perf_counter()
        model.predict_proba(single)
        latencies.append(time.perf_counter() - start)
    throughputs = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict_proba(batch)
        elapsed = time.perf_counter() - start
        throughputs.append(len(batch) / elapsed)
    return {
        "latency_median_us": float(np.median(latencies) * 1e6),
        "latency_p95_us": float(np.percentile(latencies, 95) * 1e6),
        "batch_size": len(batch),
        "throughput_records_per_second_median": float(np.median(throughputs)),
        "throughput_values": throughputs,
    }


def main() -> None:
    torch.set_num_threads(1)
    results = {}
    for variant in ["long", "short"]:
        model = build_model("dnn", 122, 5, variant=variant, seed=0, device="cpu")
        results[variant] = {
            "parameters": model.n_params,
            "model_bytes": model.size_bytes,
            "communication_bytes_per_client_round": 2 * model.size_bytes,
            "communication_bytes_total_10_clients_20_rounds": 2 * model.size_bytes * 10 * 20,
            "updates": [
                measure_update("dnn", variant, 1000),
                measure_update("dnn", variant, 5000),
                measure_update("dnn", variant, 12600),
            ],
            "inference": measure_inference("dnn", variant),
        }
    AGGREGATED_DIR.mkdir(parents=True, exist_ok=True)
    (AGGREGATED_DIR / "edge_cost.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
