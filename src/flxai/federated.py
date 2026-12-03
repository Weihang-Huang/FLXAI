"""Federated learning simulator: FedAvg, FedProx and matched averaging."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import accuracy_score, f1_score

from .metrics import classification_metrics
from .models import SklearnModel, TorchModel, build_model, clone_state


@dataclass
class RoundRecord:
    round: int
    loss: float
    accuracy: float
    macro_f1: float
    seconds: float
    communication_bytes: int


@dataclass
class FederatedResult:
    algorithm: str
    rounds: List[RoundRecord]
    final_metrics: Dict[str, object]
    final_state: Dict[str, torch.Tensor]
    total_seconds: float
    model_size_bytes: int
    communication_bytes: int
    client_stats: List[Dict[str, object]]
    convergence_round: Optional[int]


def weighted_average(states: Sequence[Dict[str, torch.Tensor]], weights: Sequence[float]) -> Dict[str, torch.Tensor]:
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("weights must have positive sum")
    normalized = [weight / total for weight in weights]
    result: Dict[str, torch.Tensor] = {}
    for key in states[0]:
        accumulated = torch.zeros_like(states[0][key], dtype=torch.float64)
        for state, weight in zip(states, normalized):
            accumulated += state[key].double() * weight
        result[key] = accumulated.to(states[0][key].dtype)
    return result


def _linear_layers(model: TorchModel) -> List[int]:
    network = getattr(model.model, "network", None)
    if network is None:
        return []
    return [index for index, module in enumerate(network) if isinstance(module, torch.nn.Linear)]


def _activation_after(model: TorchModel, X: np.ndarray, linear_index: int) -> np.ndarray:
    network = model.model.network
    tensor = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(model.device)
    with torch.no_grad():
        for index, module in enumerate(network):
            tensor = module(tensor)
            if index == linear_index:
                break
    return tensor.cpu().numpy()


def _match_by_activation(global_activation: np.ndarray, client_activation: np.ndarray) -> np.ndarray:
    # Cosine similarity between global and client neurons.
    global_norm = global_activation / (np.linalg.norm(global_activation, axis=0, keepdims=True) + 1e-12)
    client_norm = client_activation / (np.linalg.norm(client_activation, axis=0, keepdims=True) + 1e-12)
    similarity = global_norm.T @ client_norm
    rows, columns = linear_sum_assignment(-similarity)
    permutation = np.empty(len(rows), dtype=int)
    permutation[rows] = columns
    return permutation


def _permute_client_state(
    state: Dict[str, torch.Tensor],
    linear_indices: Sequence[int],
    permutations: Dict[int, np.ndarray],
) -> Dict[str, torch.Tensor]:
    permuted = clone_state(state)
    for layer_number, linear_index in enumerate(linear_indices[:-1]):
        permutation = permutations[layer_number]
        weight_key = f"network.{linear_index}.weight"
        bias_key = f"network.{linear_index}.bias"
        permuted[weight_key] = permuted[weight_key][torch.from_numpy(permutation)]
        permuted[bias_key] = permuted[bias_key][torch.from_numpy(permutation)]
        next_weight_key = f"network.{linear_indices[layer_number + 1]}.weight"
        permuted[next_weight_key] = permuted[next_weight_key][:, torch.from_numpy(permutation)]
    return permuted


def fedma_average(
    global_model: TorchModel,
    client_models: Sequence[TorchModel],
    client_states: Sequence[Dict[str, torch.Tensor]],
    client_weights: Sequence[float],
    probe_X: np.ndarray,
) -> Dict[str, torch.Tensor]:
    linear_indices = _linear_layers(global_model)
    if len(linear_indices) < 2:
        return weighted_average(client_states, client_weights)

    global_state = global_model.get_state()
    permuted_states: List[Dict[str, torch.Tensor]] = []
    for client_model, client_state in zip(client_models, client_states):
        client_model.set_state(client_state)
        permutations: Dict[int, np.ndarray] = {}
        for layer_number, linear_index in enumerate(linear_indices[:-1]):
            # Activation index: the layer immediately after the linear layer, which
            # is the ReLU in the MLP used here.
            activation_index = linear_index + 1 if linear_index + 1 < len(global_model.model.network) else linear_index
            global_activation = _activation_after(global_model, probe_X, activation_index)
            client_activation = _activation_after(client_model, probe_X, activation_index)
            permutation = _match_by_activation(global_activation, client_activation)
            permutations[layer_number] = permutation
            # Reload the original state before the next layer is matched.
            client_model.set_state(client_state)
        permuted_states.append(_permute_client_state(client_state, linear_indices, permutations))
    return weighted_average(permuted_states, client_weights)


class FederatedSimulator:
    def __init__(
        self,
        model_name: str,
        variant: str,
        input_dim: int,
        num_classes: int,
        algorithm: str = "fedavg",
        proximal_mu: float = 0.0,
        rounds: int = 20,
        local_epochs: int = 2,
        batch_size: int = 128,
        learning_rate: Optional[float] = None,
        seed: int = 0,
        device: str = "cpu",
        convergence_threshold: float = 0.85,
    ) -> None:
        self.model_name = model_name
        self.variant = variant
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.algorithm = algorithm.lower()
        self.proximal_mu = proximal_mu
        self.rounds = rounds
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.seed = seed
        self.device = device
        self.convergence_threshold = convergence_threshold
        if self.algorithm not in {"fedavg", "fedprox", "fedma"}:
            raise ValueError(f"unknown federated algorithm: {algorithm}")
        if self.algorithm == "fedma" and model_name.lower() != "dnn":
            raise ValueError("FedMA is implemented only for the MLP/DNN model")

    def _new_model(self) -> TorchModel:
        model = build_model(
            self.model_name,
            self.input_dim,
            self.num_classes,
            variant=self.variant,
            seed=self.seed,
            device=self.device,
        )
        if not isinstance(model, TorchModel):
            raise TypeError("federated simulator requires a torch model")
        if self.learning_rate is not None:
            model.learning_rate = self.learning_rate
        model.batch_size = self.batch_size
        return model

    def run(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        partitions: Sequence[np.ndarray],
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> FederatedResult:
        global_model = self._new_model()
        global_state = global_model.get_state()
        client_models = [self._new_model() for _ in partitions]
        client_sizes = [int(len(partition)) for partition in partitions]
        model_size = global_model.size_bytes
        communication = 0
        records: List[RoundRecord] = []
        convergence_round: Optional[int] = None
        start = time.perf_counter()
        for round_number in range(1, self.rounds + 1):
            round_start = time.perf_counter()
            states = []
            losses = []
            for client_model, partition in zip(client_models, partitions):
                client_model.set_state(global_state)
                result = client_model.fit(
                    X_train[partition],
                    y_train[partition],
                    epochs=self.local_epochs,
                    proximal_mu=self.proximal_mu if self.algorithm == "fedprox" else 0.0,
                    global_state=global_state,
                )
                states.append(client_model.get_state())
                losses.append(float(result.losses[-1]) if result.losses else 0.0)
            if self.algorithm == "fedma":
                global_state = fedma_average(
                    global_model,
                    client_models,
                    states,
                    client_sizes,
                    X_train[partitions[0][: min(512, len(partitions[0]))]],
                )
            else:
                global_state = weighted_average(states, client_sizes)
            global_model.set_state(global_state)
            probabilities = global_model.predict_proba(X_test)
            predictions = probabilities.argmax(axis=1)
            round_accuracy = float(accuracy_score(y_test, predictions))
            round_f1 = float(f1_score(y_test, predictions, average="macro", zero_division=0))
            communication += len(partitions) * 2 * model_size
            records.append(
                RoundRecord(
                    round=round_number,
                    loss=float(np.mean(losses)),
                    accuracy=round_accuracy,
                    macro_f1=round_f1,
                    seconds=time.perf_counter() - round_start,
                    communication_bytes=communication,
                )
            )
            if convergence_round is None and round_accuracy >= self.convergence_threshold:
                convergence_round = round_number
            print(
                f"round {round_number:02d}/{self.rounds} "
                f"acc={round_accuracy:.4f} f1={round_f1:.4f} "
                f"loss={records[-1].loss:.4f} time={records[-1].seconds:.1f}s"
            )
        final_probabilities = global_model.predict_proba(X_test)
        final_predictions = final_probabilities.argmax(axis=1)
        final_accuracy = float(accuracy_score(y_test, final_predictions))
        final_f1 = float(f1_score(y_test, final_predictions, average="macro", zero_division=0))
        final_metrics = {"accuracy": final_accuracy, "macro_f1": final_f1}
        client_stats = [
            {
                "client": index,
                "size": int(len(partition)),
                "attack_share": float((y_train[partition] != 0).mean()) if len(partition) else 0.0,
            }
            for index, partition in enumerate(partitions)
        ]
        return FederatedResult(
            algorithm=self.algorithm,
            rounds=records,
            final_metrics=final_metrics,
            final_state=global_state,
            total_seconds=time.perf_counter() - start,
            model_size_bytes=model_size,
            communication_bytes=communication,
            client_stats=client_stats,
            convergence_round=convergence_round,
        )


class FederatedEnsemble:
    """Prediction-averaging ensemble for tree models (not FedAvg)."""

    def __init__(self, model_name: str, seed: int = 0, device: str = "cpu") -> None:
        self.model_name = model_name
        self.seed = seed
        self.device = device
        self.models: List[SklearnModel] = []

    def run(self, X_train: np.ndarray, y_train: np.ndarray, partitions: Sequence[np.ndarray], X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, object]:
        self.models = []
        start = time.perf_counter()
        for partition in partitions:
            model = build_model(self.model_name, X_train.shape[1], len(np.unique(y_train)), seed=self.seed, device=self.device)
            if not isinstance(model, SklearnModel):
                raise TypeError("ensemble requires sklearn models")
            model.fit(X_train[partition], y_train[partition])
            self.models.append(model)
        probabilities = np.mean([model.predict_proba(X_test) for model in self.models], axis=0)
        predictions = probabilities.argmax(axis=1)
        metrics = classification_metrics(y_test, predictions)
        return {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "metrics": metrics,
            "seconds": time.perf_counter() - start,
            "client_stats": [{"client": i, "size": int(len(p))} for i, p in enumerate(partitions)],
        }
