"""Model definitions and training wrappers."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes: Sequence[int], num_classes: int, dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = []
        previous = input_dim
        for size in hidden_sizes:
            layers.extend([nn.Linear(previous, size), nn.ReLU()])
            if dropout:
                layers.append(nn.Dropout(dropout))
            previous = size
        layers.append(nn.Linear(previous, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class LinearClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class AEClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes: Sequence[int] = (64, 32), num_classes: int = 5):
        super().__init__()
        first, second = hidden_sizes
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, first),
            nn.ReLU(),
            nn.Linear(first, second),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(second, first),
            nn.ReLU(),
            nn.Linear(first, input_dim),
        )
        self.head = nn.Linear(second, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        logits = self.head(latent)
        return logits, reconstruction


class LSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int = 64, num_classes: int = 5):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence = x.unsqueeze(-1)
        _, (hidden, _) = self.lstm(sequence)
        return self.head(hidden[-1])


@dataclass
class FitResult:
    losses: List[float]
    seconds: float
    epochs: int


class TorchModel:
    def __init__(
        self,
        model: nn.Module,
        name: str,
        device: str = "cpu",
        learning_rate: float = 0.1,
        batch_size: int = 128,
        epochs: int = 40,
        seed: int = 0,
        reconstruction_weight: float = 0.5,
        optimizer_name: str = "sgd",
    ) -> None:
        self.model = model
        self.name = name
        self.device = torch.device(device)
        self.model.to(self.device)
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.seed = seed
        self.reconstruction_weight = reconstruction_weight
        self.optimizer_name = optimizer_name
        torch.manual_seed(seed)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: Optional[int] = None,
        proximal_mu: float = 0.0,
        global_state: Optional[Dict[str, torch.Tensor]] = None,
        class_weights: Optional[np.ndarray] = None,
        verbose: bool = False,
    ) -> FitResult:
        epochs = self.epochs if epochs is None else epochs
        dataset = TensorDataset(torch.from_numpy(np.asarray(X, dtype=np.float32)), torch.from_numpy(np.asarray(y, dtype=np.int64)))
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            drop_last=False,
        )
        if self.optimizer_name.lower() == "adam":
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        else:
            optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate, momentum=0.0)
        if class_weights is not None:
            weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=self.device)
            criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        else:
            criterion = nn.CrossEntropyLoss()
        reference = None
        if proximal_mu > 0 and global_state is not None:
            reference = {key: value.detach().to(self.device).clone() for key, value in global_state.items()}
        losses: List[float] = []
        start = time.perf_counter()
        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            seen = 0
            for features, labels in loader:
                features = features.to(self.device)
                labels = labels.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                output = self.model(features)
                if isinstance(output, tuple):
                    logits, reconstruction = output
                    loss = criterion(logits, labels) + self.reconstruction_weight * nn.functional.mse_loss(reconstruction, features)
                else:
                    loss = criterion(output, labels)
                if reference is not None:
                    proximal = torch.zeros((), device=self.device)
                    for name, parameter in self.model.named_parameters():
                        proximal = proximal + torch.sum((parameter - reference[name]) ** 2)
                    loss = loss + 0.5 * proximal_mu * proximal
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * len(labels)
                seen += len(labels)
            losses.append(epoch_loss / max(seen, 1))
            if verbose:
                print(f"epoch {epoch + 1}/{epochs} loss={losses[-1]:.6f}")
        return FitResult(losses=losses, seconds=time.perf_counter() - start, epochs=epochs)

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        features = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(self.device)
        output = self.model(features)
        logits = output[0] if isinstance(output, tuple) else output
        return torch.softmax(logits, dim=1).cpu().numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def get_state(self) -> Dict[str, torch.Tensor]:
        return {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}

    def set_state(self, state: Dict[str, torch.Tensor]) -> None:
        self.model.load_state_dict({key: value.to(self.device) for key, value in state.items()})

    @property
    def n_params(self) -> int:
        return int(sum(parameter.numel() for parameter in self.model.parameters()))

    @property
    def size_bytes(self) -> int:
        return self.n_params * 4


class SklearnModel:
    def __init__(self, model, name: str, seed: int = 0):
        self.model = model
        self.name = name
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray, **_: object) -> FitResult:
        start = time.perf_counter()
        self.model.fit(X, y)
        return FitResult(losses=[], seconds=time.perf_counter() - start, epochs=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


def build_model(name: str, input_dim: int, num_classes: int, variant: str = "long", seed: int = 0, device: str = "cpu") -> TorchModel | SklearnModel:
    name = name.lower()
    if name == "dnn":
        hidden = (160, 128) if variant == "long" else (64, 32)
        model = MLP(input_dim, hidden, num_classes)
        return TorchModel(model, name=name, device=device, learning_rate=0.1, batch_size=128, epochs=40, seed=seed)
    if name == "lr":
        model = LinearClassifier(input_dim, num_classes)
        return TorchModel(model, name=name, device=device, learning_rate=0.1, batch_size=128, epochs=40, seed=seed)
    if name == "ae":
        model = AEClassifier(input_dim, (64, 32), num_classes)
        return TorchModel(model, name=name, device=device, learning_rate=0.01, batch_size=128, epochs=20, seed=seed)
    if name == "lstm":
        model = LSTMClassifier(input_dim, 64, num_classes)
        return TorchModel(
            model,
            name=name,
            device=device,
            learning_rate=0.001,
            batch_size=128,
            epochs=20,
            seed=seed,
            optimizer_name="adam",
        )
    if name == "rf":
        model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)
        return SklearnModel(model, name=name, seed=seed)
    if name == "xgb":
        model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
            eval_metric="mlogloss",
        )
        return SklearnModel(model, name=name, seed=seed)
    if name == "sklr":
        model = LogisticRegression(max_iter=2000, n_jobs=-1, random_state=seed)
        return SklearnModel(model, name=name, seed=seed)
    raise ValueError(f"unknown model: {name}")


def parameter_count(name: str, input_dim: int, num_classes: int, variant: str = "long") -> int:
    model = build_model(name, input_dim, num_classes, variant=variant)
    if isinstance(model, TorchModel):
        return model.n_params
    return -1


def clone_state(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in state.items()}
