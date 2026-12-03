"""Splits, encoding, scaling, PCA and federated client partitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from .data import CATEGORICAL_FEATURES, CATEGORIES, NUMERIC_FEATURES


@dataclass
class Split:
    name: str
    seed: int
    train: pd.DataFrame
    test: pd.DataFrame


@dataclass
class EncodedData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    groups: Dict[str, List[int]]
    explained_variance: Optional[np.ndarray] = None
    cumulative_variance: Optional[float] = None
    pca_components: Optional[int] = None


def make_split(train: pd.DataFrame, official_test: pd.DataFrame, protocol: str, seed: int) -> Split:
    if protocol == "random":
        train_part, test_part = train_test_split(
            train,
            test_size=0.2,
            stratify=train["category"],
            random_state=seed,
        )
        return Split(name=f"random_seed{seed}", seed=seed, train=train_part.reset_index(drop=True), test=test_part.reset_index(drop=True))
    if protocol == "official":
        return Split(name=f"official_seed{seed}", seed=seed, train=train.reset_index(drop=True), test=official_test.reset_index(drop=True))
    raise ValueError(f"unknown protocol: {protocol}")


def save_split(split: Split, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{split.name}.npz"
    np.savez_compressed(
        path,
        train_index=split.train.index.to_numpy(),
        test_index=split.test.index.to_numpy(),
        train_labels=split.train["label"].to_numpy(),
        test_labels=split.test["label"].to_numpy(),
    )


class Preprocessor:
    """One-hot, optional log transform, MinMax scaling and optional PCA."""

    def __init__(
        self,
        categorical_vocabulary: Dict[str, Sequence[str]],
        log_features: Sequence[str] = (),
        use_pca: bool = False,
        n_components: int | float = 10,
        seed: int = 0,
    ) -> None:
        self.categorical_vocabulary = {key: list(value) for key, value in categorical_vocabulary.items()}
        self.log_features = list(log_features)
        self.use_pca = use_pca
        self.n_components = n_components
        self.seed = seed

    def fit(self, train: pd.DataFrame) -> "Preprocessor":
        numeric = train[NUMERIC_FEATURES].copy()
        for column in self.log_features:
            numeric[column] = np.log1p(numeric[column])
        self.scaler = MinMaxScaler()
        self.scaler.fit(numeric.to_numpy())

        self.encoder = OneHotEncoder(
            categories=[self.categorical_vocabulary[column] for column in CATEGORICAL_FEATURES],
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.float32,
        )
        self.encoder.fit(train[CATEGORICAL_FEATURES].to_numpy())

        self.numeric_names = list(NUMERIC_FEATURES)
        onehot_names = list(self.encoder.get_feature_names_out(CATEGORICAL_FEATURES))
        self.feature_names = self.numeric_names + onehot_names
        self.groups = {column: [i] for i, column in enumerate(self.numeric_names)}
        onehot_offset = len(self.numeric_names)
        for column in CATEGORICAL_FEATURES:
            indices = [onehot_offset + i for i, name in enumerate(onehot_names) if name.startswith(f"{column}_")]
            self.groups[column] = indices

        encoded_train = self._encode(train)
        if self.use_pca:
            self.pca = PCA(n_components=self.n_components, random_state=self.seed)
            self.pca.fit(encoded_train)
            self.explained_variance = self.pca.explained_variance_ratio_.astype(float)
            self.cumulative_variance = float(self.explained_variance.sum())
            self.pca_components = int(self.pca.n_components_)
        else:
            self.pca = None
            self.explained_variance = None
            self.cumulative_variance = None
            self.pca_components = None
        return self

    def _encode(self, frame: pd.DataFrame) -> np.ndarray:
        numeric = frame[NUMERIC_FEATURES].copy()
        for column in self.log_features:
            numeric[column] = np.log1p(numeric[column])
        numeric_scaled = self.scaler.transform(numeric.to_numpy()).astype(np.float32)
        categorical = self.encoder.transform(frame[CATEGORICAL_FEATURES].to_numpy()).astype(np.float32)
        return np.hstack([numeric_scaled, categorical])

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        encoded = self._encode(frame)
        if self.pca is not None:
            return self.pca.transform(encoded).astype(np.float32)
        return encoded

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "Preprocessor":
        return joblib.load(path)


def build_vocabulary(train: pd.DataFrame, test: pd.DataFrame) -> Dict[str, Sequence[str]]:
    vocabulary = {}
    for column in CATEGORICAL_FEATURES:
        values = sorted(set(train[column].astype(str)) | set(test[column].astype(str)))
        vocabulary[column] = values
    return vocabulary


def prepare_encoded(
    split: Split,
    vocabulary: Dict[str, Sequence[str]],
    use_pca: bool,
    n_components: int | float,
    log_features: Sequence[str] = (),
    seed: int = 0,
) -> Tuple[EncodedData, Preprocessor]:
    preprocessor = Preprocessor(
        categorical_vocabulary=vocabulary,
        log_features=log_features,
        use_pca=use_pca,
        n_components=n_components,
        seed=seed,
    )
    preprocessor.fit(split.train)
    X_train = preprocessor.transform(split.train)
    X_test = preprocessor.transform(split.test)
    y_train = split.train["category"].map({name: i for i, name in enumerate(CATEGORIES)}).to_numpy()
    y_test = split.test["category"].map({name: i for i, name in enumerate(CATEGORIES)}).to_numpy()
    return EncodedData(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        feature_names=preprocessor.feature_names,
        groups=preprocessor.groups,
        explained_variance=preprocessor.explained_variance,
        cumulative_variance=preprocessor.cumulative_variance,
        pca_components=preprocessor.pca_components,
    ), preprocessor


def iid_partition(y: np.ndarray, n_clients: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y))
    return [indices[i::n_clients] for i in range(n_clients)]


def dirichlet_partition(y: np.ndarray, n_clients: int, alpha: float, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    buckets: List[List[int]] = [[] for _ in range(n_clients)]
    for label in np.unique(y):
        label_indices = np.flatnonzero(y == label)
        rng.shuffle(label_indices)
        proportions = rng.dirichlet(np.full(n_clients, alpha))
        start = 0
        for client, proportion in enumerate(proportions):
            count = int(round(proportion * len(label_indices)))
            if client == n_clients - 1:
                count = len(label_indices) - start
            buckets[client].extend(label_indices[start : start + count].tolist())
            start += count
    partitions = [np.array(sorted(bucket), dtype=int) for bucket in buckets]
    # Avoid empty clients by moving one record from the largest client.
    for client, partition in enumerate(partitions):
        if len(partition) == 0:
            donor = max(range(n_clients), key=lambda i: len(partitions[i]))
            if len(partitions[donor]) <= 1:
                raise RuntimeError("cannot repair empty Dirichlet client")
            partitions[client] = partitions[donor][:1]
            partitions[donor] = partitions[donor][1:]
    return partitions


def partition_stats(y: np.ndarray, partitions: Sequence[np.ndarray]) -> Dict[str, object]:
    stats = []
    for client, indices in enumerate(partitions):
        labels = y[indices]
        counts = {name: int((labels == i).sum()) for i, name in enumerate(CATEGORIES)}
        stats.append(
            {
                "client": client,
                "size": int(len(indices)),
                "attack_share": float((labels != 0).mean()) if len(indices) else 0.0,
                "counts": counts,
            }
        )
    return {
        "n_clients": len(partitions),
        "sizes": [entry["size"] for entry in stats],
        "attack_shares": [entry["attack_share"] for entry in stats],
        "clients": stats,
    }
