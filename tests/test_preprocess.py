from pathlib import Path

import numpy as np

from flxai.data import load_datasets
from flxai.preprocess import build_vocabulary, dirichlet_partition, iid_partition, make_split, prepare_encoded

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_encoding_dimensions_and_pca_variance():
    train, test = load_datasets(RAW)
    split = make_split(train, test, "random", 0)
    vocabulary = build_vocabulary(train, test)
    encoded, preprocessor = prepare_encoded(split, vocabulary, use_pca=False, n_components=10, seed=0)
    assert encoded.X_train.shape[1] == 122
    assert len(encoded.groups) == 41
    assert len(encoded.feature_names) == 122
    assert max(max(indices) for indices in encoded.groups.values()) < encoded.X_train.shape[1]

    encoded_pca, preprocessor_pca = prepare_encoded(split, vocabulary, use_pca=True, n_components=10, seed=0)
    assert encoded_pca.X_train.shape[1] == 10
    assert encoded_pca.cumulative_variance is not None
    assert encoded_pca.cumulative_variance < 0.95


def test_partitions_cover_all_records():
    train, test = load_datasets(RAW)
    split = make_split(train, test, "random", 0)
    vocabulary = build_vocabulary(train, test)
    encoded, _ = prepare_encoded(split, vocabulary, use_pca=False, n_components=10, seed=0)
    for partitions in [
        iid_partition(encoded.y_train, 10, 0),
        dirichlet_partition(encoded.y_train, 10, 0.5, 0),
        dirichlet_partition(encoded.y_train, 10, 0.1, 0),
    ]:
        assert len(partitions) == 10
        assert all(len(partition) > 0 for partition in partitions)
        assert sum(len(partition) for partition in partitions) == len(encoded.y_train)
        assert len(np.unique(np.concatenate(partitions))) == len(encoded.y_train)
