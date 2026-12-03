import numpy as np

from flxai.metrics import binary_metrics, classification_metrics


def test_perfect_classification():
    y = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    metrics = classification_metrics(y, y)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["binary_accuracy"] == 1.0
    assert metrics["binary_attack_recall"] == 1.0
    assert metrics["binary_normal_recall"] == 1.0


def test_all_normal_prediction():
    y = np.array([0, 0, 1, 2, 3, 4])
    prediction = np.zeros_like(y)
    metrics = classification_metrics(y, prediction)
    assert metrics["binary_normal_recall"] == 1.0
    assert metrics["binary_attack_recall"] == 0.0


def test_binary_metrics_with_original_categories():
    original = np.array([0, 1, 2, 3, 4])
    y = (original != 0).astype(int)
    metrics = binary_metrics(y, y, original)
    assert metrics["accuracy"] == 1.0
    assert metrics["binary_attack_recall"] == 1.0
    assert metrics["flag_rates"]["U2R"] == 1.0
