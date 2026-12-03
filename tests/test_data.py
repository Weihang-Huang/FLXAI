from pathlib import Path

from flxai.data import EXPECTED_TEST_COUNTS, EXPECTED_TRAIN_COUNTS, count_categories, load_datasets

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_counts():
    train, test = load_datasets(RAW)
    assert count_categories(train) == EXPECTED_TRAIN_COUNTS
    assert count_categories(test) == EXPECTED_TEST_COUNTS
    assert len(train) == 125_973
    assert len(test) == 22_544


def test_unseen_attack_types():
    train, test = load_datasets(RAW)
    unseen = set(test["label"]) - set(train["label"])
    assert len(unseen) == 17
    assert test["label"].isin(unseen).sum() == 3_750
