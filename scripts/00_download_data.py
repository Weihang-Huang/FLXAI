"""Download and verify NSL-KDD, then report class counts."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.data import count_categories, load_datasets, verify_counts
from flxai.experiment import RAW_DIR


def main() -> None:
    train, test = load_datasets(RAW_DIR)
    verify_counts(train, test)
    print("train:", count_categories(train))
    print("test:", count_categories(test))


if __name__ == "__main__":
    main()
