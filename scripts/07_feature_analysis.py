"""Inspect raw feature signatures of rare and unseen attack types."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.data import load_datasets
from flxai.experiment import RAW_DIR

FEATURES = [
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_src_port_rate",
    "dst_host_serror_rate",
    "dst_host_rerror_rate",
]


def main() -> None:
    train, test = load_datasets(RAW_DIR)
    print("TRAIN category means")
    print(train.groupby("category")[FEATURES].mean().T.to_string())
    print("\nTEST category means")
    print(test.groupby("category")[FEATURES].mean().T.to_string())

    print("\nTEST rare/unseen attack labels: nonzero signature features")
    unseen = sorted(set(test["label"]) - set(train["label"]))
    subset = test[test["label"].isin(unseen)]
    summary = subset.groupby("label")[FEATURES].agg(["mean", "max"])
    print(summary.to_string())

    print("\nTRAIN rare category signature quantiles")
    for category in ["R2L", "U2R"]:
        print(category)
        print(train[train.category == category][FEATURES].quantile([0.5, 0.9, 0.99]).T.to_string())

    print("\nTEST unseen labels counts")
    print(subset["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
