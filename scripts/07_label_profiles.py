"""Profiles of frequently missed labels."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flxai.data import load_datasets
from flxai.experiment import RAW_DIR

LABELS = ["normal", "guess_passwd", "warezmaster", "mscan", "processtable", "apache2", "mailbomb", "snmpguess", "snmpgetattack", "httptunnel"]
FEATURES = ["duration", "src_bytes", "dst_bytes", "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells", "num_access_files", "is_guest_login", "count", "srv_count", "serror_rate", "rerror_rate", "same_srv_rate", "diff_srv_rate", "dst_host_count", "dst_host_srv_count", "dst_host_same_src_port_rate", "dst_host_serror_rate", "dst_host_rerror_rate"]


def main() -> None:
    train, test = load_datasets(RAW_DIR)
    for label in LABELS:
        subset = test[test.label == label]
        if subset.empty:
            continue
        train_subset = train[train.label == label]
        print(f"\n=== {label}: test n={len(subset)}, train n={len(train_subset)} ===")
        print("service:", subset["service"].value_counts().head(6).to_dict())
        print("flag:", subset["flag"].value_counts().head(6).to_dict())
        print("protocol:", subset["protocol_type"].value_counts().to_dict())
        print(subset[FEATURES].median().to_string())
        print("quantiles 0.1/0.5/0.9:")
        print(subset[FEATURES].quantile([0.1, 0.5, 0.9]).T.to_string())

    normal = test[test.label == "normal"]
    print("\n=== normal medians for reference ===")
    print(normal[FEATURES].median().to_string())


if __name__ == "__main__":
    main()
