"""NSL-KDD loading, verification and label grouping."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

FEATURE_NAMES = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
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
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
ALL_COLUMNS = FEATURE_NAMES + ["label", "difficulty"]
CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
NUMERIC_FEATURES = [c for c in FEATURE_NAMES if c not in CATEGORICAL_FEATURES]

CATEGORIES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

ATTACK_TO_CATEGORY: Dict[str, str] = {
    # Normal
    "normal": "Normal",
    # DoS
    "back": "DoS",
    "land": "DoS",
    "neptune": "DoS",
    "pod": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "mailbomb": "DoS",
    "apache2": "DoS",
    "processtable": "DoS",
    "udpstorm": "DoS",
    # Probe
    "satan": "Probe",
    "ipsweep": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "mscan": "Probe",
    "saint": "Probe",
    # R2L
    "guess_passwd": "R2L",
    "ftp_write": "R2L",
    "imap": "R2L",
    "phf": "R2L",
    "multihop": "R2L",
    "warezmaster": "R2L",
    "warezclient": "R2L",
    "spy": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",
    "snmpguess": "R2L",
    "snmpgetattack": "R2L",
    "sendmail": "R2L",
    "named": "R2L",
    "worm": "R2L",
    # U2R
    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "perl": "U2R",
    "rootkit": "U2R",
    "ps": "U2R",
    "sqlattack": "U2R",
    "xterm": "U2R",
    "httptunnel": "U2R",
}

DOWNLOADS = {
    "KDDTrain+.txt": (
        "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
        "f5592a95d1d1428348dfa6ca9652a800",
    ),
    "KDDTest+.txt": (
        "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
        "7c6d1b1af246690766394920d6b4c751",
    ),
}

EXPECTED_TRAIN_COUNTS = {
    "Normal": 67343,
    "DoS": 45927,
    "Probe": 11656,
    "R2L": 995,
    "U2R": 52,
}
EXPECTED_TEST_COUNTS = {
    "Normal": 9711,
    "DoS": 7458,
    "Probe": 2421,
    "R2L": 2754,
    "U2R": 200,
}


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "flxai-replication/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as out:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            out.write(block)


def ensure_data(raw_dir: Path, verify: bool = True) -> Dict[str, Path]:
    paths: Dict[str, Path] = {}
    for name, (url, expected) in DOWNLOADS.items():
        path = raw_dir / name
        if not path.exists():
            print(f"downloading {name} ...")
            download_file(url, path)
        actual = md5sum(path)
        if verify and actual != expected:
            raise RuntimeError(
                f"MD5 mismatch for {path}: expected {expected}, got {actual}. "
                "Delete the file and retry, or add the known hash to data.py."
            )
        print(f"{name}: md5={actual} size={path.stat().st_size:,} bytes")
        paths[name] = path
    return paths


def load_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, names=ALL_COLUMNS, header=None, dtype=str)
    frame = frame.apply(lambda column: column.str.strip())
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["label"] = frame["label"].str.lower()
    missing = sorted(set(frame["label"]) - set(ATTACK_TO_CATEGORY))
    if missing:
        raise ValueError(f"Unmapped NSL-KDD labels in {path.name}: {missing}")
    frame["category"] = frame["label"].map(ATTACK_TO_CATEGORY)
    frame["is_attack"] = (frame["category"] != "Normal").astype(int)
    return frame


def load_datasets(raw_dir: Path, verify: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    paths = ensure_data(raw_dir, verify=verify)
    train = load_frame(paths["KDDTrain+.txt"])
    test = load_frame(paths["KDDTest+.txt"])
    return train, test


def count_categories(frame: pd.DataFrame) -> Dict[str, int]:
    return {str(k): int(v) for k, v in frame["category"].value_counts().reindex(CATEGORIES, fill_value=0).items()}


def verify_counts(train: pd.DataFrame, test: pd.DataFrame) -> None:
    train_counts = count_categories(train)
    test_counts = count_categories(test)
    if train_counts != EXPECTED_TRAIN_COUNTS:
        raise AssertionError(f"train category counts differ: {train_counts} != {EXPECTED_TRAIN_COUNTS}")
    if test_counts != EXPECTED_TEST_COUNTS:
        raise AssertionError(f"test category counts differ: {test_counts} != {EXPECTED_TEST_COUNTS}")
    print("train counts:", train_counts)
    print("test counts:", test_counts)
    print(f"train rows: {len(train):,}; test rows: {len(test):,}")
