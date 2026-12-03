"""Expert rule layer for open-world network intrusion detection.

The rules encode connection-level signatures for known attack families and
for behaviour that recurs in unseen variants. They operate on the raw NSL-KDD
columns and are independent of the learned classifier.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def expert_rule_masks(frame: pd.DataFrame) -> Dict[str, np.ndarray]:
    frame = frame.reset_index(drop=True)
    return {
        "guest_login": (frame["is_guest_login"] > 0).to_numpy(),
        "failed_logins": (frame["num_failed_logins"] > 0).to_numpy(),
        "r2l_session": (
            frame["service"].isin(["pop_3", "telnet", "ftp", "ftp_data"])
            & (frame["logged_in"] == 1)
            & (frame["src_bytes"] < 500)
            & (frame["dst_bytes"] < 500)
            & (frame["duration"] > 0)
            & (frame["count"] <= 2)
        ).to_numpy(),
        "snmp_like": (
            frame["service"].isin(["private", "other"])
            & (frame["protocol_type"] == "udp")
            & (frame["src_bytes"] < 150)
            & (frame["dst_bytes"] < 200)
            & (frame["dst_host_srv_count"] >= 240)
        ).to_numpy(),
        "snmp_tight": (
            frame["service"].isin(["private", "other"])
            & (frame["protocol_type"] == "udp")
            & (frame["count"] <= 5)
            & (frame["srv_count"] <= 5)
            & (frame["dst_host_same_src_port_rate"] <= 0.05)
            & (frame["dst_host_srv_count"] >= 240)
            & (frame["src_bytes"] < 150)
            & (frame["dst_bytes"] < 200)
            & (frame["dst_host_count"] >= 240)
        ).to_numpy(),
        "u2r_privilege": (
            (frame["root_shell"] > 0)
            | (frame["su_attempted"] > 0)
            | (frame["num_root"] > 0)
            | (frame["num_file_creations"] > 0)
            | (frame["num_shells"] > 0)
        ).to_numpy(),
        "probe_zero": (
            (frame["src_bytes"] <= 0)
            & (frame["dst_bytes"] <= 0)
            & (frame["flag"].isin(["REJ", "S0", "RSTO", "RSTR"]))
            & ((frame["rerror_rate"] > 0.5) | (frame["diff_srv_rate"] > 0.5))
        ).to_numpy(),
        "dos_errors": ((frame["serror_rate"] > 0.5) | (frame["dst_host_serror_rate"] > 0.5)).to_numpy(),
        "dos_count": ((frame["count"] > 100) & (frame["same_srv_rate"] < 0.5)).to_numpy(),
        "apache_like": ((frame["service"] == "http") & (frame["dst_bytes"] == 0) & (frame["src_bytes"] > 10000)).to_numpy(),
        "processtable_like": (
            (frame["service"] == "telnet")
            & (frame["src_bytes"] == 0)
            & (frame["dst_bytes"] < 100)
            & (frame["duration"] > 100)
        ).to_numpy(),
        "mailbomb_like": (
            (frame["service"] == "smtp")
            & (frame["src_bytes"] > 2000)
            & (frame["dst_bytes"] < 500)
            & (frame["count"] <= 5)
        ).to_numpy(),
        "httptunnel_like": (
            (frame["service"] == "other")
            & (frame["src_bytes"] == 0)
            & (frame["dst_bytes"] == 0)
            & (frame["flag"] == "REJ")
        ).to_numpy(),
    }


def high_precision_mask(
    frame: pd.DataFrame,
    include_mailbomb: bool = True,
    include_snmp: bool = False,
    include_snmp_tight: bool = False,
) -> np.ndarray:
    masks = expert_rule_masks(frame)
    keys = [
        "guest_login",
        "failed_logins",
        "r2l_session",
        "u2r_privilege",
        "probe_zero",
        "dos_errors",
        "dos_count",
        "apache_like",
        "processtable_like",
        "httptunnel_like",
    ]
    if include_mailbomb:
        keys.append("mailbomb_like")
    if include_snmp:
        keys.append("snmp_like")
    if include_snmp_tight:
        keys.append("snmp_tight")
    mask = np.zeros(len(frame), dtype=bool)
    for key in keys:
        mask |= masks[key]
    return mask


def rule_only_metrics(frame: pd.DataFrame, y_binary: np.ndarray) -> Dict[str, float]:
    mask = high_precision_mask(frame)
    tp = float((mask & (y_binary == 1)).sum())
    fp = float((mask & (y_binary == 0)).sum())
    fn = float(((~mask) & (y_binary == 1)).sum())
    tn = float(((~mask) & (y_binary == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    normal_precision = tn / (tn + fn) if tn + fn else 0.0
    normal_recall = tn / (tn + fp) if tn + fp else 0.0
    attack_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    normal_f1 = 2 * normal_precision * normal_recall / (normal_precision + normal_recall) if normal_precision + normal_recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "attack_precision": precision,
        "attack_recall": recall,
        "normal_precision": normal_precision,
        "normal_recall": normal_recall,
        "attack_f1": attack_f1,
        "normal_f1": normal_f1,
        "macro_f1": (attack_f1 + normal_f1) / 2,
    }
