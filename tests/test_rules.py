from pathlib import Path

import numpy as np

from flxai.experiment import load_prepared
from flxai.rules import expert_rule_masks, high_precision_mask, rule_only_metrics


def test_rule_masks_on_official_split():
    split, encoded, _ = load_prepared("official", 0, False, ["duration", "src_bytes", "dst_bytes"], 10)
    masks = expert_rule_masks(split.test)
    assert set(masks) >= {"r2l_session", "snmp_tight", "u2r_privilege", "probe_zero", "dos_count"}
    mask = high_precision_mask(split.test, include_mailbomb=True, include_snmp_tight=True)
    assert mask.shape == (len(split.test),)
    assert mask.dtype == bool
    y = (encoded.y_test != 0).astype(int)
    metrics = rule_only_metrics(split.test, y)
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert metrics["tp"] + metrics["fn"] == int(y.sum())
