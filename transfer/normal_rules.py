"""Normal-training rules (B0). See protocols/B0_PROTOCOL.json.

R1_equal_passwarn (alias "equal") calls the pilot's db._balance_normal_train
verbatim, so G0-reproduced results stay bit-identical. The other rules use the
same canonical balanced_subsample with stride 5, cap 3000 and the same seed,
changing only balance_mode and/or the session set used for TRAINING.
"""
from __future__ import annotations

import csv
import hashlib
from functools import lru_cache
from pathlib import Path

VALIDATOR = Path("/data/reconhid_js/paper_final/01_dataset/validation_n10_clean/session_validation.csv")
VALIDATOR_SHA256 = "a6ef51bde6e2a8cba013cf477526302a1d2ba3790044240ebf73210aa35d6f08"

# rule -> (balance_mode, pass_only)
RULES = {
    "equal": ("equal", False),               # legacy name used by A2_G0 / A4_SEEDS
    "R1_equal_passwarn": ("equal", False),
    "R2_equal_pass": ("equal", True),
    "R3_cap_passwarn": ("cap", False),
    "R4_cap_pass": ("cap", True),
}
B0_RULES = ("R1_equal_passwarn", "R2_equal_pass", "R3_cap_passwarn", "R4_cap_pass")


def _truthy(v: str) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "y")


@lru_cache(maxsize=1)
def session_status() -> dict[str, tuple[str, bool]]:
    h = hashlib.sha256(VALIDATOR.read_bytes()).hexdigest()
    if h != VALIDATOR_SHA256:
        raise RuntimeError("session_validation.csv hash changed")
    out = {}
    with VALIDATOR.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            out[r["session_id"].strip()] = (r["status"].strip().upper(), _truthy(r["is_valid_for_training"]))
    return out


def apply_rule(train_raw, rule: str, seed: int):
    """Return (balanced_train_dataset, report) for a normal-training rule."""
    if rule not in RULES:
        raise ValueError(f"unknown normal rule {rule}")
    from src.journal_extension import detector_baselines as db
    if rule in ("equal", "R1_equal_passwarn"):
        return db._balance_normal_train(train_raw, seed=seed)
    from src.data_v2 import BalancedSamplingConfig, balanced_subsample
    mode, pass_only = RULES[rule]
    ds = train_raw
    status = session_status()
    missing = {s.session_id for s in ds} - set(status)
    if missing:
        raise RuntimeError(f"{len(missing)} training sessions absent from validator")
    if pass_only:
        keep = [i for i, s in enumerate(ds) if status[s.session_id] == ("PASS", True)]
        ds = ds.subset(keep)
    result = balanced_subsample(ds, config=BalancedSamplingConfig(
        enabled=True, window_stride=5, balance_mode=mode, target_windows_per_group=None,
        max_windows_per_group=3000, seed=seed))
    report = dict(result.report) if isinstance(result.report, dict) else {}
    report["rule"] = rule
    report["pass_only"] = pass_only
    return result.dataset, report
