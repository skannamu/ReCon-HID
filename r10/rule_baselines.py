#!/usr/bin/env python3
"""Simple rule baselines (2026-12-01, pre-submission, exploratory; pre-registered in working/LOG.md).

Runs the unchanged R2 prior-detector pipeline (r2/prior_detectors.py: same inputs, gates, Calibration
thresholds, pAUC and analysis) with the detector set replaced by attack-free timing rules:
  duckhunt_speed       window press rate (keys/s), as in R2
  ukip_burst           UKIP-style burst rule: -(minimum over the window of the mean of 5 consecutive
                       press intervals); a fast burst anywhere in the window scores high
  interval_regularity  -(robust coefficient of variation of active press intervals); regular input scores high
  short_hold           -(median key hold in the window); short holds score high
Usage: same subcommands and arguments as prior_detectors.py (score / analyze)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r2"))
import prior_detectors as P  # noqa: E402

K = 5


def ukip_burst(ds):
    iv = ds.sequence_array.astype(np.float64)[:, 1:, 1]
    cs = np.concatenate([np.zeros((len(iv), 1)), np.cumsum(iv, axis=1)], axis=1)
    return -((cs[:, K:] - cs[:, :-K]) / K).min(axis=1)


def regularity(ds):
    return -ds.context_array.astype(np.float64)[:, 2]


def short_hold(ds):
    return -np.median(ds.sequence_array.astype(np.float64)[:, :, 0], axis=1)


def fit(x_norm612, enrol_raw):
    return dict(duckhunt_speed=lambda ds, x: P.raw_ctx(ds)[:, 0], ukip_burst=lambda ds, x: ukip_burst(ds),
                interval_regularity=lambda ds, x: regularity(ds), short_hold=lambda ds, x: short_hold(ds)), \
        dict(lw_shrinkage=float("nan"), sm_zero_mad_features=0)


P.DETECTORS = ("duckhunt_speed", "ukip_burst", "interval_regularity", "short_hold")
P.GLOBAL_DETECTORS = P.DETECTORS
P.fit_detectors = fit

if __name__ == "__main__":
    from src.features.schema import SEQUENCE_FEATURES, WINDOW_CONTEXT_FEATURES
    assert SEQUENCE_FEATURES[0] == "hold_time_s" and SEQUENCE_FEATURES[1] == "press_interval_s"
    assert WINDOW_CONTEXT_FEATURES[2] == "active_press_interval_robust_cv"
    P.main()
