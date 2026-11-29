#!/usr/bin/env python3
"""D0 precision/power for H1 from the already-inspected A_final (A2_G0 + A4_SEEDS).

H1 metric (plan D3): per Test participant, standardised pAUC (FPR<=5%), mean of
9 splits, mean of RF and XGB; contrast = mean(RG, GG) - mean(RR, GR).
Test: exact one-sided sign-flip, n = 10, Holm m = 2 -> first-step alpha 0.025.

Power is estimated by resampling participants (with replacement) from the
observed participant differences, after shifting them to a hypothesised mean
delta (spread kept). Exploratory design input only.
"""
from __future__ import annotations

import csv
import itertools
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
SEEDS = ("20261107", "20261201", "20261202", "20261203", "20261204")
METRIC = sys.argv[1] if len(sys.argv) > 1 else "pauc_std_le5"


def load():
    vals = defaultdict(list)  # (split, arm, detector) -> values over seeds
    for root in (ROOT / "A2_G0", ROOT / "A4_SEEDS"):
        for r in csv.DictReader(open(root / "METRICS_A3.csv")):
            if r["model_seed"] in SEEDS and r["arm"] in ("RR", "GR", "RG", "GG"):
                vals[(r["split"], r["arm"], r["detector"])].append(float(r[METRIC]))
    assert all(len(v) == 5 for v in vals.values()), "seed coverage"
    part = defaultdict(list)
    for (s, arm, d), v in vals.items():
        part[(s.split("__cal_")[0].removeprefix("test_"), arm, d)].append(st.mean(v))
    m = {k: st.mean(v) for k, v in part.items()}
    ps = sorted({k[0] for k in m})
    d = []
    for p in ps:
        per_det = [.5 * (m[(p, "GG", det)] + m[(p, "RG", det)]) - .5 * (m[(p, "RR", det)] + m[(p, "GR", det)])
                   for det in ("random_forest", "xgboost")]
        d.append(st.mean(per_det))
    return ps, d


PATTERNS = list(itertools.product((-1, 1), repeat=10))


def p_greater(x):
    obs = sum(x)
    return sum(1 for s in PATTERNS if sum(a * b for a, b in zip(x, s)) >= obs - 1e-15) / 1024


def power(d, delta, n_sim=2000, alpha=0.025, seed=7):
    rng = random.Random(seed)
    mu = st.mean(d)
    shifted = [x - mu + delta for x in d]
    hits = 0
    for _ in range(n_sim):
        x = [shifted[rng.randrange(10)] for _ in range(10)]
        hits += p_greater(x) < alpha
    return hits / n_sim


def main():
    ps, d = load()
    sd = st.stdev(d)
    out = dict(metric=METRIC, n=len(d), observed_mean_pp=100 * st.mean(d), sd_pp=100 * sd,
               dz=st.mean(d) / sd, wins=sum(x > 0 for x in d), p_one_sided=p_greater(d))
    grid = [0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02]
    out["power_by_delta_pp"] = {f"{100 * g:.2f}": power(d, g) for g in grid}
    out["power_at_observed"] = power(d, st.mean(d))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
