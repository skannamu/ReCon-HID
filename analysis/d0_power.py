#!/usr/bin/env python3
"""D0 design input: effect sizes and power of H1, H2, H2b from the already-inspected A_final.

Metric (D0 primary): per Test participant, standardised pAUC (FPR<=5%), mean of its
9 splits, mean of RF and XGB. Data: B_MAIN (model seed 20261107, normal rule R1).
Test: exact one-sided sign-flip, n = 10. Holm over {H1, H1-MLP, H2, H2b} (m = 4):
step levels alpha/4, alpha/3, alpha/2, alpha for a one-sided family-wise alpha.
H1-MLP uses the MLP target only; the others average RF and XGB.
Power: resample participants (with replacement) from the observed participant
differences shifted to a hypothesised mean (spread kept). Design input only.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import statistics as st
from collections import defaultdict

# name -> (weights, detectors averaged). H1_MLP added by user decision 2026-11-30 (hypothesis
# generated from the A_final exploration; MLP config was fixed 2026-11-29 before any MLP result).
HYP = {
    "H1_parent_guided_vs_random_parent": {"GG": .5, "RG": .5, "GR": -.5, "RR": -.5},
    "H1_MLP_parent_guided_vs_random_parent": {"GG": .5, "RG": .5, "GR": -.5, "RR": -.5},
    "H2_H_GG_vs_H_RR": {"H_GG": 1, "H_RR": -1},
    "H2b_H_GG_vs_STAT960": {"H_GG": 1, "STAT960": -1},
}
PATTERNS = list(itertools.product((-1, 1), repeat=10))


def p_greater(x):
    obs = sum(x)
    return sum(1 for s in PATTERNS if sum(a * b for a, b in zip(x, s)) >= obs - 1e-15) / 1024


def power(d, delta, alpha, n_sim=2000, seed=11):
    rng = random.Random(seed)
    mu = st.mean(d)
    sh = [x - mu + delta for x in d]
    return sum(p_greater([sh[rng.randrange(10)] for _ in range(10)]) < alpha + 1e-12 for _ in range(n_sim)) / n_sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--alpha", type=float, default=0.025, help="one-sided family-wise alpha")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cell = defaultdict(list)
    for r in csv.DictReader(open(a.metrics)):
        if r["model_seed"] != "20261107":
            continue
        p = r["split"].split("__cal_")[0].removeprefix("test_")
        cell[(p, r["arm"], r["detector"])].append(float(r["pauc_std_le5"]))
    assert all(len(v) == 9 for v in cell.values()), "9 splits per participant"
    m = {k: st.mean(v) for k, v in cell.items()}
    ps = sorted({k[0] for k in m})
    k = len(HYP)
    out = {"alpha_family_one_sided": a.alpha, "holm_levels": [a.alpha / (k - i) for i in range(k)], "hypotheses": {}}
    for name, w in HYP.items():
        dets = ("mlp",) if "MLP" in name else ("random_forest", "xgboost")
        d = [st.mean(sum(wt * m[(p, arm, det)] for arm, wt in w.items()) for det in dets) for p in ps]
        sd = st.stdev(d)
        rec = dict(mean_pp=100 * st.mean(d), sd_pp=100 * sd, dz=st.mean(d) / sd if sd else None,
                   wins=sum(x > 0 for x in d), p_one_sided=p_greater(d))
        rec["power_at_observed"] = {f"{lv:.4f}": power(d, st.mean(d), lv) for lv in out["holm_levels"]}
        rec["power_grid_first_step"] = {f"{100 * g:.2f}pp": power(d, g, a.alpha / k)
                                        for g in (0.0025, 0.005, 0.01, 0.02, 0.03, 0.05)}
        out["hypotheses"][name] = rec
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
