#!/usr/bin/env python3
"""Operating-point decomposition of the 2x2 TPR effect (A3 diagnostic).

For each split and detector, the four arms are compared at a COMMON Test-normal
FPR f_s = mean of the four arms' realised Test FPRs at their own 1% calibration
thresholds (so the operating point is the one the calibrated detectors actually
reach, not an oracle choice per arm). Each arm's threshold for f_s is the
'higher' quantile of its own Test-normal scores. Reports, per arm, TPR at f_s,
and the calibrated-threshold TPR, so that

  calibrated TPR effect  =  effect at common realised FPR  +  threshold-placement effect.

Diagnostic only (uses Test-normal scores to set the matched thresholds).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats as S  # noqa: E402

ARMS = ("RR", "GR", "RG", "GG")


def tpr_at_fpr(test, afinal, f):
    if f <= 0:
        thr = test.max()
    else:
        thr = float(np.quantile(test, 1.0 - f, method="higher"))
    return float(np.mean(afinal > thr)), float(np.mean(test > thr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    split_rows = []
    for sdir in sorted(root.glob("test_*")):
        res = {}
        for p in sdir.glob(f"*/*/seed{a.seed}/RESULT.json"):
            r = json.loads(p.read_text())
            if r["arm"] in ARMS:
                res[(r["arm"], r["detector"])] = (r, dict(np.load(p.parent / "scores.npz")))
        for d in ("random_forest", "xgboost"):
            if not all((arm, d) in res for arm in ARMS):
                continue
            f_s = float(np.mean([res[(arm, d)][0]["test_normal_fpr"] for arm in ARMS]))
            for arm in ARMS:
                r, sc = res[(arm, d)]
                t_m, f_m = tpr_at_fpr(sc["test"], sc["afinal"], f_s)
                t_1, _ = tpr_at_fpr(sc["test"], sc["afinal"], 0.01)
                split_rows.append(dict(split=r["split"], detector=d, arm=arm, common_fpr=f_s,
                                       tpr_cal=r["A_final_tpr"], fpr_cal=r["test_normal_fpr"],
                                       tpr_at_common_fpr=t_m, fpr_at_common_realised=f_m,
                                       tpr_at_test1=t_1))
    out = []
    for d in ("random_forest", "xgboost"):
        for m in ("tpr_cal", "fpr_cal", "tpr_at_common_fpr", "tpr_at_test1"):
            mac = {arm: S.participant_macro([r for r in split_rows if r["detector"] == d and r["arm"] == arm], m)
                   for arm in ARMS}
            ps = sorted(mac["RR"])
            parent = {p: .5 * (mac["GG"][p] + mac["RG"][p]) - .5 * (mac["GR"][p] + mac["RR"][p]) for p in ps}
            window = {p: .5 * (mac["GG"][p] + mac["GR"][p]) - .5 * (mac["RG"][p] + mac["RR"][p]) for p in ps}
            for name, diff in (("parent_main", parent), ("window_main", window)):
                rec = S.paired_contrast(diff, {p: 0.0 for p in ps}, seed=13579, scale=100.0)
                out.append(dict(detector=d, metric=m, contrast=name,
                                **{arm: 100 * float(np.mean(list(mac[arm].values()))) for arm in ARMS},
                                mean_pp=rec["mean_delta"], ci95_low=rec["ci95_low"], ci95_high=rec["ci95_high"],
                                wins=rec["wins"], losses=rec["losses"], p_signflip=rec["p_signflip"]))
    pre = Path(a.out_prefix)
    for name, data in (("SPLITS", split_rows), ("SUMMARY", out)):
        with open(f"{pre}_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    for r in out:
        print(r["detector"][:3], f"{r['metric']:<18}", r["contrast"], " ".join(f"{arm}={r[arm]:.2f}" for arm in ARMS),
              f"Δ={r['mean_pp']:+.2f} [{r['ci95_low']:+.2f},{r['ci95_high']:+.2f}] W{r['wins']}/L{r['losses']} p={r['p_signflip']:.4f}")


if __name__ == "__main__":
    main()
