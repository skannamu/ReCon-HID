#!/usr/bin/env python3
"""E4 analysis (pre-registered contrasts, descriptive): participant macro over 9 splits x 2 attacker seeds.
Outputs E4_ARMS.csv, E4_CONTRASTS.csv, E4_SUMMARY.json in the E4 output root."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "analysis"))
import stats as S  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130/R10_E4")
TG = ["random_forest", "xgboost", "mlp"]
ARMS = ["RR", "GG", "SMIX", "STAT960", "H_GG", "V2_G", "V2_R", "SMIX_V2", "H_V2"]
CONTRASTS = [("GG", "RR"), ("GG", "SMIX"), ("GG", "STAT960"), ("V2_G", "V2_R"), ("V2_G", "SMIX_V2"),
             ("H_V2", "STAT960"), ("H_GG", "STAT960")]
METRICS = ["full_evasion_m0", "full_evasion_fpr2"]


def main():
    rows = []
    splits = sorted(p.parent.name for p in ROOT.glob("test_*/DONE"))
    assert len(splits) == 90, len(splits)
    for s in splits:
        rows += list(csv.DictReader(open(ROOT / s / "E4_ROWS.csv")))
    part = lambda s: s.removeprefix("test_").split("__cal_")[0]  # noqa: E731
    acc = defaultdict(list)
    for r in rows:
        if r["arm"] in ARMS:
            for m in METRICS + ["keys_per_s_median", "first_evasion_query", "mu_delay", "mu_jitter", "mu_hold", "mu_hold_jitter"]:
                v = r.get(m, "")
                if v not in ("", None):
                    acc[(r["mode"], r["arm"], r["target"], m, part(r["split"]))].append(float(v) if v != "None" else np.nan)
                    if m in METRICS:
                        acc[(r["mode"], r["arm"], "mean3", m, part(r["split"]))].append(float(v))
                        acc[(r["mode"], r["arm"], f"seed{r['seed']}", m, part(r["split"]))].append(float(v))
    pm = defaultdict(dict)
    for (mode, arm, t, m, p), v in acc.items():
        pm[(mode, arm, t, m)][p] = float(np.nanmean(v)) if m != "first_evasion_query" else float(np.nanmedian(v))
    arms_out = []
    for (mode, arm, t, m), d in sorted(pm.items()):
        x = np.array(list(d.values()))
        scale = 100 if m in METRICS else 1
        arms_out.append(dict(mode=mode, arm=arm, target=t, metric=m, value=float(np.nanmean(x)) * scale,
                             pmin=float(np.nanmin(x)) * scale, pmax=float(np.nanmax(x)) * scale, n=len(x)))
    con = []
    for mode in ("score", "zero_query", "round0"):
        for a, b in CONTRASTS:
            for t in TG + ["mean3"]:
                for m in METRICS:
                    da, db = pm[(mode, a, t, m)], pm[(mode, b, t, m)]
                    d = np.array([100 * (da[p] - db[p]) for p in sorted(da)])
                    lo, hi = S.bootstrap_ci(d, seed=20261231)
                    con.append(dict(mode=mode, contrast=f"{a}-{b}", target=t, metric=m, mean_pp=float(d.mean()), lo=lo, hi=hi,
                                    less=int((d < 0).sum()), more=int((d > 0).sum()), p_two=float(S.signflip_exact(d, "two-sided"))))
    for name, data in (("E4_ARMS.csv", arms_out), ("E4_CONTRASTS.csv", con)):
        with open(ROOT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    sur = [float(r["full_evasion_m0"]) for r in rows if r["arm"] == "SURROGATE"]
    (ROOT / "E4_SUMMARY.json").write_text(json.dumps(dict(splits=len(splits), rows=len(rows),
                                                          surrogate_self_evasion_pct=100 * float(np.mean(sur))), indent=1))
    print("E4_ANALYZED", len(splits), len(rows))


if __name__ == "__main__":
    main()
