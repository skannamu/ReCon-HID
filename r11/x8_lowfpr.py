#!/usr/bin/env python3
"""X8 (iii) (2026-12-02, post hoc, descriptive; pre-registered in working/LOG.md): detection at a stricter
Calibration 0.1% threshold (quantile_threshold of the stored Calibration-normal scores, target 0.001) for the
A_conf2 tool stratum NT (session: any window above threshold) and the physical fixed-timing Pico profile
(window detection), with the actual Test-normal window FPR at that threshold. Stored scores only."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code")
from src.training_v9.scoring import quantile_threshold  # noqa: E402

O = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
BANKS = {"RR": ("B_MAIN", "rq2__random_iterative"), "GG": ("B_MAIN", "rq2__recon_hid"), "STAT960": ("B_MAIN", "spec__STAT960"),
         "H_GG": ("B_MAIN", "spec__H_GG"), "V2_G": ("R6_MAIN/runner", "spec__V2_rf_ext_G"), "H_V2": ("R6_MAIN/runner", "spec__H_V2")}
T = ["random_forest", "xgboost", "mlp"]
splits = sorted(p.name for p in (O / "R7_CONF2").glob("test_*"))
assert len(splits) == 90
acc = {}
for s in splits:
    idx = np.load(O / "R7_CONF2" / s / "private/index.npz", allow_pickle=True)
    nts = idx["NT_session"]
    ph = np.load(O / "F_PHYS" / s / "phys_scores.npz", allow_pickle=True)
    ph2 = np.load(O / "R8_FPHYS" / s / "phys_scores.npz", allow_pickle=True)
    rec1 = json.loads((O / "F_PHYS" / s / "RECEIPT.json").read_text())
    rec2 = json.loads((O / "R8_FPHYS" / s / "RECEIPT.json").read_text())
    for arm, (root, b) in BANKS.items():
        for t in T:
            sv = np.load(O / root / s / b / t / "seed20261107/scores.npz")
            for f in (0.01, 0.001):
                thr = float(quantile_threshold(sv["cal"], target_fpr=f))
                sc = np.load(O / "R7_CONF2" / s / root.replace("/", "_") / b / t / "scores_conf2.npz")["NT"]
                det = np.mean([(sc[nts == u] > thr).any() for u in np.unique(nts)])
                P, rc = (ph, rec1) if root == "B_MAIN" else (ph2, rec2)
                pv, sess = P[f"{b}__{t}"], P["session"]
                fixed = np.array([rc["sessions"][str(x)][1] == "FIXED" for x in sess])
                acc.setdefault((arm, t, f), []).append((s[5:9], float(det), float((pv[fixed] > thr).mean()) if fixed.any() else np.nan,
                                                        float((sv["test"] > thr).mean())))
res = {}
for (arm, t, f), v in sorted(acc.items()):
    by = {}
    for p, d, w, fp in v:
        by.setdefault(p, []).append((d, w, fp))
    m = np.array([np.nanmean(np.array(x), axis=0) for x in by.values()])  # participant means
    res[f"{arm}|{t}|{f}"] = dict(nt_session_det=float(m[:, 0].mean() * 100), pico_fixed_window_det=float(np.nanmean(m[:, 1]) * 100),
                                 test_window_fpr=float(m[:, 2].mean() * 100))
json.dump(res, open(O / "R11_X8/X8_LOWFPR.json", "w"), indent=1)
for k, v in res.items():
    print(k, {a: round(b, 1) for a, b in v.items()})
