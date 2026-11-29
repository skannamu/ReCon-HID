#!/usr/bin/env python3
"""R-optional bank report on A_final (exploratory, like Phase B): B7 W*, B4 uniform-window,
B5 coverage, C2 RF-source and B9 budget banks versus the B_MAIN reference banks.
Metrics per (split, bank, target) from scores.npz: standardised pAUC<=5% / <=1%, AUROC,
calibrated TPR at the Calibration 1% threshold and its Test FPR. Unit = Test participant
(mean over 9 splits); exact two-sided sign-flip, Holm within family."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code/analysis")
import stats as S  # noqa: E402

O = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
REF = {"RR": "rq2__random_iterative", "GR": "ablation__guided_window_random_parent",
       "RG": "ablation__random_window_guided_parent", "GG": "rq2__recon_hid", "SMIX": "rq2__static_mixed",
       "STAT960": "spec__STAT960"}
TARGETS = ["random_forest", "xgboost", "mlp"]
FAMILIES = {
    "B7_window_reselection": {"WSTAR_G_vs_GG": {"WSTAR_G": 1, "GG": -1}, "WSTAR_R_vs_GR": {"WSTAR_R": 1, "GR": -1}},
    "B4_no_window_selection": {"ALLWIN_G_vs_GG": {"ALLWIN_G": 1, "GG": -1}, "ALLWIN_R_vs_GR": {"ALLWIN_R": 1, "GR": -1},
                               "WSTAR_G_vs_ALLWIN_G": {"WSTAR_G": 1, "ALLWIN_G": -1}},
    "B5_coverage": {"B5_vs_RR": {"B5_COVER": 1, "RR": -1}, "GG_vs_B5": {"GG": 1, "B5_COVER": -1},
                    "RG_vs_B5": {"RG": 1, "B5_COVER": -1}},
    "C2_rf_source": {"C2G_vs_C2R": {"C2_RF_G": 1, "C2_RF_R": -1}, "C2G_vs_GG": {"C2_RF_G": 1, "GG": -1},
                     "C2R_vs_RR": {"C2_RF_R": 1, "RR": -1}},
}
METRICS = ["pauc5", "pauc1", "auroc", "tpr1", "fpr1"]


def metrics(z):
    neg, pos = z["test"], z["afinal"]
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    s = np.r_[neg, pos]
    thr = dict(zip([round(float(x), 4) for x in z["target_fprs"]], z["thresholds"]))[0.01]
    return dict(pauc5=roc_auc_score(y, s, max_fpr=0.05), pauc1=roc_auc_score(y, s, max_fpr=0.01),
                auroc=roc_auc_score(y, s), tpr1=float(np.mean(pos > thr)), fpr1=float(np.mean(neg > thr)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ropt", default=str(O / "R_OPT_MAIN"))
    ap.add_argument("--b9", default=str(O / "B9_BUDGET"))
    ap.add_argument("--out", default=str(O / "R_OPT_REPORT"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    splits = sorted(p.name for p in (O / "B_MAIN").glob("test_*__cal_*"))
    for sp in splits:
        test = sp.removeprefix("test_").split("__cal_")[0]
        for arm, bdir in REF.items():
            for t in TARGETS:
                z = np.load(O / "B_MAIN" / sp / bdir / t / "seed20261107/scores.npz")
                rows.append(dict(split=sp, test=test, arm=arm, target=t, **metrics(z)))
        for root in (Path(a.ropt), Path(a.b9)):
            if not (root / sp).is_dir():
                continue
            for bd in sorted((root / sp).glob("spec__*")):
                for t in TARGETS:
                    f = bd / t / "seed20261107/scores.npz"
                    if f.is_file():
                        rows.append(dict(split=sp, test=test, arm=bd.name.removeprefix("spec__"), target=t,
                                         **metrics(np.load(f))))
    with open(out / "ROPT_ROWS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for m in METRICS:
            acc[(r["arm"], r["target"], m)][r["test"]].append(r[m])
    macro = {k: {p: float(np.mean(v)) for p, v in d.items() if len(v) == 9} for k, d in acc.items()}
    arms = sorted({r["arm"] for r in rows})
    tab = []
    for arm in arms:
        for t in TARGETS + ["rf+xgb"]:
            tg = ("random_forest", "xgboost") if t == "rf+xgb" else (t,)
            r = dict(arm=arm, target=t)
            for m in METRICS:
                ds = [macro.get((arm, x, m)) for x in tg]
                if all(ds) and all(len(d) == 10 for d in ds):
                    r[m] = 100 * float(np.mean([np.mean(list(d.values())) for d in ds]))
            tab.append(r)
    with open(out / "ROPT_ARMS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "target"] + METRICS)
        w.writeheader()
        w.writerows(tab)
    con = []
    for fam, cs in FAMILIES.items():
        for t in ("rf+xgb", "random_forest", "xgboost", "mlp"):
            tg = ("random_forest", "xgboost") if t == "rf+xgb" else (t,)
            for m in ("pauc5", "tpr1"):
                res = {}
                for name, wts in cs.items():
                    per = {}
                    ok = True
                    for arm, wt in wts.items():
                        for x in tg:
                            d = macro.get((arm, x, m))
                            if not d or len(d) != 10:
                                ok = False
                                break
                            for p, v in d.items():
                                per[p] = per.get(p, 0.0) + wt * v / len(tg)
                    if ok:
                        res[name] = S.paired_contrast(per, {p: 0.0 for p in per}, seed=20261130)
                adj = S.holm({k: v["p_signflip"] for k, v in res.items()}) if res else {}
                for k, v in res.items():
                    con.append(dict(family=fam, contrast=k, target=t, metric=m, mean_delta_pp=v["mean_delta"],
                                    ci95_low=v["ci95_low"], ci95_high=v["ci95_high"], wins=v["wins"],
                                    losses=v["losses"], p=v["p_signflip"], p_holm=adj[k]))
    if con:
        with open(out / "ROPT_CONTRASTS.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(con[0]))
            w.writeheader()
            w.writerows(con)
    # B9 budget curve table (rf+xgb and mlp)
    b9 = []
    for base in ("RR", "GR", "RG", "GG", "SMIX"):
        for k, name in ((192, f"{base}_B192"), (384, f"{base}_B384"), (576, f"{base}_B576"), (768, f"{base}_B768"),
                        (960, base)):
            for t in ("rf+xgb", "mlp"):
                r = next((x for x in tab if x["arm"] == name and x["target"] == t), None)
                if r and "pauc5" in r:
                    b9.append(dict(arm=base, budget=k, target=t, pauc5=r["pauc5"], tpr1=r.get("tpr1"), fpr1=r.get("fpr1")))
    if b9:
        with open(out / "B9_CURVE.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(b9[0]))
            w.writeheader()
            w.writerows(b9)
    print(json.dumps(dict(rows=len(rows), arms=arms)))


if __name__ == "__main__":
    main()
