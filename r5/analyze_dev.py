#!/usr/bin/env python3
"""Phase R dev analysis (R5 pilot selection rule of protocols/R0_DESIGN_V1.json, and R6 dev tables).

Metrics per split x arm x target (participant = Test participant): McClish pAUC(FPR<=5%) of each dev
stratum (A_final from the runner's scores.npz; X1, X2, N, R from scores_dev.npz or, for v1 arms,
D3_CONF scores_conf.npz) against the split's Test-normal windows; Test-normal FPR at the Calibration
1% threshold; SBU user-macro FPR at that threshold. Participant macro = mean over the participant's
splits. Selection (pilot): score = min over strata {A_final, X1, X2, N} of the 3-target mean pAUC5 of
the guided arm; guard = 3-target mean Test FPR <= GG + 1.0 pp; tie within 0.25 pp -> higher mean."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

O = R.V2_OUT_ROOT
TARGETS = ["random_forest", "xgboost", "mlp"]
V1 = {"GG": "rq2__recon_hid", "RR": "rq2__random_iterative", "SMIX": "rq2__static_mixed", "STAT960": "spec__STAT960",
      "H_GG": "spec__H_GG", "H_RR": "spec__H_RR"}
STRATA = ["A_final", "X1", "X2", "N", "R"]


def pauc(neg, pos):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    return float(roc_auc_score(y, np.r_[neg, pos], max_fpr=0.05))


def one(split, arm, tgt, sc_npz, dev_npz, sbu_part):
    z = np.load(sc_npz)
    d = np.load(dev_npz)
    neg = z["test"]
    thr = dict(zip([round(float(x), 4) for x in z["target_fprs"]], z["thresholds"]))[0.01]
    r = dict(split=split, test=split.removeprefix("test_").split("__cal_")[0], arm=arm, target=tgt,
             pauc_A_final=pauc(neg, z["afinal"]), fpr_test=float(np.mean(neg > thr)))
    for s in ("X1", "X2", "N", "R"):
        r[f"pauc_{s}"] = pauc(neg, d[s])
        r[f"tpr_{s}"] = float(np.mean(d[s] > thr))
    if "SBU" in d.files and sbu_part is not None:
        fl = d["SBU"] > thr
        r["fpr_sbu"] = float(np.mean([fl[sbu_part == p].mean() for p in np.unique(sbu_part)]))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True, help="label=models_root:dev_root:bank_dir")
    ap.add_argument("--splits", default=str(CODE_ROOT / "protocols/E_DESIGNATED_SPLITS.txt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", nargs="*", default=[], help="guided-arm labels competing in the pilot rule")
    a = ap.parse_args()
    splits = [s.strip() for s in Path(a.splits).read_text().split() if s.strip()]
    arms = {}
    for spec in a.arms:
        lab, rest = spec.split("=", 1)
        mr, dr, bd = rest.split(":")
        arms[lab] = (Path(mr), Path(dr), bd)
    for lab, bd in V1.items():
        arms.setdefault(lab, (O / "B_MAIN", O / "D3_CONF", bd))
    rows = []
    for sp in splits:
        sbu_part = None
        for lab, (mr, dr, bd) in arms.items():
            for t in TARGETS:
                dev = dr / sp / bd / t / ("scores_conf.npz" if dr.name == "D3_CONF" else "scores_dev.npz")
                if dr.name == "D3_CONF":
                    sp_idx = np.load(O / "D3_CONF" / sp / "private/index.npz")
                    sbu_part = sp_idx["SBU_participant"]
                else:
                    sbu_part = np.load(dr / sp / "sbu_participant.npy") if (dr / sp / "sbu_participant.npy").exists() else None
                rows.append(one(sp, lab, t, mr / sp / bd / t / "seed20261107/scores.npz", dev, sbu_part))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "DEV_ROWS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    metrics = [k for k in rows[0] if k.startswith(("pauc_", "fpr_", "tpr_"))]
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for m in metrics:
            if m in r:
                acc[(r["arm"], r["target"], m)][r["test"]].append(r[m])
    macro = {k: float(np.mean([np.mean(v) for v in d.values()])) for k, d in acc.items()}
    tab = []
    for lab in arms:
        for t in TARGETS + ["mean3"]:
            r = dict(arm=lab, target=t)
            for m in metrics:
                vals = [macro.get((lab, x, m)) for x in (TARGETS if t == "mean3" else [t])]
                if all(v is not None for v in vals):
                    r[m] = 100 * float(np.mean(vals))
            tab.append(r)
    with open(out / "DEV_ARMS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "target"] + metrics)
        w.writeheader()
        w.writerows(tab)
    res = {}
    if a.select:
        m3 = {r["arm"]: r for r in tab if r["target"] == "mean3"}
        gg_fpr = m3["GG"]["fpr_test"]
        for lab in a.select:
            r = m3[lab]
            vals = [r[f"pauc_{s}"] for s in ("A_final", "X1", "X2", "N")]
            res[lab] = dict(score_min=min(vals), score_mean=float(np.mean(vals)), fpr_test=r["fpr_test"],
                            guard_pass=bool(r["fpr_test"] <= gg_fpr + 1.0))
        cand = [l for l in a.select if res[l]["guard_pass"]] or [min(a.select, key=lambda l: res[l]["fpr_test"])]
        best = max(cand, key=lambda l: res[l]["score_min"])
        ties = [l for l in cand if res[best]["score_min"] - res[l]["score_min"] <= 0.25]
        chosen = max(ties, key=lambda l: res[l]["score_mean"])
        res = dict(candidates=res, gg_fpr_test=gg_fpr, chosen=chosen, rule="R0_DESIGN_V1 pilot")
        R.atomic_json(out / "PILOT_SELECTION.json", res)
    print(json.dumps(res if res else dict(rows=len(rows))))


if __name__ == "__main__":
    main()
