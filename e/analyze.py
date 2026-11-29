#!/usr/bin/env python3
"""Phase E / E2 report (E_PROTOCOL_V1): participant-macro arm table and contrast families.

Rows: <root>/test_*/E_ROWS.csv (E1 variants) or E2_ROWS.csv (E2). Unit = Test participant
(mean over its splits). Contrasts: exact two-sided sign-flip, Holm within family; descriptive.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "analysis"))
import stats as S  # noqa: E402

METRICS = ["session_full_evasion", "session_majority_evasion", "window_tpr", "mean_score", "keys_per_s_median",
           "keys_per_s_max_evading", "first_evasion_found", "first_evasion_query_found"]
ROBUST = {"GG_vs_RR": {"GG": 1, "RR": -1}, "parent_main": {"RG": .5, "GG": .5, "RR": -.5, "GR": -.5},
          "GG_vs_SMIX": {"GG": 1, "SMIX": -1}, "GG_vs_STAT960": {"GG": 1, "STAT960": -1},
          "H_GG_vs_STAT960": {"H_GG": 1, "STAT960": -1}, "H_GG_vs_H_RR": {"H_GG": 1, "H_RR": -1}}
ARMS = ["RR", "GR", "RG", "GG", "SMIX", "STAT2448", "STAT960", "H_GG", "H_RR", "H_RG", "H_GR", "H_SMIX"]


def fnum(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--rows", default="E_ROWS.csv")
    ap.add_argument("--adaptive", default="recon_adaptive")
    a = ap.parse_args()
    root = Path(a.root)
    rows = []
    for p in sorted(root.glob(f"test_*/{a.rows}")):
        if (p.parent / "DONE").is_file():
            rows += list(csv.DictReader(open(p)))
    for r in rows:
        r["test"] = r["split"].removeprefix("test_").split("__cal_")[0]
        q = fnum(r.get("first_evasion_query"))
        r["first_evasion_found"] = 0.0 if q is None else 1.0
        r["first_evasion_query_found"] = q
    splits = sorted({r["split"] for r in rows})
    # participant macro per (method, arm, target, metric)
    acc = defaultdict(list)
    for r in rows:
        for m in METRICS:
            v = fnum(r.get(m)) if m != "first_evasion_query_found" else r[m]
            if v is not None:
                acc[(r["method"], r["arm"], r["target"], m, r["test"])].append(v)
    macro = defaultdict(dict)
    for (meth, arm, tgt, m, t), v in acc.items():
        macro[(meth, arm, tgt, m)][t] = float(np.mean(v))
    arm_rows = []
    for (meth, arm, tgt, m), d in sorted(macro.items()):
        arm_rows.append(dict(method=meth, arm=arm, target=tgt, metric=m, n_participants=len(d),
                             mean=float(np.mean(list(d.values())))))
    with open(root / "E_REPORT_ARMS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arm_rows[0]))
        w.writeheader()
        w.writerows(arm_rows)
    con = []
    targets = sorted({r["target"] for r in rows})
    for tgt in targets:
        for m in ("session_full_evasion", "window_tpr"):
            # adaptivity gain per arm
            res = {}
            for arm in ARMS:
                x, y = macro.get((a.adaptive, arm, tgt, m)), macro.get(("random_parent_search", arm, tgt, m))
                if x and y and sorted(x) == sorted(y) and len(x) >= 2:
                    res[arm] = S.paired_contrast(x, y, seed=20261130)
            adj = S.holm({k: v["p_signflip"] for k, v in res.items()}) if res else {}
            for k, v in res.items():
                con.append(dict(family="adaptivity_gain", contrast=f"{k}:adaptive-random", target=tgt, metric=m,
                                mean_delta_pp=v["mean_delta"], ci95_low=v["ci95_low"], ci95_high=v["ci95_high"],
                                wins=v["wins"], losses=v["losses"], p=v["p_signflip"], p_holm=adj[k]))
            for meth in (a.adaptive, "random_parent_search"):
                res = {}
                for name, wts in ROBUST.items():
                    ms = [macro.get((meth, arm, tgt, m)) for arm in wts]
                    if not all(ms) or len({tuple(sorted(x)) for x in ms}) != 1 or len(ms[0]) < 2:
                        continue
                    per = {p: sum(wt * macro[(meth, arm, tgt, m)][p] for arm, wt in wts.items()) for p in ms[0]}
                    res[name] = S.paired_contrast(per, {p: 0.0 for p in per}, seed=20261130)
                adj = S.holm({k: v["p_signflip"] for k, v in res.items()}) if res else {}
                for k, v in res.items():
                    con.append(dict(family=f"arm_robustness[{meth}]", contrast=k, target=tgt, metric=m,
                                    mean_delta_pp=v["mean_delta"], ci95_low=v["ci95_low"], ci95_high=v["ci95_high"],
                                    wins=v["wins"], losses=v["losses"], p=v["p_signflip"], p_holm=adj[k]))
    if con:
        with open(root / "E_REPORT_CONTRASTS.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(con[0]))
            w.writeheader()
            w.writerows(con)
    meta = dict(splits=len(splits), rows=len(rows), participants=sorted({r["test"] for r in rows}),
                methods=sorted({r["method"] for r in rows}), targets=targets)
    (root / "E_REPORT_META.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
