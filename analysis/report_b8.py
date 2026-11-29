#!/usr/bin/env python3
"""B8 report as listed in protocols/B8_PROTOCOL.json (exploratory)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats as S  # noqa: E402

METHODS = ("M0_cal_only", "M1_oof8", "M2_oof8_plus_cal")
ARM_OF_BANK = {"rq2:random_iterative": "RR", "ablation:guided_window_random_parent": "GR",
               "ablation:random_window_guided_parent": "RG", "rq2:recon_hid": "GG", "rq2:static_mixed": "SMIX",
               "stage2:cge": "STAT2448", "spec:STAT960": "STAT960", "spec:H_GG": "H_GG", "spec:H_RR": "H_RR",
               "spec:H_RG": "H_RG", "spec:H_GR": "H_GR", "spec:H_SMIX": "H_SMIX"}
CONTRASTS = {
    "2x2_parent_main": {"GG": .5, "RG": .5, "GR": -.5, "RR": -.5},
    "2x2_window_main": {"GG": .5, "GR": .5, "RG": -.5, "RR": -.5},
    "GG_vs_SMIX": {"GG": 1, "SMIX": -1}, "GG_vs_STAT960": {"GG": 1, "STAT960": -1},
    "GG_vs_STAT2448": {"GG": 1, "STAT2448": -1},
    "H_GG_vs_H_RR": {"H_GG": 1, "H_RR": -1}, "H_parent_main": {"H_GG": .5, "H_RG": .5, "H_GR": -.5, "H_RR": -.5},
    "H_GG_vs_H_SMIX": {"H_GG": 1, "H_SMIX": -1}, "H_GG_vs_STAT960": {"H_GG": 1, "STAT960": -1},
}


def logerr(f, t):
    return abs(math.log10(max(f, 1e-4) / t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args()
    rows = []
    for p in sorted(Path(a.root).glob("test_*/ROWS.csv")):
        with p.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                bid = r["bank_id"]
                key = "spec:" + bid.split(":", 1)[1] if bid.startswith("spec:") else bid
                r["arm"] = ARM_OF_BANK[key]
                rows.append(r)
    splits = sorted({r["split"] for r in rows})
    assert len(splits) == 90, len(splits)
    cell = {(r["split"], r["arm"], r["detector"], r["method"], float(r["target_fpr"])): r for r in rows}
    arms = sorted({r["arm"] for r in rows})
    dets = ("random_forest", "xgboost")
    targets = (0.01, 0.03, 0.05)
    assert len(cell) == 90 * len(arms) * 2 * 3 * 3

    def macro(arm, det, meth, t, field):
        return S.participant_macro([dict(split=s, v=float(cell[(s, arm, det, meth, t)][field])) for s in splits], "v")

    calib = []
    for t in targets:
        for meth in METHODS:
            for det in dets:
                for arm in arms:
                    fp = [float(cell[(s, arm, det, meth, t)]["test_fpr"]) for s in splits]
                    calib.append(dict(target=t, method=meth, detector=det, arm=arm,
                                      test_fpr_macro=100 * st.mean(macro(arm, det, meth, t, "test_fpr").values()),
                                      tpr_macro=100 * st.mean(macro(arm, det, meth, t, "afinal_tpr").values()),
                                      median_split_fpr=100 * st.median(fp),
                                      logerr=st.mean(logerr(x, t) for x in fp),
                                      share_gt5x=sum(x > 5 * t for x in fp) / 90, share_lt_tenth=sum(x < t / 10 for x in fp) / 90))
    # participant-level paired: M1 vs M0 calibration error (mean over arms and detectors)
    paired = []
    for t in targets:
        err = {}
        for meth in METHODS:
            per = defaultdict(list)
            for det in dets:
                for arm in arms:
                    for s in splits:
                        per[s.split("__cal_")[0].removeprefix("test_")].append(
                            logerr(float(cell[(s, arm, det, meth, t)]["test_fpr"]), t))
            err[meth] = {p: st.mean(v) for p, v in per.items()}
        for meth in ("M1_oof8", "M2_oof8_plus_cal"):
            rec = S.paired_contrast(err[meth], err["M0_cal_only"], seed=4242, scale=1.0)
            paired.append(dict(target=t, comparison=f"{meth}_minus_M0_logerr", mean=rec["mean_delta"],
                               ci95_low=rec["ci95_low"], ci95_high=rec["ci95_high"], wins=rec["wins"],
                               losses=rec["losses"], p_signflip=rec["p_signflip"],
                               M0_mean=st.mean(err["M0_cal_only"].values()), meth_mean=st.mean(err[meth].values())))
    con = []
    for t in targets:
        for meth in ("M0_cal_only", "M1_oof8"):
            for det in dets:
                for name, w in CONTRASTS.items():
                    for field in ("afinal_tpr", "test_fpr"):
                        mm = {arm: macro(arm, det, meth, t, field) for arm in w}
                        ps = sorted(next(iter(mm.values())))
                        d = {p: sum(wt * mm[arm][p] for arm, wt in w.items()) for p in ps}
                        rec = S.paired_contrast(d, {p: 0.0 for p in ps}, seed=777, scale=100.0)
                        con.append(dict(target=t, method=meth, detector=det, contrast=name, field=field,
                                        mean_pp=rec["mean_delta"], ci95_low=rec["ci95_low"], ci95_high=rec["ci95_high"],
                                        wins=rec["wins"], losses=rec["losses"], p_signflip=rec["p_signflip"]))
    pre = Path(a.out_prefix)
    for nm, data in (("CALIBRATION", calib), ("PAIRED_CALIB", paired), ("CONTRASTS", con)):
        with open(f"{pre}_{nm}.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
    Path(f"{pre}_META.json").write_text(json.dumps(dict(protocol="protocols/B8_PROTOCOL.json", splits=90, arms=arms,
                                                        analysis_type="post_hoc_exploratory"), indent=2) + "\n")
    print("rows", len(rows), "calib", len(calib), "paired", len(paired), "contrasts", len(con))


if __name__ == "__main__":
    main()
