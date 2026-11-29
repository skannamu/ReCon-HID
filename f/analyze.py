#!/usr/bin/env python3
"""Phase F report: physical HID sessions x 90 splits x arms x targets (+ source LSTM D5).

Per split and model: window detection rate of each physical session at the calibrated 1%
(and 5%) threshold, session-any and majority detection, next to the split's Test-normal FPR
and the content-matched ("plain": no modifier/correction/repeat) Test-normal FPR.
Unit = Test participant (mean over its 9 splits). Human-timing replay rows are split by the
donor's role in the split: train (replayed timing was in the training normal data), cal,
test (= indistinguishability floor, reported as such).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "analysis"))
import stats as S  # noqa: E402

ARM = {"rq2__random_iterative": "RR", "ablation__guided_window_random_parent": "GR",
       "ablation__random_window_guided_parent": "RG", "rq2__recon_hid": "GG", "rq2__static_mixed": "SMIX",
       "stage2__cge": "STAT2448", "spec__STAT960": "STAT960", "spec__H_GG": "H_GG", "spec__H_RR": "H_RR",
       "spec__H_RG": "H_RG", "spec__H_GR": "H_GR", "spec__H_SMIX": "H_SMIX"}
DONOR = {"P3_HUMAN_TIMING_REPLAY_01": "p004", "P3_HUMAN_TIMING_REPLAY_02": "p005", "P3_HUMAN_TIMING_REPLAY_03": "p006",
         "P3_HUMAN_TIMING_REPLAY_04": "p011", "P3_HUMAN_TIMING_REPLAY_05": "p012", "P3_HUMAN_TIMING_REPLAY_07": "p014",
         "P3_HUMAN_TIMING_REPLAY_08": "p015", "P3_HUMAN_TIMING_REPLAY_09": "p005", "P3_HUMAN_TIMING_REPLAY_10": "p004"}
CONTRASTS = {"parent_main": {"RG": .5, "GG": .5, "RR": -.5, "GR": -.5}, "GG_vs_RR": {"GG": 1, "RR": -1},
             "GG_vs_STAT960": {"GG": 1, "STAT960": -1}, "H_GG_vs_STAT960": {"H_GG": 1, "STAT960": -1},
             "GG_vs_SMIX": {"GG": 1, "SMIX": -1}}


def group_of(code, profile, split_rec):
    if profile != "HUMAN_TIMING_REPLAY":
        return profile
    d = DONOR[code]
    role = "test" if d == split_rec["test"] else "cal" if d == split_rec["cal"] else "train"
    return f"REPLAY_donor_{role}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--lstm", default="")
    a = ap.parse_args()
    root = Path(a.root)
    rows = []
    for rp in sorted(root.glob("test_*/RECEIPT.json")):
        rec = json.loads(rp.read_text())
        z = np.load(rp.parent / "phys_scores.npz")
        sess = z["session"]
        meta = {r["bank"] + "__" + r["target"]: r for r in rec["rows"]}
        for key, m in meta.items():
            sc = z[key]
            b, t = key.rsplit("__", 1)
            for sid, (code, prof) in rec["sessions"].items():
                s = sc[sess == sid]
                for f in (1, 5):
                    det = s > m[f"thr_{f}"]
                    rows.append(dict(split=rec["split"], test=rec["test"], arm=ARM[b], target=t, threshold_pct=f,
                                     session=code, group=group_of(code, prof, rec),
                                     window_detection=float(det.mean()), session_any=float(det.any()),
                                     session_majority=float(det.mean() >= 0.5),
                                     test_fpr=m[f"test_fpr_{f}"], plain_test_fpr=m[f"plain_test_fpr_{f}"]))
    if a.lstm:
        for rp in sorted(Path(a.lstm).glob("test_*/RECEIPT.json")):
            rec = json.loads(rp.read_text())
            idx = np.load(rp.parent / "private/index.npz")
            split = rec["split"]
            test = split.removeprefix("test_").split("__cal_")[0]
            cal = split.split("__cal_")[1]
            fr = json.loads((root / split / "RECEIPT.json").read_text())
            for r in rec["rows"]:
                z = np.load(rp.parent / f"lstm_{r['arm']}.npz")
                thr = float(z["threshold"][0])
                tf = float(np.mean(z["test"] > thr))
                for sid, (code, prof) in fr["sessions"].items():
                    s = z["PHYS"][idx["PHYS_session"] == sid]
                    det = s > thr
                    rows.append(dict(split=split, test=test, arm=r["arm"], target="lstm_d5", threshold_pct=1,
                                     session=code, group=group_of(code, prof, dict(test=test, cal=cal)),
                                     window_detection=float(det.mean()), session_any=float(det.any()),
                                     session_majority=float(det.mean() >= 0.5), test_fpr=tf, plain_test_fpr=None))
    with open(root / "F_ROWS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # participant macro by (group, arm, target, threshold)
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        k = (r["group"], r["arm"], r["target"], r["threshold_pct"])
        for m in ("window_detection", "session_any", "session_majority", "test_fpr", "plain_test_fpr"):
            if r[m] is not None:
                acc[k + (m,)][r["test"]].append(float(r[m]))
        acc[k + ("excess_over_test_fpr",)][r["test"]].append(r["window_detection"] - r["test_fpr"])
        acc[k + ("detect_gt_test_fpr",)][r["test"]].append(float(r["window_detection"] > r["test_fpr"]))
    macro = {k: {p: float(np.mean(v)) for p, v in d.items()} for k, d in acc.items()}
    out = []
    for k, d in sorted(macro.items()):
        out.append(dict(group=k[0], arm=k[1], target=k[2], threshold_pct=k[3], metric=k[4], n_participants=len(d),
                        mean=float(np.mean(list(d.values())))))
    with open(root / "F_REPORT_ARMS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    con = []
    groups = sorted({r["group"] for r in rows})
    for g in groups:
        for t in ("random_forest", "xgboost", "mlp", "lstm_d5"):
            res = {}
            for name, wts in CONTRASTS.items():
                ms = [macro.get((g, arm, t, 1, "window_detection")) for arm in wts]
                if not all(ms) or len({tuple(sorted(x)) for x in ms}) != 1 or len(ms[0]) < 2:
                    continue
                per = {p: sum(wt * macro[(g, arm, t, 1, "window_detection")][p] for arm, wt in wts.items())
                       for p in ms[0]}
                res[name] = S.paired_contrast(per, {p: 0.0 for p in per}, seed=20261130)
            adj = S.holm({k: v["p_signflip"] for k, v in res.items()}) if res else {}
            for k, v in res.items():
                con.append(dict(group=g, target=t, contrast=k, mean_delta_pp=v["mean_delta"], ci95_low=v["ci95_low"],
                                ci95_high=v["ci95_high"], wins=v["wins"], losses=v["losses"], p=v["p_signflip"],
                                p_holm=adj[k], n=v["n_participants"]))
    if con:
        with open(root / "F_REPORT_CONTRASTS.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(con[0]))
            w.writeheader()
            w.writerows(con)
    print(json.dumps(dict(rows=len(rows), groups=groups)))


if __name__ == "__main__":
    main()
