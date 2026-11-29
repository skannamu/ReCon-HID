#!/usr/bin/env python3
"""Participant-macro 2x2 tables and paired contrasts from runner output (A2/A3/A5).

Reads <root>/test_*/RESULTS.csv (+ optional METRICS_A3.csv), keeps one model seed
(or averages a list of seeds within split first), aggregates to the 10 Test
participants (mean over 9 calibration assignments) and reports, per detector:
  * arm means for every metric
  * parent / window / interaction contrasts and GG-RR (exact sign-flip, Holm over
    the two main effects per detector x metric, participant bootstrap CI)
Exploratory: the A_final population was inspected before these arms were defined.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats as S  # noqa: E402

ARMS = ("RR", "GR", "RG", "GG")
CONTRASTS = {
    "parent_main": {"GG": .5, "RG": .5, "GR": -.5, "RR": -.5},
    "window_main": {"GG": .5, "GR": .5, "RG": -.5, "RR": -.5},
    "interaction": {"GG": 1., "GR": -1., "RG": -1., "RR": 1.},
    "GG_minus_RR": {"GG": 1., "RR": -1.},
}
DEFAULT_METRICS = ["A_final_tpr", "test_normal_fpr", "A_final_tpr_at3", "test_normal_fpr_at3",
                   "A_final_tpr_at5", "test_normal_fpr_at5", "A_final_session_any_rate",
                   "auroc", "pauc_std_le1", "pauc_std_le5", "oracle_tpr_at_test1",
                   "delay_keys_median", "kofn_2of3_test_window_alarm_rate", "kofn_2of3_afinal_session_rate"]


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[20261107])
    ap.add_argument("--extra-roots", nargs="*", default=[], help="more roots with other seeds")
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args()

    rows = []
    for root in [a.root, *a.extra_roots]:
        root = Path(root)
        met = {}
        mp = root / "METRICS_A3.csv"
        if mp.is_file():
            for r in read(mp):
                met[(r["split"], r["bank_id"], r["detector"], r["model_seed"])] = r
        for p in sorted(root.glob("test_*/RESULTS.csv")):
            for r in read(p):
                if int(r["model_seed"]) not in a.seeds or r["arm"] not in ARMS:
                    continue
                m = met.get((r["split"], r["bank_id"], r["detector"], r["model_seed"]), {})
                rows.append({**r, **{k: v for k, v in m.items() if k not in r}})
    # average over seeds within (split, arm, detector)
    cell = defaultdict(list)
    for r in rows:
        cell[(r["split"], r["arm"], r["detector"])].append(r)
    nseed = {len(v) for v in cell.values()}
    assert nseed == {len(a.seeds)}, f"seed coverage {nseed}"
    metrics = [m for m in a.metrics if all(m in r for r in rows)]
    split_rows = []
    for (s, arm, d), rr in cell.items():
        split_rows.append(dict(split=s, arm=arm, detector=d,
                               **{m: statistics.mean(float(x[m]) for x in rr) for m in metrics}))
    out_arms, out_con = [], []
    for d in sorted({r["detector"] for r in split_rows}):
        macro = {arm: {m: S.participant_macro([r for r in split_rows if r["detector"] == d and r["arm"] == arm], m)
                       for m in metrics} for arm in ARMS}
        for arm in ARMS:
            out_arms.append(dict(detector=d, arm=arm, n_participants=len(macro[arm][metrics[0]]),
                                 **{m: statistics.mean(macro[arm][m].values()) for m in metrics}))
        for mi, m in enumerate(metrics):
            recs = {}
            for ci, (name, w) in enumerate(CONTRASTS.items()):
                ps = sorted(macro["RR"][m])
                diff = {p: sum(wt * macro[arm][m][p] for arm, wt in w.items()) for p in ps}
                zero = {p: 0.0 for p in ps}
                seed = 24681357 + 100 * ci + 10 * mi + (0 if d == "random_forest" else 1000)
                recs[name] = S.paired_contrast(diff, zero, seed=seed, scale=1.0)
            holm = S.holm({k: recs[k]["p_signflip"] for k in ("parent_main", "window_main")})
            for name, rec in recs.items():
                out_con.append(dict(detector=d, metric=m, contrast=name, mean=rec["mean_delta"],
                                    ci95_low=rec["ci95_low"], ci95_high=rec["ci95_high"],
                                    wins=rec["wins"], ties=rec["ties"], losses=rec["losses"],
                                    p_signflip=rec["p_signflip"], p_holm_main_effects=holm.get(name),
                                    dz=rec["dz"]))
    pre = Path(a.out_prefix)
    for name, data in (("ARMS", out_arms), ("CONTRASTS", out_con)):
        with open(f"{pre}_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (Path(f"{pre}_META.json")).write_text(json.dumps(dict(
        seeds=a.seeds, roots=[a.root, *a.extra_roots], metrics=metrics, split_rows=len(split_rows),
        analysis_type="post_hoc_exploratory", unit="10 Test participants (mean over 9 calibration assignments)"),
        indent=2) + "\n")
    print("ARM_ROWS", len(out_arms), "CONTRAST_ROWS", len(out_con), "->", pre)


if __name__ == "__main__":
    main()
