#!/usr/bin/env python3
"""B0 analysis and decision exactly as fixed in protocols/B0_PROTOCOL.json."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

RULES = ("R1_equal_passwarn", "R2_equal_pass", "R3_cap_passwarn", "R4_cap_pass")
FLOOR = 1e-4


def logerr(fpr, target):
    return abs(math.log10(max(fpr, FLOOR) / target))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--expect-rows", type=int, default=45 * 4 * 4 * 6 * 2)
    a = ap.parse_args()
    root = Path(a.root)
    rows = []
    for p in sorted(root.glob("T*/pair*_*.csv")):
        with p.open(encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    assert len(rows) == a.expect_rows, f"rows {len(rows)} != {a.expect_rows}"
    summ = {}
    for rule in RULES:
        r = [x for x in rows if x["rule"] == rule]
        f1 = [float(x["test_fpr_at1"]) for x in r]
        summ[rule] = dict(
            n=len(r),
            C_primary=st.mean(logerr(v, 0.01) for v in f1),
            C_at3=st.mean(logerr(float(x["test_fpr_at3"]), 0.03) for x in r),
            C_at5=st.mean(logerr(float(x["test_fpr_at5"]), 0.05) for x in r),
            fpr1_mean=st.mean(f1), fpr1_median=st.median(f1), fpr1_sd=st.stdev(f1),
            share_fpr1_gt5pct=sum(v > 0.05 for v in f1) / len(f1),
            share_fpr1_lt01pct=sum(v < 0.001 for v in f1) / len(f1),
            normal_train_windows_mean=st.mean(int(x["normal_train_windows"]) for x in r),
            by_detector={d: st.mean(logerr(float(x["test_fpr_at1"]), 0.01) for x in r if x["detector"] == d)
                         for d in ("random_forest", "xgboost")},
            by_bank={b: st.mean(logerr(float(x["test_fpr_at1"]), 0.01) for x in r if x["bank_id"] == b)
                     for b in sorted({x["bank_id"] for x in r})},
        )
    best = min(RULES, key=lambda k: summ[k]["C_primary"])
    keep_current = summ["R1_equal_passwarn"]["C_primary"] <= 1.05 * summ[best]["C_primary"]
    frozen = "R1_equal_passwarn" if keep_current else best
    per_t = defaultdict(lambda: defaultdict(list))
    for x in rows:
        per_t[x["t_index"]][x["rule"]].append(logerr(float(x["test_fpr_at1"]), 0.01))
    wins = defaultdict(int)
    for t, d in per_t.items():
        wins[min(RULES, key=lambda k: st.mean(d[k]))] += 1
    decision = dict(protocol="protocols/B0_PROTOCOL.json", best_by_C=best,
                    C_ratio_R1_over_best=summ["R1_equal_passwarn"]["C_primary"] / summ[best]["C_primary"],
                    keep_current_rule=keep_current, FROZEN_NORMAL_RULE=frozen,
                    per_T_winner_counts=dict(wins), summary=summ, rows=len(rows))
    (root / "B0_DECISION.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    for k in RULES:
        s = summ[k]
        print(f"{k:<18} C={s['C_primary']:.4f} C3={s['C_at3']:.4f} C5={s['C_at5']:.4f} FPR1 mean={100*s['fpr1_mean']:.2f}% "
              f"median={100*s['fpr1_median']:.2f}% >5%:{100*s['share_fpr1_gt5pct']:.1f}% <0.1%:{100*s['share_fpr1_lt01pct']:.1f}% "
              f"ntrain={s['normal_train_windows_mean']:.0f}")
    print("BEST", best, "R1/best", round(decision["C_ratio_R1_over_best"], 4), "FROZEN", frozen, "per-T wins", dict(wins))


if __name__ == "__main__":
    main()
