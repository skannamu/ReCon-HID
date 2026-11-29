#!/usr/bin/env python3
"""G0 (A2): compare JISA v2 runner output with the frozen 720-row 2x2 ledger.

Gate (JISA_V2_PLAN A2): every metric must match exactly; a deviation of at most
one window (per metric) is logged with its cause and tolerated; anything larger
stops the phase.

Read-only on the ledger; writes G0_COMPARISON.csv and G0_SUMMARY.json into --g0-root.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

LEDGER = Path("/home/js/RECONHID_N10_MODULAR_2X2_V1/ALL_720_TRANSFER_2X2.csv")
LEDGER_SHA_PREFIX = "0905436a"
FAMILIES = ("high_variance_mimic", "long_hold_mimic", "sparse_shortcut_pause")
ARMS = {"RR": "rq2:random_iterative", "GR": "ablation:guided_window_random_parent",
        "RG": "ablation:random_window_guided_parent", "GG": "rq2:recon_hid"}
COUNTS = ("normal_train_windows", "attack_train_windows", "normal_calibration_windows",
          "normal_test_windows", "A_final_windows", "A_final_sessions")
# metric -> denominator column used to express a difference in windows (or sessions)
METRICS = {"threshold": None, "empirical_calibration_fpr": "normal_calibration_windows",
           "test_normal_fpr": "normal_test_windows", "A_final_tpr": "A_final_windows",
           "A_final_session_any_rate": "A_final_sessions"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rows(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g0-root", required=True)
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--require-all-90", action="store_true")
    a = ap.parse_args()
    root = Path(a.g0_root)
    digest = sha(LEDGER)
    assert digest.startswith(LEDGER_SHA_PREFIX), "ledger hash changed"
    ledger = {(r["split"], r["arm"], r["detector"]): r for r in rows(LEDGER)}
    assert len(ledger) == 720

    new = {}
    for p in sorted(root.glob("test_*/RESULTS.csv")):
        for r in rows(p):
            if int(r["model_seed"]) != a.seed or r["normal_rule"] != "equal":
                continue
            arm = next((k for k, v in ARMS.items() if v == r["bank_id"]), None)
            if arm is None:
                continue
            key = (r["split"], arm, r["detector"])
            assert key not in new, f"duplicate {key}"
            new[key] = r

    out, worst = [], 0.0
    family_den = {}
    for key, n in sorted(new.items()):
        o = ledger[key]
        rec = dict(split=key[0], arm=key[1], detector=key[2])
        for c in COUNTS:
            rec["count_" + c] = "equal" if int(o[c]) == int(n[c]) else f"{o[c]}!={n[c]}"
        exact = all(rec["count_" + c] == "equal" for c in COUNTS)
        for m, den in METRICS.items():
            ov, nv = float(o[m]), float(n[m])
            rec[m + "_old"], rec[m + "_new"] = o[m], n[m]
            rec[m + "_absdiff"] = abs(ov - nv)
            if den:
                w = abs(ov - nv) * int(o[den])
                rec[m + "_diff_units"] = w
                worst = max(worst, w)
            exact &= (ov == nv)
        for f in FAMILIES:
            m = "tpr_" + f
            ov, nv = float(o[m]), float(n[m])
            rec[m + "_absdiff"] = abs(ov - nv)
            exact &= (ov == nv)
            if ov != nv:  # family window count = A_final windows of that family; bound by A_final_windows
                worst = max(worst, abs(ov - nv) * int(o["A_final_windows"]))
        rec["exact_match"] = exact
        out.append(rec)

    splits = sorted({k[0] for k in new})
    complete = [s for s in splits if all((s, arm, d) in new for arm in ARMS
                                         for d in ("random_forest", "xgboost"))]
    n_exact = sum(r["exact_match"] for r in out)
    if a.require_all_90:
        assert len(complete) == 90 and len(out) == 720, f"incomplete: {len(complete)} splits, {len(out)} rows"
    verdict = ("EXACT" if n_exact == len(out) and out else
               "WITHIN_1_WINDOW" if worst <= 1.0 + 1e-9 else "FAIL_GT_1_WINDOW")
    if out:
        keys = list(out[0])
        with (root / "G0_COMPARISON.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(out)
    summary = dict(ledger=str(LEDGER), ledger_sha256=digest, rows_compared=len(out),
                   splits_compared=len(splits), complete_splits=len(complete),
                   exact_rows=n_exact, worst_diff_in_windows=worst, verdict=verdict,
                   model_seed=a.seed)
    (root / "G0_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if out and n_exact < len(out):
        for r in out:
            if not r["exact_match"]:
                print("MISMATCH", r["split"], r["arm"], r["detector"],
                      {m: r[m + "_absdiff"] for m in METRICS})


if __name__ == "__main__":
    main()
