#!/usr/bin/env python3
"""JISA v2 metric module (Phase A3).

Computes threshold-free and operational metrics from the score files that
transfer/runner.py stores per fit (scores.npz) plus the split's private window
index (window_index.npz; never printed).

Window-level metrics (A_final attack windows vs held-out Test-normal windows):
  auroc                 ROC AUC
  pauc_std_le1 / le5    McClish-standardised partial AUC for FPR <= 1% / 5%
  oracle_tpr_at_test1   diagnostic only: TPR at a threshold set on Test-normal (1%)
Calibrated operating points (from the runner rows): TPR@cal 1/3/5% with paired Test FPR.
Session / operational metrics at the calibration-1% threshold:
  delay_keys_median     per A_final session, end keystroke index of the first
                        alarmed window (sessions never alarmed are excluded and
                        counted in delay_undetected_sessions)
  kofn_*                k-of-n alarm rule over consecutive windows (ordered by window_id
                        within session); k,n fixed in KOFN below; reports Test-normal
                        window-alarm rate and A_final session detection.

Usage:
  metrics.py --root <phase_root> [--glob 'test_*'] --out <csv>
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

KOFN = ((2, 3), (3, 5))  # fixed a priori (2026-11-29), before any operational metric was computed


def _sorted_groups(sessions, order):
    g = defaultdict(list)
    for i, (s, o) in enumerate(zip(sessions, order)):
        g[s].append((o, i))
    return [np.array([i for _, i in sorted(v)]) for v in g.values()]


def kofn_alarm(flags: np.ndarray, groups, k: int, n: int) -> np.ndarray:
    """Per-window alarm after k-of-n smoothing: window j alarms if >=k of the
    windows j-n+1..j (same session, in order) are above threshold."""
    out = np.zeros_like(flags, dtype=bool)
    for ix in groups:
        f = flags[ix].astype(np.int64)
        c = np.convolve(f, np.ones(n, dtype=np.int64))[: len(f)]
        out[ix] = c >= k
    return out


def fit_metrics(scores: dict, index: dict, thr1: float) -> dict:
    from sklearn.metrics import roc_auc_score
    neg, pos = scores["test"], scores["afinal"]
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    s = np.r_[neg, pos]
    m = dict(
        auroc=float(roc_auc_score(y, s)),
        pauc_std_le1=float(roc_auc_score(y, s, max_fpr=0.01)),
        pauc_std_le5=float(roc_auc_score(y, s, max_fpr=0.05)),
    )
    t_oracle = float(np.quantile(neg, 0.99, method="higher"))
    m["oracle_tpr_at_test1"] = float(np.mean(pos > t_oracle))
    m["oracle_test_fpr_realised"] = float(np.mean(neg > t_oracle))

    # detection delay at calibration-1% threshold
    a_groups = _sorted_groups(index["afinal_session"], index["afinal_window_id"])
    det = pos > thr1
    delays, undetected = [], 0
    for ix in a_groups:
        hit = np.flatnonzero(det[ix])
        if len(hit) == 0:
            undetected += 1
        else:
            delays.append(int(index["afinal_end_k"][ix[hit[0]]]))
    m["delay_keys_median"] = float(np.median(delays)) if delays else float("nan")
    m["delay_keys_p90"] = float(np.percentile(delays, 90)) if delays else float("nan")
    m["delay_undetected_sessions"] = undetected
    m["delay_le50_session_rate"] = float(np.mean([d <= 50 for d in delays] + [False] * undetected))

    t_groups = _sorted_groups(index["test_session"], index["test_window_id"])
    t_flags = neg > thr1
    for k, n in KOFN:
        a_al = kofn_alarm(det, a_groups, k, n)
        t_al = kofn_alarm(t_flags, t_groups, k, n)
        tag = f"kofn_{k}of{n}"
        m[tag + "_test_window_alarm_rate"] = float(t_al.mean())
        m[tag + "_afinal_window_rate"] = float(a_al.mean())
        m[tag + "_afinal_session_rate"] = float(np.mean([a_al[ix].any() for ix in a_groups]))
        m[tag + "_test_session_alarm_rate"] = float(np.mean([t_al[ix].any() for ix in t_groups]))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--glob", default="test_*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    rows = []
    for sdir in sorted(root.glob(a.glob)):
        idx_path = sdir / "private/window_index.npz"
        if not idx_path.is_file():
            continue
        index = dict(np.load(idx_path, allow_pickle=False))
        for res in sorted(sdir.glob("*/*/seed*/RESULT.json")):
            if not (res.parent / "DONE").is_file():
                continue
            r = json.loads(res.read_text())
            sc = dict(np.load(res.parent / "scores.npz"))
            assert len(sc["test"]) == len(index["test_session"]) and len(sc["afinal"]) == len(index["afinal_session"])
            thr1 = float(sc["thresholds"][list(sc["target_fprs"]).index(0.01)])
            assert thr1 == r["threshold"]
            m = fit_metrics(sc, index, thr1)
            rows.append({k: r[k] for k in ("split", "bank_id", "arm", "detector", "model_seed", "normal_rule")} | m)
    keys = list(rows[0])
    out = Path(a.out)
    tmp = out.with_name(out.name + ".partial")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)
    print("METRICS_ROWS", len(rows), "->", out)


if __name__ == "__main__":
    main()
