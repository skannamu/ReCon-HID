#!/usr/bin/env python3
"""Independent loop-based re-implementation of the R1 metrics on a random sample of R1_ROWS rows
(does not import ops_metrics). Checks events/refractory, false alarms per hour, typing hours, delays
in keystrokes and seconds, ENR split + threshold, and the A_conf window order (rebuilt here by
reading window.csv index columns with the csv module). Prints only aggregate agreement counts."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V2 = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
NR = Path("/data/reconhid_js/paper_final/01_dataset/normal_n10_clean")
sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code")
from transfer import runner as R  # noqa: E402

RULE = {"any": (1, 1), "k2of3": (2, 3), "k3of5": (3, 5)}
csv.field_size_limit(10 ** 9)
_st = {}


def state(p):
    p = str(p)
    if p not in _st:
        ks, pr, rl = [], [], []
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                ks.append(int(r["keystroke_index"])); pr.append(int(r["press_timestamp_ns"])); rl.append(int(r["release_timestamp_ns"]))
        _st[p] = dict(press={k: v for k, v in zip(ks, pr)}, k0=min(ks), n=len(ks), first_press=min(pr), last_rel=max(rl))
    return _st[p]


def session_loop(wins, scores, thr, k, n, st, hours_from=None):
    """wins: list of (window_id, start_k, end_k, original index) for ONE session, any order."""
    wins = sorted(wins)
    hist, events, false_run, first_end = [], 0, math.inf, None
    prev_end = None
    for wid, sk, ek, i in wins:
        hist.append(scores[i] > thr)
        true = sum(hist[-n:]) >= k
        if prev_end is not None and not true:
            false_run += ek - prev_end
        if true:
            if false_run >= 50:
                events += 1
                if first_end is None:
                    first_end = ek
            false_run = 0
        elif prev_end is None:
            false_run = math.inf
        prev_end = ek
    sk_min = wins[0][1]
    start_ns = st["first_press"] if sk_min <= st["k0"] + 1 else st["press"][sk_min]
    hours = (st["last_rel"] - start_ns) / 3.6e12
    d_keys = None if first_end is None else first_end - st["k0"]
    d_sec = None if first_end is None else (st["press"][first_end] - st["press"][st["k0"]]) / 1e9
    return events, hours, d_keys, d_sec


def by_session(sess, wid, sk, ek, mask=None):
    out = {}
    for i in range(len(sess)):
        if mask is None or mask[i]:
            out.setdefault(sess[i], []).append((int(wid[i]), int(sk[i]), int(ek[i]), i))
    return out


def conf_order(manifest, name):
    ents = sorted((w for w in json.loads(Path(manifest).read_text())["windows"] if w["set"] == name),
                  key=lambda w: Path(w["window_path"]))
    sess, wid, sk, ek, stp = [], [], [], [], {}
    for w in ents:
        stp[w["session_id"]] = Path(w["window_path"]).parent.parent / "state/state.csv"
        with open(w["window_path"], newline="") as f:
            for r in csv.DictReader(f):
                sess.append(r["session_id"]); wid.append(int(r["window_id"]))
                sk.append(int(r["start_keystroke_index"])); ek.append(int(r["end_keystroke_index"]))
    return np.array(sess), np.array(wid), np.array(sk), np.array(ek), stp


def main():
    rows = pd.read_csv(V2 / "R1_OPS/R1_ROWS.csv", float_precision="round_trip")
    rng = np.random.default_rng(20261130)
    pick = rows.iloc[rng.choice(len(rows), 60, replace=False)]
    conf = {s: conf_order(V2 / "D1_CONF/A_CONF_MANIFEST.json", s) for s in ("X1", "X2", "N", "R")}
    agree, total, worst = 0, 0, 0.0
    order_ok = 0
    for _, r in pick.iterrows():
        sp = r.split
        idx = np.load(V2 / "B_MAIN" / sp / "private/window_index.npz")
        z = np.load(V2 / "B_MAIN" / sp / r.bank / r.target / "seed20261107/scores.npz")
        k, n = RULE[r.rule]
        thr = float(r.threshold)
        # ---- normal side (full and ENR portion) ----
        ts = idx["test_session"]
        sess_sorted = sorted(np.unique(ts).tolist())  # folder names = chronological
        nses = len(sess_sorted)
        enrol = np.zeros(len(ts), bool); etest = np.zeros(len(ts), bool)
        if nses >= 6:
            ne = int(math.floor(nses / 3 + 0.5))
            enrol = np.isin(ts, sess_sorted[:ne]); etest = ~enrol
        else:
            for s in sess_sorted:
                stt = state(NR / r.test / s / "state/state.csv")
                B = int(math.floor(0.3 * stt["n"] + 0.5))
                m = ts == s
                enrol |= m & (idx["test_end_k"] <= B - 1)
                etest |= m & (idx["test_start_k"] >= B + 50)
        f = float(r.target_fpr)
        if r.thr_method == "ENR":
            exp_thr = float(np.quantile(z["test"][enrol], 1 - f, method="higher"))
            total += 1; agree += exp_thr == thr
            if exp_thr != thr:
                print("THR_MISMATCH", r.test, f, exp_thr - thr)
        mask = etest if r.thr_method == "ENR" else None
        ev = hrs = 0.0
        for s, w in by_session(ts, idx["test_window_id"], idx["test_start_k"], idx["test_end_k"], mask).items():
            e, h, _, _ = session_loop(w, z["test"], thr, k, n, state(NR / r.test / s / "state/state.csv"))
            ev += e; hrs += h
        for got, exp in ((r.normal_events, ev), (r.normal_hours, hrs), (r.normal_fa_per_hour, ev / hrs)):
            total += 1; d = abs(got - exp); worst = max(worst, d / max(1, abs(exp))); agree += d <= 1e-9 * max(1, abs(exp))
            if d > 1e-9 * max(1, abs(exp)):
                print("NORMAL_MISMATCH", r.test, r.thr_method, r.rule, nses, round(float(got), 6), round(float(exp), 6))
        # ---- A_final ----
        info = R.split_inputs(sp)
        ast = {e["session_id"]: e["state_path"] for e in info["a_entries"]}
        dk, ds, det, nse = [], [], 0, 0
        for s, w in by_session(idx["afinal_session"], idx["afinal_window_id"], idx["afinal_start_k"], idx["afinal_end_k"]).items():
            e, _, a, b = session_loop(w, z["afinal"], thr, k, n, state(ast[s]))
            nse += 1
            if e > 0:
                det += 1; dk.append(a); ds.append(b)
        exp = dict(afinal_session_det=det / nse, afinal_delay_keys_median=np.median(dk) if dk else np.nan,
                   afinal_delay_sec_median=np.median(ds) if ds else np.nan)
        # ---- A_conf ----
        cidx = np.load(V2 / "D3_CONF" / sp / "private/index.npz")
        zc = np.load(V2 / "D3_CONF" / sp / r.bank / r.target / "scores_conf.npz")
        for name, (cs, cw, csk, cek, stp) in conf.items():
            order_ok += bool(np.array_equal(cs, cidx[name + "_session"]))
            dk, ds, det, nse = [], [], 0, 0
            for s, w in by_session(cs, cw, csk, cek).items():
                e, _, a, b = session_loop(w, zc[name], thr, k, n, state(stp[s]))
                nse += 1
                if e > 0:
                    det += 1; dk.append(a); ds.append(b)
            exp[f"{name}_session_det"] = det / nse
            exp[f"{name}_delay_keys_median"] = np.median(dk) if dk else np.nan
            exp[f"{name}_delay_sec_median"] = np.median(ds) if ds else np.nan
        for c, v in exp.items():
            total += 1
            g = r[c]
            ok = (np.isnan(g) and np.isnan(v)) or abs(g - v) <= 1e-9 * max(1, abs(v))
            agree += ok
            if not ok:
                print("MISMATCH", c, r.thr_method, r.rule)
    print(json.dumps(dict(sampled_rows=len(pick), comparisons=total, agree=int(agree),
                          conf_order_checks=order_ok, conf_order_expected=4 * len(pick),
                          methods=pick.thr_method.value_counts().to_dict(), rules=pick.rule.value_counts().to_dict())))


if __name__ == "__main__":
    main()
