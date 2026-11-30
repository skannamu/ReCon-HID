#!/usr/bin/env python3
"""Independent check of R1C_ENR_CURVES (does not import ops_metrics, curves.py or enr_curves.py).

Uses the loop implementation of drafts/r1/verify_bruteforce.py (session_loop, by_session, state,
conf_order) with an own enrolment split (folder-name chronology, as in that verifier), an own
order-statistic threshold and own enrolment-portion hours (csv module, release timestamps) for a
stratified random sample of CURVE_ROWS rows; re-derives the deployable choice for every split x bank x
target and the deployable macro for every bank x target. Prints aggregate counts only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/drafts/r1")
import verify_bruteforce as VB  # noqa: E402

V2, NR, RULE = VB.V2, VB.NR, VB.RULE
ORDER = ["any", "k2of3", "k3of5"]
_rel = {}


def prefix_hours(p, B):
    p = str(p)
    if p not in _rel:
        ks, pr, rl = [], [], []
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                ks.append(int(r["keystroke_index"])); pr.append(int(r["press_timestamp_ns"])); rl.append(int(r["release_timestamp_ns"]))
        o = np.argsort(ks)
        _rel[p] = (np.array(pr)[o], np.array(rl)[o])
    pr, rl = _rel[p]
    return (rl[:B].max() - pr[:B].min()) / 3.6e12


def own_threshold(v, f):
    v = np.sort(np.asarray(v, np.float64))
    return float(v[math.ceil((1 - Fraction(str(f))) * (len(v) - 1))])


def close(a, b):
    a, b = float(a), float(b)
    if np.isnan(a) and np.isnan(b):
        return True
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(V2 / "R1C_ENR_CURVES"))
    ap.add_argument("--n", type=int, default=56)
    a = ap.parse_args()
    d = Path(a.dir)
    rows = pd.read_csv(d / "CURVE_ROWS.csv", float_precision="round_trip")
    rng = np.random.default_rng(20261201)
    fs = sorted(rows.f.unique())
    pick = pd.concat([rows[rows.f == f].sample(max(1, a.n // len(fs)), random_state=int(rng.integers(1 << 31)))
                      for f in fs])
    conf = {s: VB.conf_order(V2 / "D1_CONF/A_CONF_MANIFEST.json", s) for s in ("X1", "X2", "N", "R")}
    tot = agree = 0
    bad = []

    def chk(name, got, exp):
        nonlocal tot, agree
        tot += 1
        ok = close(got, exp)
        agree += ok
        if not ok:
            bad.append(name)

    for _, r in pick.iterrows():
        sp = r.split
        idx = np.load(V2 / "B_MAIN" / sp / "private/window_index.npz")
        z = np.load(V2 / "B_MAIN" / sp / r.bank / r.target / "seed20261107/scores.npz")
        k, n = RULE[r.rule]
        ts = idx["test_session"]
        ss = sorted(np.unique(ts).tolist())
        enrol = np.zeros(len(ts), bool); etest = np.zeros(len(ts), bool)
        bnd = {}
        if len(ss) >= 6:
            ne = int(math.floor(len(ss) / 3 + 0.5))
            enrol = np.isin(ts, ss[:ne]); etest = ~enrol
        else:
            for s in ss:
                B = int(math.floor(0.3 * VB.state(NR / r.test / s / "state/state.csv")["n"] + 0.5))
                bnd[s] = B
                m = ts == s
                enrol |= m & (idx["test_end_k"] <= B - 1)
                etest |= m & (idx["test_start_k"] >= B + 50)
        thr = own_threshold(z["test"][enrol], r.f)
        chk("threshold", r.threshold, thr)
        for side, mask in (("enr", enrol), ("test", etest)):
            ev = hrs = 0.0
            for s, w in VB.by_session(ts, idx["test_window_id"], idx["test_start_k"], idx["test_end_k"], mask).items():
                stp = NR / r.test / s / "state/state.csv"
                e, h, _, _ = VB.session_loop(w, z["test"], thr, k, n, VB.state(stp))
                if side == "enr" and bnd:
                    h = prefix_hours(stp, bnd[s])
                ev += e
                hrs += h
            chk(f"{side}_window_fpr", r[f"{side}_window_fpr"], float(np.mean(z["test"][mask] > thr)))
            chk(f"{side}_events", r[f"{side}_events"], ev)
            chk(f"{side}_hours", r[f"{side}_hours"], hrs)
            chk(f"{side}_fa_per_hour", r[f"{side}_fa_per_hour"], ev / hrs)
        info = VB.R.split_inputs(sp)
        ast = {e["session_id"]: e["state_path"] for e in info["a_entries"]}
        det = nse = 0
        for s, w in VB.by_session(idx["afinal_session"], idx["afinal_window_id"], idx["afinal_start_k"],
                                  idx["afinal_end_k"]).items():
            e, _, _, _ = VB.session_loop(w, z["afinal"], thr, k, n, VB.state(ast[s]))
            nse += 1; det += e > 0
        chk("afinal_session_det", r.afinal_session_det, det / nse)
        zc = np.load(V2 / "D3_CONF" / sp / r.bank / r.target / "scores_conf.npz")
        sd = {}
        for name, (cs, cw, csk, cek, stp) in conf.items():
            det = nse = 0
            for s, w in VB.by_session(cs, cw, csk, cek).items():
                e, _, _, _ = VB.session_loop(w, zc[name], thr, k, n, VB.state(stp[s]))
                nse += 1; det += e > 0
            sd[name] = det / nse
            chk(f"{name}_session_det", r[f"{name}_session_det"], sd[name])
        chk("P_session_det", r.P_session_det, (sd["X1"] + sd["X2"] + sd["N"]) / 3)

    dep_tot = dep_ok = 0
    exp_choice = {}
    for L, col in ((1.0, "deploy_L1"), (2.0, "deploy_L2")):
        for key, g in rows.groupby(["split", "bank", "target"], sort=False):
            cands = sorted(g.itertuples(), key=lambda t: (-t.f, ORDER.index(t.rule)))
            ch = next((t for t in cands if t.enr_fa_per_hour <= L), None)
            if ch is None:
                ch = next(t for t in cands if t.f == min(fs) and t.rule == "k3of5")
            fl = g[g[col]]
            dep_tot += 1
            dep_ok += len(fl) == 1 and fl.index[0] == ch.Index
            exp_choice[(L,) + key] = ch
    dsum = pd.read_csv(d / "SUMMARY_DEPLOYABLE.csv", float_precision="round_trip")
    mac_tot = mac_ok = 0
    for L in (1.0, 2.0):
        acc = {}
        for (LL, sp, bank, tgt), ch in exp_choice.items():
            if LL == L:
                acc.setdefault((bank, tgt), {}).setdefault(ch.test, []).append(
                    (ch.enr_fa_per_hour, ch.test_fa_per_hour, ch.afinal_session_det, ch.P_session_det, ch.X2_session_det))
        for (bank, tgt), pp in acc.items():
            m = np.mean([np.mean(v, axis=0) for v in pp.values()], axis=0)
            q = dsum[(dsum.fa_limit == L) & (dsum.bank == bank) & (dsum.target == tgt) & (dsum.level == "macro")].iloc[0]
            for got, exp in ((q.enr_fa_per_hour, m[0]), (q.test_fa_per_hour, m[1]), (q.afinal_session_det_pct, 100 * m[2]),
                             (q.P_session_det_pct, 100 * m[3]), (q.X2_session_det_pct, 100 * m[4])):
                mac_tot += 1
                mac_ok += abs(got - exp) <= 1e-4 * max(1, abs(exp))
    res = dict(sampled_rows=len(pick), f_values=[float(f) for f in fs], rules=pick.rule.value_counts().to_dict(),
               enr_modes=pick.enr_mode.value_counts().to_dict(), row_comparisons=tot, row_agree=int(agree),
               mismatched_fields=sorted(set(bad)), deploy_choice_groups=dep_tot, deploy_choice_agree=int(dep_ok),
               deploy_macro_comparisons=mac_tot, deploy_macro_agree=int(mac_ok))
    (d / "_VERIFY.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
