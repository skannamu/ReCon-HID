#!/usr/bin/env python3
"""Independent check of R1B_CURVES (does not import ops_metrics or curves.py).

Re-computes, with the loop-based R1 verifier functions (drafts/r1/verify_bruteforce.py:
session_loop, by_session, state, conf_order), for a stratified random sample of CURVE_ROWS rows:
the grid threshold (own order statistic), Calibration and Test window FPR / events / hours / FA/h,
and session detection of A_final, X1, X2, N, R and P. Re-derives the deployable choice (C5) with a
plain loop for a sample of split x bank x target groups, the deployable participant macro for all
bank x target, and the oracle (C6) participant values for a sample. Prints aggregate counts only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/drafts/r1")
import verify_bruteforce as VB  # noqa: E402

V2, NR = VB.V2, VB.NR
RULE = VB.RULE
ORDER = ["any", "k2of3", "k3of5"]


def own_threshold(cal, f):
    v = np.sort(np.asarray(cal, np.float64))
    q = 1 - Fraction(str(f))
    return float(v[math.ceil(q * (len(v) - 1))])


def close(a, b):
    if (isinstance(a, float) and np.isnan(a)) and (isinstance(b, float) and np.isnan(b)):
        return True
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(V2 / "R1B_CURVES"))
    ap.add_argument("--n", type=int, default=56)
    a = ap.parse_args()
    d = Path(a.dir)
    rows = pd.read_csv(d / "CURVE_ROWS.csv", float_precision="round_trip")
    rng = np.random.default_rng(20261130)
    fs = sorted(rows.f.unique())
    per_f = max(1, a.n // len(fs))
    pick = pd.concat([rows[rows.f == f].sample(per_f, random_state=int(rng.integers(1 << 31))) for f in fs])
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
        thr = own_threshold(z["cal"], r.f)
        chk("threshold", r.threshold, thr)
        for side, part in (("cal", r.cal), ("test", r.test)):
            sc = z[side]
            ev = hrs = 0.0
            for s, w in VB.by_session(idx[f"{side}_session"], idx[f"{side}_window_id"], idx[f"{side}_start_k"],
                                      idx[f"{side}_end_k"]).items():
                e, h, _, _ = VB.session_loop(w, sc, thr, k, n, VB.state(NR / part / s / "state/state.csv"))
                ev += e
                hrs += h
            chk(f"{side}_window_fpr", r[f"{side}_window_fpr"], float(np.mean(sc > thr)))
            chk(f"{side}_events", r[f"{side}_events"], ev)
            chk(f"{side}_hours", r[f"{side}_hours"], hrs)
            chk(f"{side}_fa_per_hour", r[f"{side}_fa_per_hour"], ev / hrs)
        info = VB.R.split_inputs(sp)
        ast = {e["session_id"]: e["state_path"] for e in info["a_entries"]}
        det = nse = 0
        for s, w in VB.by_session(idx["afinal_session"], idx["afinal_window_id"], idx["afinal_start_k"],
                                  idx["afinal_end_k"]).items():
            e, _, _, _ = VB.session_loop(w, z["afinal"], thr, k, n, VB.state(ast[s]))
            nse += 1
            det += e > 0
        chk("afinal_session_det", r.afinal_session_det, det / nse)
        zc = np.load(V2 / "D3_CONF" / sp / r.bank / r.target / "scores_conf.npz")
        sd = {}
        for name, (cs, cw, csk, cek, stp) in conf.items():
            det = nse = 0
            for s, w in VB.by_session(cs, cw, csk, cek).items():
                e, _, _, _ = VB.session_loop(w, zc[name], thr, k, n, VB.state(stp[s]))
                nse += 1
                det += e > 0
            sd[name] = det / nse
            chk(f"{name}_session_det", r[f"{name}_session_det"], sd[name])
        chk("P_session_det", r.P_session_det, (sd["X1"] + sd["X2"] + sd["N"]) / 3)

    # ---- deployable choice: plain loop over every split x bank x target group ----
    dep_tot = dep_ok = 0
    exp_choice = {}
    for L, col in ((1.0, "deploy_L1"), (2.0, "deploy_L2")):
        for key, g in rows.groupby(["split", "bank", "target"], sort=False):
            cands = sorted(g.itertuples(), key=lambda t: (-t.f, ORDER.index(t.rule)))
            ch = next((t for t in cands if t.cal_fa_per_hour <= L), None)
            if ch is None:
                ch = next(t for t in cands if t.f == min(fs) and t.rule == "k3of5")
            flagged = g[g[col]]
            dep_tot += 1
            dep_ok += len(flagged) == 1 and flagged.index[0] == ch.Index
            exp_choice[(L,) + key] = ch
    # deployable macro (participant mean of split values, then mean) for every bank x target
    dsum = pd.read_csv(d / "SUMMARY_DEPLOYABLE.csv", float_precision="round_trip")
    mac_tot = mac_ok = 0
    for L in (1.0, 2.0):
        acc = {}
        for (LL, sp, bank, tgt), ch in exp_choice.items():
            if LL != L:
                continue
            acc.setdefault((bank, tgt), {}).setdefault(ch.test, []).append(
                (ch.test_fa_per_hour, ch.afinal_session_det, ch.P_session_det, ch.X2_session_det))
        for (bank, tgt), pp in acc.items():
            m = np.mean([np.mean(v, axis=0) for v in pp.values()], axis=0)
            q = dsum[(dsum.fa_limit == L) & (dsum.bank == bank) & (dsum.target == tgt) & (dsum.level == "macro")].iloc[0]
            for got, exp in ((q.test_fa_per_hour, m[0]), (q.afinal_session_det_pct, 100 * m[1]),
                             (q.P_session_det_pct, 100 * m[2]), (q.X2_session_det_pct, 100 * m[3])):
                mac_tot += 1
                mac_ok += abs(got - exp) <= 1e-4 * max(1, abs(exp))  # summary written with %.6g
    # oracle participant values for a sample of bank x target x participant
    orc = pd.read_csv(d / "SUMMARY_ORACLE.csv", float_precision="round_trip")
    or_tot = or_ok = 0
    bt = rows[["bank", "target", "test"]].drop_duplicates().sample(40, random_state=7)
    for b in bt.itertuples():
        g = rows[(rows.bank == b.bank) & (rows.target == b.target) & (rows.test == b.test)]
        pm = g.groupby(["f", "rule"])[["test_fa_per_hour", "afinal_session_det", "P_session_det", "X2_session_det"]].mean()
        for L in (1.0, 2.0):
            q = pm[pm.test_fa_per_hour <= L]
            for s in ("afinal", "P", "X2"):
                exp = 100 * q[f"{s}_session_det"].max() if len(q) else 0.0
                o = orc[(orc.fa_limit == L) & (orc.bank == b.bank) & (orc.target == b.target) & (orc.set == s) &
                        (orc.participant == b.test)].iloc[0]
                or_tot += 1
                or_ok += abs(o.session_det_pct - exp) <= 1e-4 * max(1, abs(exp))
    res = dict(sampled_rows=len(pick), f_values=[float(f) for f in fs], rules=pick.rule.value_counts().to_dict(),
               row_comparisons=tot, row_agree=int(agree), mismatched_fields=sorted(set(bad)),
               deploy_choice_groups=dep_tot, deploy_choice_agree=int(dep_ok),
               deploy_macro_comparisons=mac_tot, deploy_macro_agree=int(mac_ok),
               oracle_comparisons=or_tot, oracle_agree=int(or_ok))
    (d / "_VERIFY.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
