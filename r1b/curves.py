#!/usr/bin/env python3
"""R1b operating curves for ReCon-HID detectors (JISA v2, step R1b).

Definition: step brief (see R1B_CURVES/DEVIATIONS.md, written before computing).
Per split x bank x target: thresholds = Calibration-normal window-score quantiles
np.quantile(cal, 1 - f, method="higher") for f in a grid; rules any / k2of3 / k3of5;
for every (f, rule): Calibration-normal and Test-normal false alarms per hour (R1 events,
50-keystroke refractory, first-press-to-last-release hours), Test window FPR, and session
detection of every attack set (A_final, A_conf sets, set-equal unions such as P).
Summaries: (i) deployable choice from Calibration FA/h only, (ii) oracle reference using the
participant-mean Test FA/h. Participant macro as R1 (9 splits -> participant -> 10 participants).

All metric primitives are imported from the validated R1 library drafts/r1/ops_metrics.py
(build_table, normal_metrics, attack_metrics, build_conf_tables, normal_session_info, ...).

Stages:  --stage rows       compute CURVE_ROWS.csv (parallel over splits)
         --stage aggregate  CURVE_PARTICIPANT / CURVE_ARMS / SUMMARY_* / HEADLINE / CURVE_CROSSCHECK
         --stage all        both (default)
Other roots: --bmain <runner root> --banks ... --conf-root <root> --conf-scores <template>
--conf-index <rel path or ''> --conf-manifest <manifest> --conf-sets ... --union P=X1,X2,N.
Nothing is printed per session.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

R1_DIR = Path("/home/js/reconhid_claude_workspace/working/drafts/r1")
sys.path.insert(0, str(R1_DIR))
import ops_metrics as OM  # noqa: E402

V2_OUT = OM.V2_OUT
FS_DEFAULT = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05]
RULE_ORDER = ["any", "k2of3", "k3of5"]
NORMAL_KEYS = ("windows", "sessions", "hours", "window_fpr", "rule_window_rate", "events", "fa_per_hour",
               "session_alarm_share")
need = OM.need
_G: dict = {}


def threshold(cal, f):
    return float(np.quantile(np.asarray(cal, np.float64), 1.0 - f, method="higher"))


# ---------------------------------------------------------------------------
# per split rows
# ---------------------------------------------------------------------------
def run_split(split):
    a = _G["args"]
    sdir = Path(a.bmain) / split
    test_p, cal_p = split.removeprefix("test_").split("__cal_")
    idx = np.load(sdir / "private/window_index.npz")
    need(set(np.unique(idx["test_participant"]).tolist()) == {test_p}, "test participant")
    need(set(np.unique(idx["cal_participant"]).tolist()) == {cal_p}, "cal windows not all from the Calibration participant")
    tinfo = {s: OM.normal_session_info(test_p, s) for s in np.unique(idx["test_session"]).tolist()}
    cinfo = {s: OM.normal_session_info(cal_p, s) for s in np.unique(idx["cal_session"]).tolist()}
    wt_test = OM.build_table(idx["test_session"], idx["test_window_id"], idx["test_start_k"], idx["test_end_k"],
                             lambda s: tinfo[s]["state"])
    wt_cal = OM.build_table(idx["cal_session"], idx["cal_window_id"], idx["cal_start_k"], idx["cal_end_k"],
                            lambda s: cinfo[s]["state"])
    wt_af = None
    if a.afinal and "afinal_session" in idx.files:
        sys.path.insert(0, str(OM.CODE_ROOT))
        from transfer import runner as R
        info = R.split_inputs(split)
        a_state = {e["session_id"]: Path(e["state_path"]) for e in info["a_entries"]}
        need(set(np.unique(idx["afinal_session"]).tolist()) <= set(a_state), "A_final sessions vs manifest")
        wt_af = OM.build_table(idx["afinal_session"], idx["afinal_window_id"], idx["afinal_start_k"],
                               idx["afinal_end_k"], lambda s: a_state[s])
    conf = _G.get("conf") or {}
    cidx = None
    if conf and a.conf_index:
        p = Path(a.conf_root) / split / a.conf_index
        if p.is_file():
            cidx = np.load(p)
            for name, c in conf.items():
                need(np.array_equal(cidx[name + "_session"], c["session"]), f"{name}: index order differs from manifest rebuild")
    banks = a.banks or OM.discover_banks(sdir, a.seed)
    rows, checks = [], dict(m0_threshold_checks=0, conf_order_checks_npz=0, conf_missing=[])
    for bank in banks:
        arm = OM.ARM.get(bank, bank.removeprefix("spec__"))
        for tgt in a.targets:
            fp = sdir / bank / tgt / f"seed{a.seed}" / "scores.npz"
            if not fp.is_file():
                continue
            z = np.load(fp)
            cal = np.asarray(z["cal"], np.float64)
            test = np.asarray(z["test"], np.float64)
            need(len(cal) == len(idx["cal_session"]) and len(test) == len(idx["test_session"]), "score/index length")
            need(np.isfinite(cal).all() and np.isfinite(test).all(), "non-finite normal scores")
            thr = {f: threshold(cal, f) for f in a.fs}
            if "thresholds" in z.files:  # runner M0 thresholds must equal the grid quantile (C1)
                for f0, t0 in zip(z["target_fprs"].tolist(), z["thresholds"].tolist()):
                    for f in a.fs:
                        if abs(f - f0) < 1e-12:
                            need(thr[f] == float(t0), "grid threshold != runner M0 threshold")
                            checks["m0_threshold_checks"] += 1
            sets = {}
            if wt_af is not None and "afinal" in z.files:
                v = np.asarray(z["afinal"], np.float64)
                need(len(v) == len(idx["afinal_session"]), "afinal length")
                sets["afinal"] = (v[wt_af.order], wt_af)
            conf_found = False
            if conf:
                cp = Path(a.conf_root) / a.conf_scores.format(split=split, bank=bank, target=tgt)
                if cp.is_file():
                    conf_found = True
                    zc = np.load(cp)
                    for name, c in conf.items():
                        if name + "_session" in zc.files:
                            need(np.array_equal(zc[name + "_session"], c["session"]), f"{name}: npz order differs")
                            checks["conf_order_checks_npz"] += 1
                        else:
                            need(cidx is not None or a.conf_order_by_construction,
                                 f"{name}: no order reference (index file or npz sessions)")
                        v = np.asarray(zc[name], np.float64)
                        need(len(v) == len(c["session"]), f"{name} score length")
                        sets[name] = (v[c["table"].order], c["table"])
                else:
                    checks["conf_missing"].append(f"{bank}/{tgt}")
            s_cal, s_test = cal[wt_cal.order], test[wt_test.order]
            for f in a.fs:
                for rule in a.rules:
                    k, n = OM.RULES[rule]
                    r = dict(split=split, test=test_p, cal=cal_p, bank=bank, arm=arm, target=tgt, f=f, rule=rule,
                             threshold=thr[f], conf_scores_found=conf_found)
                    cm = OM.normal_metrics(s_cal, wt_cal, thr[f], k, n)
                    tm = OM.normal_metrics(s_test, wt_test, thr[f], k, n)
                    for kk in NORMAL_KEYS:
                        r["cal_" + kk] = cm[kk]
                    for kk in NORMAL_KEYS:
                        r["test_" + kk] = tm[kk]
                    am = {}
                    for name, (sv, wt) in sets.items():
                        m = OM.attack_metrics(sv, wt, thr[f], k, n)
                        am[name] = m
                        r[f"{name}_sessions"] = m["sessions"]
                        r[f"{name}_detected"] = m["detected"]
                        r[f"{name}_session_det"] = m["session_det"]
                    for uname, members in _G["unions"].items():
                        if all(mm in am for mm in members):
                            r[f"{uname}_sessions"] = sum(am[mm]["sessions"] for mm in members)
                            r[f"{uname}_detected"] = sum(am[mm]["detected"] for mm in members)
                            r[f"{uname}_session_det"] = float(np.mean([am[mm]["session_det"] for mm in members]))
                    rows.append(r)
    return rows, dict(split=split, **checks)


def compute_rows(a, out):
    import multiprocessing as mp
    import pandas as pd
    root = Path(a.bmain)
    splits = a.splits or sorted(p.parent.parent.name for p in root.glob("test_*/private/window_index.npz"))
    need(splits, "no splits found")
    _G["args"] = a
    _G["unions"] = {u.split("=")[0]: u.split("=")[1].split(",") for u in a.union} if a.conf_root else {}
    if a.conf_root:
        _G["conf"] = OM.build_conf_tables(a.conf_manifest, a.conf_sets)
        print("CONF_TABLES", {k: (v["table"].n_groups, len(v["session"])) for k, v in _G["conf"].items()}, flush=True)
    ctx = mp.get_context("fork")
    with ctx.Pool(min(a.workers, len(splits))) as pool:
        res = pool.map(run_split, splits, chunksize=1)
    df = pd.DataFrame([r for rr, _ in res for r in rr])
    chk = [c for _, c in res]
    return df, chk, splits


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def attack_sets(df):
    s = [c[: -len("_session_det")] for c in df.columns
         if c.endswith("_session_det") and not c.startswith(("cal_", "test_"))]
    return sorted(s, key=lambda x: (x != "afinal", s.index(x)))


def metric_cols(df):
    return (["cal_window_fpr", "cal_fa_per_hour", "cal_events", "test_window_fpr", "test_fa_per_hour", "test_events",
             "test_session_alarm_share"] + [f"{s}_session_det" for s in attack_sets(df)])


def pct_name(c):
    for suf in ("_window_fpr", "_session_alarm_share", "_session_det"):
        if c.endswith(suf):
            return c + "_pct", 100.0
    return c, 1.0


def cand_rank(df, fs, rules):
    """0 = most sensitive: largest f first, then rule order any > k2of3 > k3of5."""
    fo = {f: i for i, f in enumerate(sorted(fs, reverse=True))}
    ro = {r: i for i, r in enumerate(rules)}
    return df.f.map(fo) * len(rules) + df.rule.map(ro)


def macro(per_p, keys, cols, extra_minmax):
    """per_p: one row per participant (+keys). Returns macro rows: mean (NaN skipped) + pmin/pmax."""
    import pandas as pd
    out = []
    for key, g in per_p.groupby(keys, sort=False, dropna=False):
        rec = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        rec["n_participants"] = int(g.test.nunique())
        if "n_splits" in g:
            rec["n_splits"] = int(g.n_splits.sum())
        for c in cols:
            name, sc = pct_name(c)
            v = g[c].to_numpy(float) * sc
            rec[name] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            if c in extra_minmax:
                rec[name + "_pmin"] = float(np.nanmin(v)) if np.isfinite(v).any() else float("nan")
                rec[name + "_pmax"] = float(np.nanmax(v)) if np.isfinite(v).any() else float("nan")
        out.append(rec)
    return pd.DataFrame(out)


def deployable(df, fs, rules, L):
    """Per split x bank x target: index of the chosen row and fallback flag (C5)."""
    keys = ["split", "bank", "target"]
    q = df[df.cal_fa_per_hour <= L]
    sel = {tuple(k): int(v) for k, v in q.groupby(keys).cand_rank.idxmin().items()}
    fb_rank = (len(fs) - 1) * len(rules) + len(rules) - 1  # smallest f, strictest rule
    fbrows = df[df.cand_rank == fb_rank]
    fallback = set()
    for k, i in zip(map(tuple, fbrows[keys].to_numpy().tolist()), fbrows.index):
        if k not in sel:
            sel[k] = int(i)
            fallback.add(k)
    need(len(sel) == df.groupby(keys).ngroups, "deployable selection incomplete")
    return sel, fallback


def oracle(per_p, sets, fs, rules, L):
    """per_p: participant-mean rows per bank x target x f x rule x test (C6)."""
    import pandas as pd
    rows = []
    for (bank, arm, target, test), g in per_p.groupby(["bank", "arm", "target", "test"], sort=False):
        q = g[g.test_fa_per_hour <= L]
        for s in sets:
            col = f"{s}_session_det"
            if not np.isfinite(g[col].to_numpy(float)).any():
                continue  # set not scored for this bank x target (e.g. no dev scores): no oracle row
            rec = dict(fa_limit=L, bank=bank, arm=arm, target=target, set=s, level="participant", participant=test,
                       n_qualifying_points=int(len(q)), n_grid_points=int(len(g)))
            if len(q) == 0 or not np.isfinite(q[col].to_numpy(float)).any():
                rec.update(no_qualifying_point=True, session_det_pct=0.0, chosen_f=np.nan, chosen_rule="",
                           test_fa_per_hour_at_choice=np.nan, cal_fa_per_hour_at_choice=np.nan)
            else:
                mx = q[col].max()
                best = q[q[col] == mx].sort_values("cand_rank").iloc[0]
                rec.update(no_qualifying_point=False, session_det_pct=100.0 * float(mx), chosen_f=float(best.f),
                           chosen_rule=best.rule, test_fa_per_hour_at_choice=float(best.test_fa_per_hour),
                           cal_fa_per_hour_at_choice=float(best.cal_fa_per_hour))
            rows.append(rec)
    part = pd.DataFrame(rows)
    mac = []
    for key, g in part.groupby(["fa_limit", "bank", "arm", "target", "set"], sort=False):
        rec = dict(zip(["fa_limit", "bank", "arm", "target", "set"], key))
        rec.update(level="macro", participant="", n_participants=int(len(g)),
                   n_no_qualifying_point=int(g.no_qualifying_point.sum()),
                   session_det_pct=float(g.session_det_pct.mean()), session_det_pct_pmin=float(g.session_det_pct.min()),
                   session_det_pct_pmax=float(g.session_det_pct.max()),
                   test_fa_per_hour_at_choice=float(g.test_fa_per_hour_at_choice.mean()),
                   chosen_points=";".join(f"{f:g}/{r}:{n}" for (f, r), n in
                                          g[~g.no_qualifying_point].groupby(["chosen_f", "chosen_rule"]).size().items()))
        mac.append(rec)
    return pd.concat([part, pd.DataFrame(mac)], ignore_index=True)


def cmp(name, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both = np.isnan(a) & np.isnan(b)
    d = np.abs(a - b)
    d[both] = 0.0
    return dict(check=name, n=int(len(a)), n_equal=int(np.sum(d == 0)), n_nan_mismatch=int(np.isnan(d).sum()),
                max_abs_diff=float(np.nanmax(d)) if len(d) else float("nan"))


def crosschecks(df, r1_rows):
    import pandas as pd
    res = []
    viol = df.cal_window_fpr > df.f
    res.append(dict(check="cal_window_fpr <= f (all rows)", n=int(len(df)), n_equal=int((~viol).sum()),
                    n_nan_mismatch=0, max_abs_diff=float((df.cal_window_fpr - df.f).clip(lower=0).max())))
    if not r1_rows or not Path(r1_rows).is_file():
        return pd.DataFrame(res)
    R = pd.read_csv(r1_rows, float_precision="round_trip")
    R = R[R.thr_method == "M0"].copy()
    R["f"] = R.target_fpr.round(4)
    d = df.copy()
    d["f"] = d.f.round(4)
    x = d.merge(R, on=["split", "bank", "target", "f", "rule"], suffixes=("", "_r1"))
    res.append(dict(check="R1 M0 rows matched (f in 0.01/0.03/0.05)", n=int(len(R)), n_equal=int(len(x)),
                    n_nan_mismatch=0, max_abs_diff=float("nan")))
    res.append(cmp("R1 threshold", x.threshold, x.threshold_r1))
    for kk in NORMAL_KEYS:
        res.append(cmp(f"R1 normal_{kk} vs test_{kk}", x[f"test_{kk}"], x[f"normal_{kk}"]))
    for s in attack_sets(df):
        if f"{s}_session_det_r1" in x or f"{s}_session_det" in R:
            for kk in ("sessions", "detected", "session_det"):
                res.append(cmp(f"R1 {s}_{kk}", x[f"{s}_{kk}"], x[f"{s}_{kk}_r1"]))
    # Calibration side of participant p == R1 Test-normal side of p (same sessions)
    cal_p = df.groupby("cal")[["cal_windows", "cal_sessions", "cal_hours"]].agg(["min", "max"])
    r1_p = R.groupby("test")[["normal_windows", "normal_sessions", "normal_hours"]].agg(["min", "max"])
    jp = sorted(set(cal_p.index) & set(r1_p.index))
    for a_, b_ in (("cal_windows", "normal_windows"), ("cal_sessions", "normal_sessions"), ("cal_hours", "normal_hours")):
        res.append(cmp(f"cal {a_} (min/max over rows) of p vs R1 {b_} of p as Test",
                       np.r_[cal_p.loc[jp, (a_, "min")], cal_p.loc[jp, (a_, "max")]],
                       np.r_[r1_p.loc[jp, (b_, "min")], r1_p.loc[jp, (b_, "max")]]))
    return pd.DataFrame(res)


def aggregate(a, out, df=None):
    import pandas as pd
    if df is None:
        df = pd.read_csv(out / "CURVE_ROWS.csv", float_precision="round_trip")
    fs, rules = a.fs, a.rules
    df = df.reset_index(drop=True)
    df["row_id"] = np.arange(len(df))
    df["cand_rank"] = cand_rank(df, fs, rules)
    sets = attack_sets(df)
    mcols = metric_cols(df)
    # ---- deployable choice flags into rows ----
    sels = {}
    for L in a.fa_limits:
        tag = f"L{L:g}"
        sel, fb = deployable(df, fs, rules, L)
        sels[L] = (sel, fb)
        df[f"deploy_{tag}"] = False
        df.loc[list(sel.values()), f"deploy_{tag}"] = True
        df[f"deploy_{tag}_fallback"] = False
        if fb:
            df.loc[[sel[k] for k in fb], f"deploy_{tag}_fallback"] = True
    df.drop(columns=["row_id", "cand_rank"]).to_csv(out / "CURVE_ROWS.csv", index=False, float_format="%.17g")
    # ---- participant curves and arms ----
    gk = ["bank", "arm", "target", "f", "rule"]
    per_p = df.groupby(gk + ["test"], sort=False)[mcols].mean().reset_index()
    per_p = per_p.merge(df.groupby(gk + ["test"], sort=False).split.nunique().rename("n_splits").reset_index(),
                        on=gk + ["test"])
    per_p["cand_rank"] = cand_rank(per_p, fs, rules)
    pp = per_p.drop(columns="cand_rank").copy()
    for c in mcols:
        name, sc = pct_name(c)
        if name != c:
            pp[name] = pp[c] * sc
            pp = pp.drop(columns=c)
    pp.rename(columns={"test": "participant"}).to_csv(out / "CURVE_PARTICIPANT.csv", index=False, float_format="%.6g")
    mm = {"cal_fa_per_hour", "test_fa_per_hour", "test_window_fpr"} | {f"{s}_session_det" for s in sets}
    arms = macro(per_p, gk, mcols, mm)
    arms.to_csv(out / "CURVE_ARMS.csv", index=False, float_format="%.6g")
    # ---- (i) deployable ----
    drows = []
    for L, (sel, fb) in sels.items():
        ch = df.loc[list(sel.values())].copy()
        ch["fallback"] = ch[f"deploy_L{L:g}_fallback"]
        pk = ["bank", "arm", "target", "test"]
        pp_ = ch.groupby(pk, sort=False)[mcols].mean().reset_index()
        cnt = ch.groupby(pk, sort=False).agg(n_splits=("split", "nunique"), n_fallback=("fallback", "sum"))
        fc = ch.groupby(pk, sort=False).f.apply(lambda v: ";".join(f"{f:g}:{n}" for f, n in sorted(v.value_counts().items())))
        rc = ch.groupby(pk, sort=False).rule.apply(lambda v: ";".join(f"{r}:{v.eq(r).sum()}" for r in rules if v.eq(r).any()))
        pp_ = pp_.merge(cnt.reset_index(), on=pk).merge(fc.rename("chosen_f_counts").reset_index(), on=pk) \
            .merge(rc.rename("chosen_rule_counts").reset_index(), on=pk)
        part = pp_.copy()
        for c in mcols:
            name, sc = pct_name(c)
            part[name] = part[c] * sc
            if name != c:
                part = part.drop(columns=c)
        part.insert(0, "fa_limit", L)
        part.insert(4, "level", "participant")
        part = part.rename(columns={"test": "participant"})
        part["n_participants"] = 1
        mac = macro(pp_, ["bank", "arm", "target"], mcols, mm)
        nfb = ch.groupby(["bank", "target"], sort=False).fallback.sum()
        fcm = ch.groupby(["bank", "target"], sort=False).f.apply(
            lambda v: ";".join(f"{f:g}:{n}" for f, n in sorted(v.value_counts().items())))
        rcm = ch.groupby(["bank", "target"], sort=False).rule.apply(
            lambda v: ";".join(f"{r}:{v.eq(r).sum()}" for r in rules if v.eq(r).any()))
        mac["n_fallback"] = [int(nfb.loc[(b, t)]) for b, t in zip(mac.bank, mac.target)]
        mac["chosen_f_counts"] = [fcm.loc[(b, t)] for b, t in zip(mac.bank, mac.target)]
        mac["chosen_rule_counts"] = [rcm.loc[(b, t)] for b, t in zip(mac.bank, mac.target)]
        mac.insert(0, "fa_limit", L)
        mac["level"] = "macro"
        mac["participant"] = ""
        drows += [part, mac]
    dep = pd.concat(drows, ignore_index=True)
    lead = ["fa_limit", "bank", "arm", "target", "level", "participant", "n_participants", "n_splits", "n_fallback",
            "chosen_f_counts", "chosen_rule_counts"]
    dep = dep[lead + [c for c in dep.columns if c not in lead]]
    dep.to_csv(out / "SUMMARY_DEPLOYABLE.csv", index=False, float_format="%.6g")
    # ---- (ii) oracle ----
    orc = pd.concat([oracle(per_p, sets, fs, rules, L) for L in a.fa_limits], ignore_index=True)
    orc.to_csv(out / "SUMMARY_ORACLE.csv", index=False, float_format="%.6g")
    # ---- headline ----
    tmap = {"random_forest": "RF", "xgboost": "XGB", "mlp": "MLP"}
    head = []
    for L in a.fa_limits:
        for arm in a.headline_arms:
            for tg in a.targets:
                q = dep[(dep.fa_limit == L) & (dep.arm == arm) & (dep.target == tg) & (dep.level == "macro")]
                if q.empty:
                    continue
                q = q.iloc[0]
                rec = dict(fa_limit=L, arm=arm, target=tmap.get(tg, tg), deploy_cal_fa_h=q.cal_fa_per_hour,
                           deploy_test_fa_h=q.test_fa_per_hour, deploy_test_fa_h_pmin=q.test_fa_per_hour_pmin,
                           deploy_test_fa_h_pmax=q.test_fa_per_hour_pmax, deploy_test_wfpr_pct=q.test_window_fpr_pct,
                           deploy_n_fallback=int(q.n_fallback), deploy_f_counts=q.chosen_f_counts,
                           deploy_rule_counts=q.chosen_rule_counts)
                for s in sets:
                    rec[f"deploy_{s}_pct"] = q[f"{s}_session_det_pct"]
                for s in sets:
                    o = orc[(orc.fa_limit == L) & (orc.arm == arm) & (orc.target == tg) & (orc.set == s) &
                            (orc.level == "macro")]
                    if o.empty:
                        continue
                    o = o.iloc[0]
                    rec[f"oracle_{s}_pct"] = o.session_det_pct
                    if s in ("afinal", "P", "X2"):
                        rec[f"oracle_{s}_noqual"] = int(o.n_no_qualifying_point)
                        rec[f"oracle_{s}_test_fa_h"] = o.test_fa_per_hour_at_choice
                head.append(rec)
    pd.DataFrame(head).to_csv(out / "HEADLINE.csv", index=False, float_format="%.6g")
    cc = crosschecks(df.drop(columns=["row_id", "cand_rank"]), a.r1_rows)
    cc.to_csv(out / "CURVE_CROSSCHECK.csv", index=False, float_format="%.6g")
    print(cc.to_string(), flush=True)
    return df, arms, dep, orc


# ---------------------------------------------------------------------------
# selftest of the selection logic (synthetic)
# ---------------------------------------------------------------------------
def _selftest_selection():
    import pandas as pd
    fs, rules = [0.001, 0.01, 0.05], ["any", "k2of3", "k3of5"]
    rec = []
    # split A: cal FA/h decreasing with f and rule; only f=0.01/k3of5 and f=0.001/* qualify at L=1
    calA = {(0.05, "any"): 9, (0.05, "k2of3"): 5, (0.05, "k3of5"): 3, (0.01, "any"): 2, (0.01, "k2of3"): 1.5,
            (0.01, "k3of5"): 1.0, (0.001, "any"): 0.5, (0.001, "k2of3"): 0.2, (0.001, "k3of5"): 0.0}
    calB = {k: 10.0 for k in calA}  # nothing qualifies -> fallback 0.001/k3of5
    for sp, cmap in (("A", calA), ("B", calB)):
        for (f, r), c in cmap.items():
            rec.append(dict(split=sp, test="p1", bank="b", arm="b", target="t", f=f, rule=r, cal_fa_per_hour=c,
                            test_fa_per_hour=c * 2, afinal_session_det=f * 10 + {"any": 0.3, "k2of3": 0.2, "k3of5": 0.1}[r]))
    df = pd.DataFrame(rec)
    df["row_id"] = np.arange(len(df))
    df["cand_rank"] = cand_rank(df, fs, rules)
    sel, fb = deployable(df, fs, rules, 1.0)
    ra, rb = df.loc[sel[("A", "b", "t")]], df.loc[sel[("B", "b", "t")]]
    need((ra.f, ra.rule) == (0.01, "k3of5") and ("A", "b", "t") not in fb, "deployable A")
    need((rb.f, rb.rule) == (0.001, "k3of5") and ("B", "b", "t") in fb, "deployable B fallback")
    sel2, _ = deployable(df, fs, rules, 2.0)
    need(tuple(df.loc[sel2[("A", "b", "t")], ["f", "rule"]]) == (0.01, "any"), "deployable A L2")
    per_p = df.groupby(["bank", "arm", "target", "f", "rule", "test"], sort=False)[
        ["cal_fa_per_hour", "test_fa_per_hour", "afinal_session_det"]].mean().reset_index()
    per_p["cand_rank"] = cand_rank(per_p, fs, rules)
    o = oracle(per_p, ["afinal"], fs, rules, 2.0)
    # participant mean test FA/h: (2c_A + 20)/2 >= 10 everywhere -> no qualifying point
    need(bool(o.iloc[0].no_qualifying_point) and o.iloc[0].session_det_pct == 0.0, "oracle no point")
    o = oracle(per_p, ["afinal"], fs, rules, 20.0)
    # qualifying: mean (2cA+20)/2 <= 20 <=> cA <= 10 -> all; max det = f=0.05 any
    need(o.iloc[0].chosen_f == 0.05 and o.iloc[0].chosen_rule == "any", "oracle max")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=["rows", "aggregate", "all"], default="all")
    ap.add_argument("--bmain", default=str(V2_OUT / "B_MAIN"), help="runner score root")
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--banks", nargs="*", default=None, help="bank dirs (default: discovered per split)")
    ap.add_argument("--targets", nargs="+", default=["random_forest", "xgboost", "mlp"])
    ap.add_argument("--fs", nargs="+", type=float, default=FS_DEFAULT)
    ap.add_argument("--rules", nargs="+", default=RULE_ORDER, help="in sensitivity order (most sensitive first)")
    ap.add_argument("--fa-limits", nargs="+", type=float, default=[1.0, 2.0])
    ap.add_argument("--no-afinal", dest="afinal", action="store_false")
    ap.add_argument("--conf-root", default=str(V2_OUT / "D3_CONF"), help="'' to skip attack sets from a manifest")
    ap.add_argument("--conf-manifest", default=str(V2_OUT / "D1_CONF/A_CONF_MANIFEST.json"))
    ap.add_argument("--conf-sets", nargs="+", default=["X1", "X2", "N", "R"])
    ap.add_argument("--conf-index", default="private/index.npz", help="per-split order reference ('' = none)")
    ap.add_argument("--conf-scores", default="{split}/{bank}/{target}/scores_conf.npz")
    ap.add_argument("--conf-order-by-construction", action="store_true",
                    help="accept score files without an order reference when they were written by a scorer that "
                         "builds the set order with FeatureV2WindowDataset.from_paths over the same manifest "
                         "(r5/score_dev.py, d3/score_conf.py); lengths are still checked")
    ap.add_argument("--union", nargs="*", default=["P=X1,X2,N"], help="set-equal unions NAME=A,B,...")
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--r1-rows", default=str(V2_OUT / "R1_OPS/R1_ROWS.csv"), help="'' to skip R1 cross-check")
    ap.add_argument("--headline-arms", nargs="+", default=["RR", "GG", "SMIX", "STAT960", "H_GG"])
    a = ap.parse_args()
    need(all(r in OM.RULES for r in a.rules), "unknown rule")
    a.fs = sorted(set(a.fs))
    OM._selftest_strict()
    _selftest_selection()
    print("SELFTEST_PASS", flush=True)
    out = Path(a.out).resolve()
    need(out.is_relative_to(V2_OUT.resolve()), "out must be inside the V2 output root")
    import shutil
    need(shutil.disk_usage(out.parent).free / 1e9 >= 21, "free space < 21 GB")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    df = None
    if a.stage in ("rows", "all"):
        df, chk, splits = compute_rows(a, out)
        df.to_csv(out / "CURVE_ROWS.csv", index=False, float_format="%.17g")
        meta = dict(splits=len(splits), rows=len(df), seconds_rows=round(time.monotonic() - t0, 1),
                    git_head=OM.git_head(), script_sha256=OM.sha256(__file__),
                    ops_metrics_sha256=OM.sha256(R1_DIR / "ops_metrics.py"),
                    deviations_sha256=OM.sha256(out / "DEVIATIONS.md") if (out / "DEVIATIONS.md").is_file() else None,
                    m0_threshold_checks=int(sum(c["m0_threshold_checks"] for c in chk)),
                    conf_order_checks_npz=int(sum(c["conf_order_checks_npz"] for c in chk)),
                    conf_scores_missing={c["split"]: c["conf_missing"] for c in chk if c["conf_missing"]},
                    args=vars(a))
        (out / "_RUN_META.json").write_text(json.dumps(meta, indent=1) + "\n")
        print("CURVE_ROWS", len(df), "splits", len(splits), "sec", meta["seconds_rows"],
              "m0_checks", meta["m0_threshold_checks"], flush=True)
    if a.stage in ("aggregate", "all"):
        aggregate(a, out, df)
        print("AGGREGATE_DONE sec", round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
