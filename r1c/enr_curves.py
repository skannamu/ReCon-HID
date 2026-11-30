#!/usr/bin/env python3
"""R1c operating curves with the per-user ENROLMENT threshold (JISA v2, step R1c).

Definition: step brief; operationalisations R1C_ENR_CURVES/DEVIATIONS.md (written first).
Per split x bank x target x f x rule: thr = quantile(1 - f, 'higher') of the Test participant's
enrolment-window scores (R1 ENR split); enrolment-portion FA/h (in-sample), ENR-test-portion FA/h and
window FPR, and session detection of A_final, A_conf X1, X2, N, R and P against that threshold.
Deployable summary from the enrolment-portion FA/h. Metric primitives: drafts/r1/ops_metrics.py;
selection / macro helpers: drafts/r1b/curves.py (both imported unchanged).

Run (CPU): source jisa_v2_code/run_env.sh; $JV2_PY enr_curves.py --out <dir> [--workers 36]
Other roots: same CLI as drafts/r1b/curves.py (--bmain, --banks, --conf-root, --conf-scores, ...).
Nothing is printed per session.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/drafts/r1b")
import curves as C  # noqa: E402  (also puts drafts/r1 on sys.path)

OM = C.OM
need = OM.need
NORMAL_KEYS = C.NORMAL_KEYS
_G: dict = {}
_REL: dict = {}


def releases(path):
    """press / release arrays of a session (keystroke order), for enrolment-prefix hours (E2)."""
    path = str(path)
    if path not in _REL:
        import pandas as pd
        d = pd.read_csv(path, usecols=["keystroke_index", "press_timestamp_ns", "release_timestamp_ns"])
        k = d["keystroke_index"].to_numpy()
        need(np.array_equal(k, np.arange(k[0], k[0] + len(k))), "state keystroke_index not consecutive")
        _REL[path] = (int(k[0]), d["press_timestamp_ns"].to_numpy(np.int64), d["release_timestamp_ns"].to_numpy(np.int64))
    return _REL[path]


def run_split(split):
    a = _G["args"]
    sdir = Path(a.bmain) / split
    test_p, cal_p = split.removeprefix("test_").split("__cal_")
    idx = np.load(sdir / "private/window_index.npz")
    need(set(np.unique(idx["test_participant"]).tolist()) == {test_p}, "test participant")
    tses = idx["test_session"]
    ninfo = {s: OM.normal_session_info(test_p, s) for s in np.unique(tses).tolist()}
    spath = lambda s: ninfo[s]["state"]  # noqa: E731
    enrol, etest, einfo = OM.enrollment_split(
        tses, idx["test_start_k"], idx["test_end_k"], chrono_key=lambda s: ninfo[s]["wall"],
        n_keys_of=lambda s: OM.load_state(spath(s))["n_keys"], k0_of=lambda s: OM.load_state(spath(s))["k0"])
    args4 = (tses, idx["test_window_id"], idx["test_start_k"], idx["test_end_k"], spath)
    wt_et = OM.build_table(*args4, idx=np.flatnonzero(etest))
    wt_en = OM.build_table(*args4, idx=np.flatnonzero(enrol))
    if einfo["mode"] == "keystrokes":  # E2: enrolment-prefix hours
        hrs = np.empty(wt_en.n_groups)
        for g, s in enumerate(wt_en.session):
            k0, press, rel = releases(spath(s))
            B = einfo["boundaries"][s]
            need(k0 == wt_en.k0[g] and B <= len(press), "enrolment boundary")
            hrs[g] = (rel[:B].max() - press[:B].min()) / 3.6e12
        wt_en.hours = hrs
    enrol_ix = np.flatnonzero(enrol)
    wt_all = OM.build_table(*args4)
    info_rec = dict(split=split, test=test_p, mode=einfo["mode"], enrol_windows=int(enrol.sum()),
                    test_windows=int(etest.sum()), enr_test_hours=float(wt_et.hours.sum()),
                    enrol_hours=float(wt_en.hours.sum()), all_test_hours=float(wt_all.hours.sum()))
    # attack sets (as R1 / R1b)
    wt_af = None
    if a.afinal and "afinal_session" in idx.files:
        sys.path.insert(0, str(OM.CODE_ROOT))
        from transfer import runner as R
        ainfo = R.split_inputs(split)
        a_state = {e["session_id"]: Path(e["state_path"]) for e in ainfo["a_entries"]}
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
                need(np.array_equal(cidx[name + "_session"], c["session"]), f"{name}: index order differs")
    banks = a.banks or OM.discover_banks(sdir, a.seed)
    rows, missing = [], []
    for bank in banks:
        arm = OM.ARM.get(bank, bank.removeprefix("spec__"))
        for tgt in a.targets:
            fp = sdir / bank / tgt / f"seed{a.seed}" / "scores.npz"
            if not fp.is_file():
                continue
            z = np.load(fp)
            test = np.asarray(z["test"], np.float64)
            need(len(test) == len(tses) and np.isfinite(test).all(), "test scores")
            thr = {f: OM.enr_threshold(test[enrol_ix], f) for f in a.fs}
            sets = {}
            if wt_af is not None and "afinal" in z.files:
                v = np.asarray(z["afinal"], np.float64)
                need(len(v) == len(idx["afinal_session"]), "afinal length")
                sets["afinal"] = (v[wt_af.order], wt_af)
            found = False
            if conf:
                cp = Path(a.conf_root) / a.conf_scores.format(split=split, bank=bank, target=tgt)
                if cp.is_file():
                    found = True
                    zc = np.load(cp)
                    for name, c in conf.items():
                        if name + "_session" in zc.files:
                            need(np.array_equal(zc[name + "_session"], c["session"]), f"{name}: npz order differs")
                        else:
                            need(cidx is not None or a.conf_order_by_construction, f"{name}: no order reference")
                        v = np.asarray(zc[name], np.float64)
                        need(len(v) == len(c["session"]), f"{name} score length")
                        sets[name] = (v[c["table"].order], c["table"])
                else:
                    missing.append(f"{bank}/{tgt}")
            s_en, s_et = test[wt_en.order], test[wt_et.order]
            for f in a.fs:
                for rule in a.rules:
                    k, n = OM.RULES[rule]
                    r = dict(split=split, test=test_p, cal=cal_p, bank=bank, arm=arm, target=tgt, f=f, rule=rule,
                             threshold=thr[f], enr_mode=einfo["mode"], conf_scores_found=found)
                    em = OM.normal_metrics(s_en, wt_en, thr[f], k, n)
                    tm = OM.normal_metrics(s_et, wt_et, thr[f], k, n)
                    for kk in NORMAL_KEYS:
                        r["enr_" + kk] = em[kk]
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
    info_rec["conf_missing"] = missing
    return rows, info_rec


def metric_cols(df):
    return (["enr_window_fpr", "enr_fa_per_hour", "enr_events", "enr_hours", "test_window_fpr", "test_fa_per_hour",
             "test_events", "test_hours", "test_session_alarm_share"] + [f"{s}_session_det" for s in C.attack_sets(df)])


def crosschecks(df, info, r1_dir):
    import pandas as pd
    res = []
    if not r1_dir or not (Path(r1_dir) / "R1_ROWS.csv").is_file():
        return pd.DataFrame(res)
    R = pd.read_csv(Path(r1_dir) / "R1_ROWS.csv", float_precision="round_trip")
    R = R[R.thr_method == "ENR"].copy()
    R["f"] = R.target_fpr.round(4)
    d = df.copy()
    d["f"] = d.f.round(4)
    x = d.merge(R, on=["split", "bank", "target", "f", "rule"], suffixes=("", "_r1"))
    res.append(dict(check="R1 ENR rows matched (f in 0.01/0.03/0.05)", n=int(len(R)), n_equal=int(len(x)),
                    n_nan_mismatch=0, max_abs_diff=float("nan")))
    res.append(C.cmp("R1 ENR threshold", x.threshold, x.threshold_r1))
    for kk in NORMAL_KEYS:
        res.append(C.cmp(f"R1 normal_{kk} (enr_test scope) vs test_{kk}", x[f"test_{kk}"], x[f"normal_{kk}"]))
    for s in C.attack_sets(df):
        for kk in ("sessions", "detected", "session_det"):
            res.append(C.cmp(f"R1 {s}_{kk}", x[f"{s}_{kk}"], x[f"{s}_{kk}_r1"]))
    p = Path(r1_dir) / "_ENR_SPLIT.json"
    if p.is_file():
        e = {r["split"]: r for r in json.loads(p.read_text())}
        I = pd.DataFrame(info)
        for a_, b_ in (("enrol_windows", "enrol_windows"), ("test_windows", "test_windows"),
                       ("enr_test_hours", "enr_test_hours"), ("all_test_hours", "all_test_hours")):
            res.append(C.cmp(f"_ENR_SPLIT {b_} vs {a_}", I[a_], [e[s][b_] for s in I.split]))
        s6 = I[I["mode"] == "sessions"]
        v = (s6.enrol_hours + s6.enr_test_hours - s6.all_test_hours).abs()
        res.append(dict(check="sessions mode: enrol_hours + enr_test_hours == all_test_hours (abs diff <= 1e-12)",
                        n=int(len(s6)), n_equal=int((v <= 1e-12).sum()), n_nan_mismatch=0, max_abs_diff=float(v.max())))
        # enrolment-portion columns constant over bank/target/f/rule within a split
        c = df.groupby("split")[["enr_windows", "enr_hours", "enr_sessions"]].nunique().max().max()
        res.append(dict(check="enr_windows/hours/sessions constant within split", n=int(df.split.nunique()),
                        n_equal=int((df.groupby("split")[["enr_windows", "enr_hours", "enr_sessions"]].nunique() == 1)
                                    .all(axis=1).sum()), n_nan_mismatch=0, max_abs_diff=float(c - 1)))
        h = df.groupby("split").enr_hours.first()
        res.append(C.cmp("rows enr_hours vs per-split enrol_hours", h.loc[I.split].to_numpy(), I.enrol_hours))
    return pd.DataFrame(res)


def aggregate(a, out, df, info):
    import pandas as pd
    fs, rules = a.fs, a.rules
    df = df.reset_index(drop=True)
    df["cand_rank"] = C.cand_rank(df, fs, rules)
    sets = C.attack_sets(df)
    mcols = metric_cols(df)
    sels = {}
    for L in a.fa_limits:
        tag = f"L{L:g}"
        sel, fb = C.deployable(df.assign(cal_fa_per_hour=df.enr_fa_per_hour), fs, rules, L)
        sels[L] = sel
        df[f"deploy_{tag}"] = False
        df.loc[list(sel.values()), f"deploy_{tag}"] = True
        df[f"deploy_{tag}_fallback"] = False
        if fb:
            df.loc[[sel[k] for k in fb], f"deploy_{tag}_fallback"] = True
    df.drop(columns=["cand_rank"]).to_csv(out / "CURVE_ROWS.csv", index=False, float_format="%.17g")
    gk = ["bank", "arm", "target", "f", "rule"]
    per_p = df.groupby(gk + ["test"], sort=False)[mcols].mean().reset_index()
    per_p = per_p.merge(df.groupby(gk + ["test"], sort=False).split.nunique().rename("n_splits").reset_index(),
                        on=gk + ["test"])
    pp = per_p.copy()
    for c in mcols:
        name, sc = C.pct_name(c)
        if name != c:
            pp[name] = pp[c] * sc
            pp = pp.drop(columns=c)
    pp.rename(columns={"test": "participant"}).to_csv(out / "CURVE_PARTICIPANT.csv", index=False, float_format="%.6g")
    mm = {"enr_fa_per_hour", "test_fa_per_hour", "test_window_fpr"} | {f"{s}_session_det" for s in sets}
    arms = C.macro(per_p, gk, mcols, mm)
    arms.to_csv(out / "CURVE_ARMS.csv", index=False, float_format="%.6g")
    drows = []
    for L, sel in sels.items():
        ch = df.loc[list(sel.values())].copy()
        ch["fallback"] = ch[f"deploy_L{L:g}_fallback"]
        pk = ["bank", "arm", "target", "test"]
        cnt = lambda gg: (gg.f.apply(lambda v: ";".join(f"{f:g}:{n}" for f, n in sorted(v.value_counts().items()))),  # noqa: E731
                          gg.rule.apply(lambda v: ";".join(f"{r}:{v.eq(r).sum()}" for r in rules if v.eq(r).any())))
        pp_ = ch.groupby(pk, sort=False)[mcols].mean().reset_index()
        c1 = ch.groupby(pk, sort=False).agg(n_splits=("split", "nunique"), n_fallback=("fallback", "sum")).reset_index()
        fcp, rcp = cnt(ch.groupby(pk, sort=False))
        pp_ = pp_.merge(c1, on=pk).merge(fcp.rename("chosen_f_counts").reset_index(), on=pk) \
            .merge(rcp.rename("chosen_rule_counts").reset_index(), on=pk)
        part = pp_.copy()
        for c in mcols:
            name, sc = C.pct_name(c)
            part[name] = part[c] * sc
            if name != c:
                part = part.drop(columns=c)
        part.insert(0, "fa_limit", L)
        part.insert(4, "level", "participant")
        part = part.rename(columns={"test": "participant"})
        part["n_participants"] = 1
        mac = C.macro(pp_, ["bank", "arm", "target"], mcols, mm)
        gb = ch.groupby(["bank", "target"], sort=False)
        nfb = gb.fallback.sum()
        fcm, rcm = cnt(gb)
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
    tmap = {"random_forest": "RF", "xgboost": "XGB", "mlp": "MLP"}
    head = []
    for L in a.fa_limits:
        for arm in a.headline_arms:
            for tg in a.targets:
                q = dep[(dep.fa_limit == L) & (dep.arm == arm) & (dep.target == tg) & (dep.level == "macro")]
                if q.empty:
                    continue
                q = q.iloc[0]
                rec = dict(fa_limit=L, arm=arm, target=tmap.get(tg, tg), deploy_enr_fa_h=q.enr_fa_per_hour,
                           deploy_test_fa_h=q.test_fa_per_hour, deploy_test_fa_h_pmin=q.test_fa_per_hour_pmin,
                           deploy_test_fa_h_pmax=q.test_fa_per_hour_pmax, deploy_test_wfpr_pct=q.test_window_fpr_pct,
                           deploy_n_fallback=int(q.n_fallback), deploy_f_counts=q.chosen_f_counts,
                           deploy_rule_counts=q.chosen_rule_counts)
                for s in sets:
                    rec[f"deploy_{s}_pct"] = q[f"{s}_session_det_pct"]
                head.append(rec)
    pd.DataFrame(head).to_csv(out / "HEADLINE.csv", index=False, float_format="%.6g")
    pd.DataFrame([{k: v for k, v in r.items() if k != "conf_missing"} for r in info]) \
        .to_csv(out / "_ENR_PORTIONS.csv", index=False, float_format="%.17g")
    cc = crosschecks(df.drop(columns=["cand_rank"]), info, a.r1_dir)
    cc.to_csv(out / "CURVE_CROSSCHECK.csv", index=False, float_format="%.6g")
    print(cc.to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bmain", default=str(OM.V2_OUT / "B_MAIN"))
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--banks", nargs="*", default=None)
    ap.add_argument("--targets", nargs="+", default=["random_forest", "xgboost", "mlp"])
    ap.add_argument("--fs", nargs="+", type=float, default=C.FS_DEFAULT)
    ap.add_argument("--rules", nargs="+", default=C.RULE_ORDER)
    ap.add_argument("--fa-limits", nargs="+", type=float, default=[1.0, 2.0])
    ap.add_argument("--no-afinal", dest="afinal", action="store_false")
    ap.add_argument("--conf-root", default=str(OM.V2_OUT / "D3_CONF"))
    ap.add_argument("--conf-manifest", default=str(OM.V2_OUT / "D1_CONF/A_CONF_MANIFEST.json"))
    ap.add_argument("--conf-sets", nargs="+", default=["X1", "X2", "N", "R"])
    ap.add_argument("--conf-index", default="private/index.npz")
    ap.add_argument("--conf-scores", default="{split}/{bank}/{target}/scores_conf.npz")
    ap.add_argument("--conf-order-by-construction", action="store_true")
    ap.add_argument("--union", nargs="*", default=["P=X1,X2,N"])
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--r1-dir", default=str(OM.V2_OUT / "R1_OPS"), help="'' to skip R1 cross-checks")
    ap.add_argument("--headline-arms", nargs="+", default=["RR", "GG", "SMIX", "STAT960", "H_GG"])
    a = ap.parse_args()
    need(all(r in OM.RULES for r in a.rules), "unknown rule")
    a.fs = sorted(set(a.fs))
    OM._selftest_strict()
    C._selftest_selection()
    print("SELFTEST_PASS", flush=True)
    out = Path(a.out).resolve()
    need(out.is_relative_to(OM.V2_OUT.resolve()), "out must be inside the V2 output root")
    import shutil
    need(shutil.disk_usage(out.parent).free / 1e9 >= 21, "free space < 21 GB")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    import multiprocessing as mp
    import pandas as pd
    root = Path(a.bmain)
    splits = a.splits or sorted(p.parent.parent.name for p in root.glob("test_*/private/window_index.npz"))
    _G["args"] = a
    _G["unions"] = {u.split("=")[0]: u.split("=")[1].split(",") for u in a.union} if a.conf_root else {}
    if a.conf_root:
        _G["conf"] = OM.build_conf_tables(a.conf_manifest, a.conf_sets)
    with mp.get_context("fork").Pool(min(a.workers, len(splits))) as pool:
        res = pool.map(run_split, splits, chunksize=1)
    df = pd.DataFrame([r for rr, _ in res for r in rr])
    info = [i for _, i in res]
    meta = dict(splits=len(splits), rows=len(df), seconds_rows=round(time.monotonic() - t0, 1),
                git_head=OM.git_head(), script_sha256=OM.sha256(__file__),
                curves_sha256=OM.sha256(Path(C.__file__)), ops_metrics_sha256=OM.sha256(C.R1_DIR / "ops_metrics.py"),
                deviations_sha256=OM.sha256(out / "DEVIATIONS.md") if (out / "DEVIATIONS.md").is_file() else None,
                conf_scores_missing={i["split"]: i["conf_missing"] for i in info if i["conf_missing"]}, args=vars(a))
    (out / "_RUN_META.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("CURVE_ROWS", len(df), "splits", len(splits), "sec", meta["seconds_rows"], flush=True)
    aggregate(a, out, df, info)
    print("AGGREGATE_DONE sec", round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
