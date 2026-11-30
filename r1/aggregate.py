#!/usr/bin/env python3
"""R1 aggregation: participant-macro arm table, cross-checks against existing project metrics,
summary JSON. Reads R1_OPS/R1_ROWS.csv (from ops_metrics.py); writes R1_ARMS.csv, R1_CROSSCHECK.csv,
R1_SUMMARY.json into the same directory. Point --rows/--out elsewhere for new score roots;
cross-check sources that do not exist are skipped."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

V2_OUT = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
KEYS = ["bank", "arm", "target", "thr_method", "target_fpr", "rule"]
SET_METRICS = {  # out name -> (row column suffix, scale)
    "session_det_pct": ("session_det", 100), "delay_keys_median": ("delay_keys_median", 1),
    "delay_keys_p90": ("delay_keys_p90", 1), "delay_sec_median": ("delay_sec_median", 1),
    "delay_sec_p90": ("delay_sec_p90", 1), "window_tpr_pct": ("window_tpr", 100),
    "rule_window_rate_attack_pct": ("rule_window_rate", 100), "events_per_attack_session": ("events_per_session", 1)}
NORMAL_METRICS = {
    "fa_per_hour": ("normal_fa_per_hour", 1), "window_fpr_pct": ("normal_window_fpr", 100),
    "rule_window_rate_normal_pct": ("normal_rule_window_rate", 100),
    "normal_session_alarm_pct": ("normal_session_alarm_share", 100),
    "fa_per_hour_enrscope": ("normal_fa_per_hour_enrscope", 1),
    "window_fpr_enrscope_pct": ("normal_window_fpr_enrscope", 100)}


def set_names(df):
    """attack sets present in R1_ROWS (columns '<set>_session_det'), afinal first."""
    s = [c[: -len("_session_det")] for c in df.columns if c.endswith("_session_det") and not c.startswith("normal_")]
    return sorted(s, key=lambda x: (x != "afinal", s.index(x)))


def macro_table(df):
    """participant macro: mean over splits per Test participant (NaN skipped), then mean over participants."""
    out = []
    targets = sorted(df.target.unique())
    combo = [(t,) for t in targets]
    if {"random_forest", "xgboost"} <= set(targets):
        combo.append(("random_forest", "xgboost"))
    for s in set_names(df):
        cols = {k: f"{s}_{v[0]}" for k, v in SET_METRICS.items()} | {k: v[0] for k, v in NORMAL_METRICS.items()}
        scale = {k: v[1] for k, v in (SET_METRICS | NORMAL_METRICS).items()}
        sub = df[["split", "test"] + KEYS + list(dict.fromkeys(cols.values()))]
        sub = sub[sub[f"{s}_session_det"].notna()]
        per_p = sub.groupby(KEYS + ["test"], dropna=False)[list(dict.fromkeys(cols.values()))].mean().reset_index()
        nsplit = sub.groupby(KEYS + ["test"])["split"].nunique().rename("n_splits").reset_index()
        nodet = sub.assign(nd=sub[f"{s}_delay_keys_median"].isna()).groupby(KEYS + ["test"])["nd"].sum() \
            .rename("n_nodet").reset_index()
        per_p = per_p.merge(nsplit, on=KEYS + ["test"]).merge(nodet, on=KEYS + ["test"])
        for tg in combo:
            q = per_p[per_p.target.isin(tg)]
            if len(tg) > 1:
                # each participant: mean of the targets' participant means
                cnt = q.groupby([k for k in KEYS if k != "target"] + ["test"]).target.nunique()
                q = q.groupby([k for k in KEYS if k != "target"] + ["test"]).mean(numeric_only=True).reset_index()
                q = q.merge(cnt.rename("n_t").reset_index(), on=[k for k in KEYS if k != "target"] + ["test"])
                q = q[q.n_t == len(tg)].drop(columns="n_t")
                q["target"] = "+".join(("RF", "XGB"))
            for key, g in q.groupby([k for k in KEYS if k != "target"]):
                rec = dict(zip([k for k in KEYS if k != "target"], key))
                rec = dict(bank=rec["bank"], arm=rec["arm"], target=g.target.iloc[0], set=s,
                           thr_method=rec["thr_method"], target_fpr=rec["target_fpr"], rule=rec["rule"],
                           normal_scope="enr_test" if rec["thr_method"] == "ENR" else "all_test_sessions",
                           n_participants=int(g.test.nunique()), n_split_rows=int(g.n_splits.sum()),
                           n_splits_no_detection=int(g.n_nodet.sum()))
                for k, c in cols.items():
                    v = g[c].to_numpy(float) * scale[k]
                    rec[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
                for k in ("session_det_pct", "fa_per_hour", "window_fpr_pct"):
                    v = g[cols[k]].to_numpy(float) * scale[k]
                    rec[k + "_pmin"] = float(np.nanmin(v))
                    rec[k + "_pmax"] = float(np.nanmax(v))
                out.append(rec)
    return pd.DataFrame(out)


def cmp(name, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.abs(a - b)
    d[both_nan] = 0.0
    return dict(check=name, n=int(len(a)), n_equal=int(np.sum(d <= 1e-12)), n_nan_mismatch=int(np.sum(np.isnan(d))),
                max_abs_diff=float(np.nanmax(d)) if len(d) else float("nan"))


def crosschecks(df, bmain, b8, d3rows):
    res = []
    m0 = df[df.thr_method == "M0"]
    # 1. METRICS_A3 (analysis/metrics.py, M0 1%, A_final, k-of-n by window order)
    p = bmain / "METRICS_A3.csv"
    if p.is_file():
        a3 = pd.read_csv(p, float_precision="round_trip")
        a3 = a3[a3.model_seed == 20261107].copy()
        a3["bank"] = a3.bank_id.str.replace(":", "__", regex=False)
        a3 = a3.rename(columns={"detector": "target"})
        base = m0[m0.target_fpr == 0.01]
        anyr = base[base.rule == "any"].merge(a3, on=["split", "bank", "target"])
        res.append(cmp("A3 delay_keys_median vs afinal_delay_keys_median (M0 1%, any)",
                       anyr.delay_keys_median, anyr.afinal_delay_keys_median))
        res.append(cmp("A3 delay_undetected_sessions vs afinal_sessions-afinal_detected (M0 1%, any)",
                       anyr.delay_undetected_sessions, anyr.afinal_sessions - anyr.afinal_detected))
        for rule, tag in (("k2of3", "kofn_2of3"), ("k3of5", "kofn_3of5")):
            x = base[base.rule == rule].merge(a3, on=["split", "bank", "target"])
            res.append(cmp(f"A3 {tag}_afinal_session_rate vs afinal_session_det", x[tag + "_afinal_session_rate"],
                           x.afinal_session_det))
            res.append(cmp(f"A3 {tag}_afinal_window_rate vs afinal_rule_window_rate", x[tag + "_afinal_window_rate"],
                           x.afinal_rule_window_rate))
            res.append(cmp(f"A3 {tag}_test_window_alarm_rate vs normal_rule_window_rate",
                           x[tag + "_test_window_alarm_rate"], x.normal_rule_window_rate))
            res.append(cmp(f"A3 {tag}_test_session_alarm_rate vs normal_session_alarm_share",
                           x[tag + "_test_session_alarm_rate"], x.normal_session_alarm_share))
    # 2. runner RESULTS.csv (M0 1/3/5%)
    rr = []
    for f in sorted(bmain.glob("test_*/RESULTS.csv")):
        rr.append(pd.read_csv(f, float_precision="round_trip"))
    if rr:
        R = pd.concat(rr)
        R = R[R.model_seed == 20261107].copy()
        R["bank"] = R.bank_id.str.replace(":", "__", regex=False)
        R = R.rename(columns={"detector": "target"})
        for f, tag in ((0.01, ""), (0.03, "_at3"), (0.05, "_at5")):
            x = m0[(m0.target_fpr == f) & (m0.rule == "any")].merge(R, on=["split", "bank", "target"])
            res.append(cmp(f"runner threshold{tag} vs threshold (M0 {f})",
                           x["threshold_y" if tag == "" else "threshold" + tag], x["threshold_x"]))
            res.append(cmp(f"runner test_normal_fpr{tag} vs normal_window_fpr", x["test_normal_fpr" + tag],
                           x.normal_window_fpr))
            res.append(cmp(f"runner A_final_tpr{tag} vs afinal_window_tpr", x["A_final_tpr" + tag], x.afinal_window_tpr))
            res.append(cmp(f"runner A_final_session_any_rate{tag} vs afinal_session_det (any)",
                           x["A_final_session_any_rate" + tag], x.afinal_session_det))
    # 3. B8 M1
    b8r = [pd.read_csv(f, float_precision="round_trip") for f in sorted(b8.glob("test_*/ROWS.csv"))] if b8 and b8.is_dir() else []
    if b8r:
        B = pd.concat(b8r)
        B = B[B.method == "M1_oof8"].copy()
        B["bank"] = B.bank_id.str.replace(":", "__", regex=False)
        B = B.rename(columns={"detector": "target"})
        x = df[(df.thr_method == "M1") & (df.rule == "any")].merge(B, on=["split", "bank", "target", "target_fpr"])
        res.append(cmp("B8 M1 threshold vs threshold", x.threshold_y, x.threshold_x))
        res.append(cmp("B8 M1 test_fpr vs normal_window_fpr", x.test_fpr, x.normal_window_fpr))
        res.append(cmp("B8 M1 afinal_tpr vs afinal_window_tpr", x.afinal_tpr, x.afinal_window_tpr))
        res.append(cmp("B8 M1 afinal_session_any vs afinal_session_det (any)", x.afinal_session_any,
                       x.afinal_session_det))
    # 4. D3 confirmatory rows
    if d3rows and d3rows.is_file():
        D = pd.read_csv(d3rows, low_memory=False, float_precision="round_trip")
        D = D[D.target != "lstm_d5"]
        x = df[df.rule == "any"]
        for f in (0.01, 0.03, 0.05):
            tag = str(int(f * 100))
            y = x[(x.thr_method == "M0") & (x.target_fpr == f)].merge(D, on=["split", "bank", "target"])
            res.append(cmp(f"D3 test_fpr_M0_{tag} vs normal_window_fpr", y[f"test_fpr_M0_{tag}"], y.normal_window_fpr))
            res.append(cmp(f"D3 P_tpr_M0_{tag} vs P_window_tpr (set-equal)", y[f"P_tpr_M0_{tag}"], y.P_window_tpr))
            for s in ("X1", "X2", "N", "R"):
                res.append(cmp(f"D3 {s}_tpr_M0_{tag} vs {s}_window_tpr", y[f"{s}_tpr_M0_{tag}"], y[f"{s}_window_tpr"]))
            if f == 0.01:
                for s in ("X1", "X2", "N", "R"):
                    res.append(cmp(f"D3 {s}_session_any_M0_1 vs {s}_session_det (any)", y[f"{s}_session_any_M0_1"],
                                   y[f"{s}_session_det"]))
            y1 = x[(x.thr_method == "M1") & (x.target_fpr == f)].merge(D, on=["split", "bank", "target"])
            if f"P_tpr_M1_{tag}" in y1:
                res.append(cmp(f"D3 P_tpr_M1_{tag} vs P_window_tpr", y1[f"P_tpr_M1_{tag}"], y1.P_window_tpr))
                res.append(cmp(f"D3 test_fpr_M1_{tag} vs normal_window_fpr", y1[f"test_fpr_M1_{tag}"],
                               y1.normal_window_fpr))
    return pd.DataFrame(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(V2_OUT / "R1_OPS"))
    ap.add_argument("--bmain", default=str(V2_OUT / "B_MAIN"))
    ap.add_argument("--b8", default=str(V2_OUT / "B8_OOF"))
    ap.add_argument("--d3rows", default=str(V2_OUT / "D3_CONF/ANALYSIS/D3_ROWS.csv"))
    ap.add_argument("--headline-banks", nargs="+", default=["RR", "GG", "SMIX", "STAT960", "H_GG"])
    a = ap.parse_args()
    d = Path(a.dir)
    df = pd.read_csv(d / "R1_ROWS.csv", float_precision="round_trip")
    df["target_fpr"] = df.target_fpr.round(4)
    arms = macro_table(df)
    arms.to_csv(d / "R1_ARMS.csv", index=False, float_format="%.6g")
    cc = crosschecks(df, Path(a.bmain), Path(a.b8) if a.b8 else None, Path(a.d3rows) if a.d3rows else None)
    cc.to_csv(d / "R1_CROSSCHECK.csv", index=False, float_format="%.6g")

    enr = json.loads((d / "_ENR_SPLIT.json").read_text())
    enr_p = {}
    for e in enr:
        enr_p.setdefault(e["test"], dict(mode=e["mode"], n_sessions=e["n_sessions"],
                                         n_enrol_sessions=e["n_enrol_sessions"], enrol_windows=e["enrol_windows"],
                                         enr_test_windows=e["test_windows"], unused_windows=e["unused_windows"],
                                         enr_test_hours=round(e["enr_test_hours"], 4),
                                         all_test_hours=round(e["all_test_hours"], 4),
                                         enrol_tasks=dict(Counter(e["enrol_tasks"])),
                                         test_tasks=dict(Counter(e["test_tasks"]))))
    # headline
    head = []
    tmap = {"random_forest": "RF", "xgboost": "XGB", "mlp": "MLP", "RF+XGB": "RF+XGB"}
    for arm in a.headline_banks:
        for tg in ("random_forest", "xgboost", "mlp"):
            for meth in ("M0", "M1", "ENR"):
                q = arms[(arms.arm == arm) & (arms.target == tg) & (arms.thr_method == meth) &
                         (arms.target_fpr == 0.01) & (arms.rule == "k3of5")]
                if q.empty:
                    continue
                g = {r.set: r for r in q.itertuples()}
                af = g["afinal"]
                head.append(dict(arm=arm, target=tmap[tg], threshold=f"{meth}_1", rule="k3of5",
                                 afinal_session_det_pct=round(af.session_det_pct, 2),
                                 P_session_det_pct=round(g["P"].session_det_pct, 2) if "P" in g else None,
                                 X2_session_det_pct=round(g["X2"].session_det_pct, 2) if "X2" in g else None,
                                 afinal_median_sec=round(af.delay_sec_median, 2),
                                 P_median_sec=round(g["P"].delay_sec_median, 2) if "P" in g else None,
                                 X2_median_sec=round(g["X2"].delay_sec_median, 2) if "X2" in g else None,
                                 afinal_median_keys=round(af.delay_keys_median, 1),
                                 fa_per_hour=round(af.fa_per_hour, 2),
                                 fa_per_hour_pmin=round(af.fa_per_hour_pmin, 2), fa_per_hour_pmax=round(af.fa_per_hour_pmax, 2),
                                 window_fpr_pct=round(af.window_fpr_pct, 3),
                                 fa_per_hour_enrscope=round(af.fa_per_hour_enrscope, 2),
                                 X2_splits_no_detection=int(g["X2"].n_splits_no_detection) if "X2" in g else None))
    meta = json.loads((d / "_RUN_META.json").read_text())
    summ = dict(
        step="R1 operational metrics", definitions="jisa_v2_code/protocols/R0_DESIGN_V1.json r1_definitions",
        deviations_file="DEVIATIONS.md", analysis_type=dict(A_final="exploratory (inspected before Phase B)",
                                                           A_conf="descriptive re-analysis of the already-scored confirmatory set"),
        run=meta | dict(args=None), rows=len(df), arms_rows=len(arms),
        coverage=dict(splits=int(df.split.nunique()), banks=sorted(df.bank.unique().tolist()),
                      targets=sorted(df.target.unique().tolist()),
                      thresholds=sorted({f"{m}_{int(round(f * 100))}" for m, f in zip(df.thr_method, df.target_fpr)}),
                      rules=sorted(df.rule.unique().tolist()),
                      M1_missing_for=["mlp (no OOF MLP models; DEVIATIONS A1)"]),
        attack_sessions=dict(afinal_per_split=sorted(df.afinal_sessions.unique().tolist()),
                             **{s: int(df[f"{s}_sessions"].iloc[0]) for s in set_names(df) if s != "afinal"}),
        normal_hours_all_test_sessions={p: round(float(v), 4) for p, v in
                                        df.groupby("test").normal_hours.first().items()},
        enrollment=enr_p,
        crosscheck=cc.to_dict(orient="records"),
        headline_k3of5_1pct=head)
    (d / "R1_SUMMARY.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(cc.to_string())
    print(pd.DataFrame(head).to_string())


if __name__ == "__main__":
    main()
