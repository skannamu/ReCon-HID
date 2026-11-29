#!/usr/bin/env python3
"""D3 confirmatory analysis (frozen in CONFIRMATORY_PROTOCOL_V1; runs once on the D3 scores).

Primary metric: McClish-standardised pAUC (FPR <= 5%) of each model on the primary attack
set P = X1 u X2 u N against the Test participant's normal windows. Attack windows are
weighted so that each set has the same total weight (1/(3 n_set) per window).
Per Test participant: mean over its 9 splits; H1/H2/H2b use the mean of RF and XGB,
H1-MLP the MLP. Tests: exact one-sided sign-flip over the 10 Test participants, Holm over
{H1, H1-MLP, H2, H2b} at family-wise alpha 0.025 (one-sided). H3 (only if H2b is
rejected): non-inferiority of the external-user (SBU) FPR of H_GG versus STAT960 at the
calibrated 1% threshold (M0), unit = SBU participant, FPR averaged over the 90 splits and
RF/XGB, log-ratio margin 1.25, one-sided alpha 0.025 (analysis/stats.noninferiority_log_ratio).
Everything else is a key secondary (descriptive; Holm within the Phase-B families).
Source-LSTM D5 (d3/score_lstm.py, five source arms, own 1% calibration rule) enters as target
"lstm_d5"; the Phase-1 prospective contrasts GG-GR and GG-RG are reported as a secondary family.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "analysis"))
import stats as S  # noqa: E402
from transfer import runner as R  # noqa: E402

PROTOCOL = CODE_ROOT / "protocols/CONFIRMATORY_PROTOCOL_V1.json"
TAG = "D0_FROZEN_V1"
OUT_ROOT = R.V2_OUT_ROOT
B_MAIN = OUT_ROOT / "B_MAIN"
B8 = OUT_ROOT / "B8_OOF"
ARM = {"rq2__random_iterative": "RR", "ablation__guided_window_random_parent": "GR",
       "ablation__random_window_guided_parent": "RG", "rq2__recon_hid": "GG", "rq2__static_mixed": "SMIX",
       "stage2__cge": "STAT2448", "spec__STAT960": "STAT960", "spec__H_GG": "H_GG", "spec__H_RR": "H_RR",
       "spec__H_RG": "H_RG", "spec__H_GR": "H_GR", "spec__H_SMIX": "H_SMIX"}
TARGETS = ["random_forest", "xgboost", "mlp"]
SEED = 20261107
PRIMARY_SETS = ["X1", "X2", "N"]
ALL_SETS = ["X1", "X2", "N", "R"]
TFPRS = [0.01, 0.03, 0.05]
ALPHA = 0.025
HYP = {
    "H1": ({"RG": .5, "GG": .5, "RR": -.5, "GR": -.5}, ("random_forest", "xgboost")),
    "H1_MLP": ({"RG": .5, "GG": .5, "RR": -.5, "GR": -.5}, ("mlp",)),
    "H2": ({"H_GG": 1, "H_RR": -1}, ("random_forest", "xgboost")),
    "H2b": ({"H_GG": 1, "STAT960": -1}, ("random_forest", "xgboost")),
}
SECONDARY_FAMILIES = {
    "RQ1_baselines": {"GG_vs_SMIX": {"GG": 1, "SMIX": -1}, "GG_vs_STAT960": {"GG": 1, "STAT960": -1},
                      "GG_vs_STAT2448": {"GG": 1, "STAT2448": -1}, "PG_vs_SMIX": {"GG": .5, "RG": .5, "SMIX": -1},
                      "PG_vs_STAT960": {"GG": .5, "RG": .5, "STAT960": -1}},
    "B3_guidance_inside_hybrid": {"H_GG_vs_H_RR": {"H_GG": 1, "H_RR": -1}, "H_RG_vs_H_RR": {"H_RG": 1, "H_RR": -1},
                                  "H_parent_main": {"H_GG": .5, "H_RG": .5, "H_GR": -.5, "H_RR": -.5}},
    "B3_practical_value": {"H_GG_vs_H_SMIX": {"H_GG": 1, "H_SMIX": -1}, "H_GG_vs_STAT960": {"H_GG": 1, "STAT960": -1}},
    "2x2_main_effects": {"parent_main": {"RG": .5, "GG": .5, "RR": -.5, "GR": -.5},
                         "window_main": {"GR": .5, "GG": .5, "RR": -.5, "RG": -.5}},
    "Phase1_replication": {"GG_vs_GR": {"GG": 1, "GR": -1}, "GG_vs_RG": {"GG": 1, "RG": -1}},
}
LSTM_ARMS = ["GG", "RR", "SMIX", "GR", "RG"]
SECONDARY_METRICS = ["P_pauc5", "P_pauc1", "P_auroc", "P_tpr_M0_1", "P_tpr_M0_3", "P_tpr_M0_5", "P_tpr_M1_1",
                     "P_oracle_tpr_test1", "R_pauc5", "R_tpr_M0_1", "X1_pauc5", "X2_pauc5", "N_pauc5",
                     "X1_tpr_M0_1", "X2_tpr_M0_1", "N_tpr_M0_1", "sbu_fpr_M0_1", "sbu_fpr_M1_1"]


def git(*args):
    return subprocess.run(["git", "-C", str(CODE_ROOT), *args], check=True, capture_output=True, text=True).stdout


def wauc(neg, pos, wpos, max_fpr=None):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    s = np.r_[neg, pos]
    w = np.r_[np.ones(len(neg)), wpos * len(pos) / wpos.sum()]
    return float(roc_auc_score(y, s, sample_weight=w, max_fpr=max_fpr))


def m1_thresholds():
    out = {}
    for p in sorted(B8.glob("test_*/ROWS.csv")):
        for r in csv.DictReader(open(p)):
            if r["method"] == "M1_oof8":
                b = r["bank_id"].replace(":", "__")
                out[(r["split"], b, r["detector"], float(r["target_fpr"]))] = float(r["threshold"])
    return out


def split_rows(split, droot, sets, m1, sbu_store):
    idx = np.load(droot / split / "private/index.npz")
    rows = []
    for bdir, arm in ARM.items():
        for tgt in TARGETS:
            sv = np.load(B_MAIN / split / bdir / tgt / f"seed{SEED}" / "scores.npz")
            sc = np.load(droot / split / bdir / tgt / "scores_conf.npz")
            neg = sv["test"]
            thr = dict(zip([round(float(x), 4) for x in sv["target_fprs"]], sv["thresholds"]))
            row = dict(split=split, test=split.removeprefix("test_").split("__cal_")[0], bank=bdir, arm=arm,
                       target=tgt)
            pos = np.concatenate([sc[k] for k in sets["primary"]])
            w = np.concatenate([np.full(len(sc[k]), 1.0 / (len(sets["primary"]) * len(sc[k]))) for k in sets["primary"]])
            row["P_pauc5"] = wauc(neg, pos, w, 0.05)
            row["P_pauc1"] = wauc(neg, pos, w, 0.01)
            row["P_auroc"] = wauc(neg, pos, w)
            t_or = float(np.quantile(neg, 0.99, method="higher"))
            row["P_oracle_tpr_test1"] = float(np.sum(w * (pos > t_or)) / w.sum())
            for f in TFPRS:
                tag = str(int(f * 100))
                t0 = thr[f]
                row[f"test_fpr_M0_{tag}"] = float(np.mean(neg > t0))
                row[f"P_tpr_M0_{tag}"] = float(np.sum(w * (pos > t0)) / w.sum())
                row[f"q1_fpr_M0_{tag}"] = float(np.mean(sc["Q1"] > t0))
                t1 = m1.get((split, bdir, tgt, f))
                if t1 is not None:
                    row[f"P_tpr_M1_{tag}"] = float(np.sum(w * (pos > t1)) / w.sum())
                    row[f"test_fpr_M1_{tag}"] = float(np.mean(neg > t1))
            for k in sets["all"]:
                pk = sc[k]
                row[f"{k}_pauc5"] = wauc(neg, pk, np.ones(len(pk)), 0.05)
                row[f"{k}_pauc1"] = wauc(neg, pk, np.ones(len(pk)), 0.01)
                row[f"{k}_auroc"] = wauc(neg, pk, np.ones(len(pk)))
                for f in TFPRS:
                    row[f"{k}_tpr_M0_{int(f * 100)}"] = float(np.mean(pk > thr[f]))
                det = pk > thr[0.01]
                sess = idx[f"{k}_session"]
                row[f"{k}_session_any_M0_1"] = float(np.mean([det[sess == s].any() for s in np.unique(sess)]))
                scen = idx[f"{k}_scenario"]
                for s in np.unique(scen):
                    row[f"scen__{s}__tpr_M0_1"] = float(np.mean(det[scen == s]))
            users = idx["SBU_participant"]
            uniq, inv = np.unique(users, return_inverse=True)
            cnt = np.bincount(inv)
            for name, t in (("M0_1", thr[0.01]), ("M0_5", thr[0.05]), ("M1_1", m1.get((split, bdir, tgt, 0.01)))):
                if t is None:
                    continue
                fu = np.bincount(inv, weights=(sc["SBU"] > t).astype(float)) / cnt
                row[f"sbu_fpr_{name}"] = float(fu.mean())
                sbu_store[(arm, tgt, name)].append(fu)
            sbu_store["users"] = uniq
            rows.append(row)
    return rows


def lstm_rows(split, lroot, sets):
    idx = np.load(lroot / split / "private/index.npz")
    rows = []
    for arm in LSTM_ARMS:
        z = np.load(lroot / split / f"lstm_{arm}.npz")
        neg, thr = z["test"], float(z["threshold"][0])
        row = dict(split=split, test=split.removeprefix("test_").split("__cal_")[0], bank=f"lstm_{arm}", arm=arm,
                   target="lstm_d5")
        pos = np.concatenate([z[k] for k in sets["primary"]])
        w = np.concatenate([np.full(len(z[k]), 1.0 / (len(sets["primary"]) * len(z[k]))) for k in sets["primary"]])
        row["P_pauc5"] = wauc(neg, pos, w, 0.05)
        row["P_pauc1"] = wauc(neg, pos, w, 0.01)
        row["P_auroc"] = wauc(neg, pos, w)
        t_or = float(np.quantile(neg, 0.99, method="higher"))
        row["P_oracle_tpr_test1"] = float(np.sum(w * (pos > t_or)) / w.sum())
        row["test_fpr_M0_1"] = float(np.mean(neg > thr))
        row["P_tpr_M0_1"] = float(np.sum(w * (pos > thr)) / w.sum())
        if "Q1" in z:
            row["q1_fpr_M0_1"] = float(np.mean(z["Q1"] > thr))
        for k in sets["all"]:
            pk = z[k]
            row[f"{k}_pauc5"] = wauc(neg, pk, np.ones(len(pk)), 0.05)
            row[f"{k}_auroc"] = wauc(neg, pk, np.ones(len(pk)))
            det = pk > thr
            row[f"{k}_tpr_M0_1"] = float(np.mean(det))
            sess = idx[f"{k}_session"]
            row[f"{k}_session_any_M0_1"] = float(np.mean([det[sess == q].any() for q in np.unique(sess)]))
        if "SBU" in z:
            users = idx["SBU_participant"]
            uniq, inv = np.unique(users, return_inverse=True)
            row["sbu_fpr_M0_1"] = float((np.bincount(inv, weights=(z["SBU"] > thr).astype(float)) / np.bincount(inv)).mean())
        rows.append(row)
    return rows


def macro(rows, arm, targets, metric):
    vals = defaultdict(list)
    for r in rows:
        if r["arm"] == arm and r["target"] in targets and metric in r:
            vals[r["test"]].append(float(r[metric]))
    out = {}
    for p, v in vals.items():
        if len(v) != 9 * len(targets):
            raise ValueError(f"incomplete {arm} {targets} {metric} {p}: {len(v)}")
        out[p] = float(np.mean(v))
    if not out:
        raise ValueError(f"no values {arm} {targets} {metric}")
    return out


def contrast(rows, weights, targets, metric, alternative, seed):
    per = None
    for arm, wt in weights.items():
        m = macro(rows, arm, targets, metric)
        per = {p: wt * v for p, v in m.items()} if per is None else {p: per[p] + wt * m[p] for p in per}
    zero = {p: 0.0 for p in per}
    return S.paired_contrast(per, zero, seed=seed, alternative=alternative)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol-sha256", default="")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--lstm", default="", help="root of d3/score_lstm.py outputs (required for the confirmatory run)")
    a = ap.parse_args()
    droot = Path(a.scores).resolve()
    lroot = Path(a.lstm).resolve() if a.lstm else None
    if not a.selftest:
        R.need(lroot is not None, "--lstm is required")
    out = Path(a.out).resolve()
    R.need(R.within(out, OUT_ROOT), "out outside V2 root")
    R.need(not git("status", "--porcelain").strip(), "repository dirty")
    if not a.selftest:
        frozen = git("show", f"{TAG}:protocols/CONFIRMATORY_PROTOCOL_V1.json")
        R.need(hashlib.sha256(frozen.encode()).hexdigest() == R.sha(PROTOCOL) == a.protocol_sha256, "protocol hash")
        proto = json.loads(frozen)
        R.need(R.sha(Path(__file__)) == proto["evaluation"]["script_sha256"]["d3/analyze_conf.py"], "analyzer changed")
        R.need(not (out / "D3_RESULTS.json").exists(), "the confirmatory analysis runs once")
    splits = sorted(p.parent.name for p in droot.glob("test_*/DONE"))
    if not a.selftest:
        R.need(len(splits) == 90, f"{len(splits)} scored splits")
    sets = dict(primary=PRIMARY_SETS, all=PRIMARY_SETS if a.selftest else ALL_SETS)
    m1 = m1_thresholds()
    sbu_store = defaultdict(list)
    rows = []
    for sp in splits:
        rows += split_rows(sp, droot, sets, m1, sbu_store)
        if lroot is not None and (lroot / sp / "DONE").is_file():
            rows += lstm_rows(sp, lroot, sets)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k.startswith("scen__"), k))
    with open(out / "D3_ROWS.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    if a.selftest and len({r["test"] for r in rows}) < 10:
        print(json.dumps(dict(selftest_rows=len(rows), splits=splits)))
        return

    # ---- primary family ----
    hyp = {}
    for h, (wts, tg) in HYP.items():
        hyp[h] = contrast(rows, wts, tg, "P_pauc5", "greater", seed=20261130)
    adj = S.holm({h: v["p_signflip"] for h, v in hyp.items()})
    for h in hyp:
        hyp[h]["p_holm"] = adj[h]
        hyp[h]["rejected"] = bool(adj[h] <= ALPHA)
    # ---- H3 (fixed order after H2b) ----
    if a.selftest:  # pseudo-SBU (Calibration sessions) differs per split: H3 not computable
        sbu_store = None
    users = sbu_store["users"] if sbu_store else None
    fu = {}
    if sbu_store:
        for arm in ("H_GG", "STAT960"):
            mats = [np.mean(sbu_store[(arm, t, "M0_1")], axis=0) for t in ("random_forest", "xgboost")]
            fu[arm] = dict(zip(users.tolist(), (0.5 * (mats[0] + mats[1])).tolist()))
        h3 = S.noninferiority_log_ratio(fu["H_GG"], fu["STAT960"], margin_ratio=1.25, seed=20261130)
        h3["tested"] = hyp["H2b"]["rejected"]
        h3["rejected"] = bool(h3["tested"] and h3["p_noninferiority"] <= ALPHA)
        h3["mean_fpr_H_GG"] = float(np.mean(list(fu["H_GG"].values())))
        h3["mean_fpr_STAT960"] = float(np.mean(list(fu["STAT960"].values())))
    else:
        h3 = dict(tested=False, rejected=False, geometric_ratio=None, p_noninferiority=None,
                  mean_fpr_H_GG=None, mean_fpr_STAT960=None, note="selftest: not computable")

    # ---- arm table (participant macro, per target and RF/XGB mean) ----
    arm_rows = []
    metrics = [k for k in keys if k not in ("split", "test", "bank", "arm", "target")]
    for arm in ARM.values():
        for tg in (("random_forest",), ("xgboost",), ("mlp",), ("random_forest", "xgboost"), ("lstm_d5",)):
            r = dict(arm=arm, target="+".join(tg))
            for m in metrics:
                try:
                    mm = macro(rows, arm, tg, m)
                    r[m] = float(np.mean(list(mm.values())))
                except ValueError:
                    pass
            if len(r) > 2:
                arm_rows.append(r)
    with open(out / "D3_ARMS.csv", "w", newline="") as f:
        fn = ["arm", "target"] + metrics
        wr = csv.DictWriter(f, fieldnames=fn)
        wr.writeheader()
        wr.writerows(arm_rows)
    # ---- secondary contrasts ----
    sec = []
    for fam, cons in SECONDARY_FAMILIES.items():
        for metric in SECONDARY_METRICS:
            for tg in (("random_forest", "xgboost"), ("random_forest",), ("xgboost",), ("mlp",), ("lstm_d5",)):
                res = {}
                for name, wts in cons.items():
                    try:
                        res[name] = contrast(rows, wts, tg, metric, "two-sided", seed=20261130)
                    except (ValueError, KeyError, ZeroDivisionError):
                        pass
                if not res:
                    continue
                adjs = S.holm({k: v["p_signflip"] for k, v in res.items()})
                for name, v in res.items():
                    sec.append(dict(family=fam, contrast=name, metric=metric, target="+".join(tg),
                                    mean_delta_pp=v["mean_delta"], ci95_low=v["ci95_low"], ci95_high=v["ci95_high"],
                                    wins=v["wins"], losses=v["losses"], p=v["p_signflip"], p_holm=adjs[name]))
    with open(out / "D3_SECONDARY_CONTRASTS.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(sec[0]))
        wr.writeheader()
        wr.writerows(sec)
    if sbu_store:
        np.savez_compressed(out / "D3_SBU_USER_FPR_M0_1.npz", users=users,
                            **{f"{arm}__{t}": np.mean(sbu_store[(arm, t, "M0_1")], axis=0)
                               for arm in ARM.values() for t in TARGETS})
    res = dict(protocol_sha256=None if a.selftest else R.sha(PROTOCOL), analyzer_sha256=R.sha(Path(__file__)),
               git_head=git("rev-parse", "HEAD").strip(), alpha_familywise_one_sided=ALPHA,
               primary_family={h: {k: v for k, v in d.items() if k != "per_participant"} | dict(
                   per_participant=d["per_participant"]) for h, d in hyp.items()},
               H3=h3, n_rows=len(rows), splits=len(splits), selftest=a.selftest, finished=R.now_iso())
    R.atomic_json(out / "D3_RESULTS.json", res)
    print(json.dumps({h: dict(delta_pp=round(d["mean_delta"], 3), wins=d["wins"], p=d["p_signflip"],
                              p_holm=d["p_holm"], rejected=d["rejected"]) for h, d in hyp.items()}))
    print(json.dumps(dict(H3={k: h3[k] for k in ("tested", "rejected", "geometric_ratio", "p_noninferiority",
                                                  "mean_fpr_H_GG", "mean_fpr_STAT960")})))


if __name__ == "__main__":
    main()
