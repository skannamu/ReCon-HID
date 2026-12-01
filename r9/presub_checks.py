#!/usr/bin/env python3
"""Pre-submission exploratory checks (2026-12-01), classified must-report before computation (LOG.md).

Read-only over stored outputs; fits no model and re-runs no confirmatory analysis.
X1  selection vs coverage under attackers at the common operating point (2% Test-window FPR):
    GG-SMIX and V2_G-SMIX_V2 (also V2_G-V2_R) for the zero-query (E3) and 120-query (E1) attackers.
X2  P4 (V2_G-GG, novel-stratum pAUC) split by target learner.
X3  leave-one-participant-out stability of the confirmed contrasts (H1-MLP, H2; P4).
X4  external-user FPR at the M1 1% threshold of the hybrids (H_GG, H_V2) minus STAT960, computed
    exactly like the Study 2 safety family (user macro over 90 splits and RF/XGB; bootstrap 97.5% bound).
    V2_G is recomputed first and must reproduce the frozen safety result.
Descriptive only: no new hypothesis test is claimed."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from itertools import combinations  # noqa: F401
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "analysis"))
import stats as S  # noqa: E402
from r7 import analyze_conf2 as A  # noqa: E402

O = A.O
OUT = O / "R10_PRESUB"
TG = ["random_forest", "xgboost", "mlp"]


def pmacro(rows, key, val, filt):
    v = defaultdict(list)
    for r in rows:
        if filt(r):
            v[r["split"].removeprefix("test_").split("__cal_")[0]].append(float(r[val]))
    return {p: float(np.mean(x)) for p, x in v.items()}, {p: len(x) for p, x in v.items()}


def describe(d: dict, seed: int):
    ps = sorted(d)
    x = np.array([d[p] for p in ps])
    lo, hi = S.bootstrap_ci(x, seed=seed)
    return dict(mean=float(x.mean()), lo=float(lo), hi=float(hi), pos=int((x > 0).sum()), neg=int((x < 0).sum()),
                p_two=float(S.signflip_exact(x, "two-sided")), n=len(x))


def x1():
    rows = list(csv.DictReader(open(O / "R9B_MATCHED/MATCHED_ROWS.csv")))
    out = []
    for att in ("E3_zero_query", "E1_Q120"):
        for a, b in (("GG", "SMIX"), ("V2_G", "SMIX_V2"), ("V2_G", "V2_R"), ("SMIX_V2", "V2_R")):
            for tgt in TG + ["mean3"]:
                tt = TG if tgt == "mean3" else [tgt]
                res = {}
                for arm in (a, b):
                    m, n = pmacro(rows, None, "evasion_fpr2",
                                  lambda r, arm=arm: r["attacker"] == att and r["arm"] == arm and r["target"] in tt)
                    assert len(m) == 10 and all(k == 9 * len(tt) for k in n.values()), (att, arm, tgt, n)
                    res[arm] = m
                d = {p: 100 * (res[a][p] - res[b][p]) for p in res[a]}
                out.append(dict(check="X1", attacker=att, contrast=f"{a}-{b}", target=tgt,
                                a_pct=100 * np.mean(list(res[a].values())), b_pct=100 * np.mean(list(res[b].values())),
                                **describe(d, 20261211)))
    return out


def x2():
    rows = list(csv.DictReader(open(O / "R7_CONF2/ANALYSIS/CONF2_ROWS.csv")))
    out = []
    for tgt in TG + ["rf+xgb", "xgb+mlp"]:
        tt = {"rf+xgb": ["random_forest", "xgboost"], "xgb+mlp": ["xgboost", "mlp"]}.get(tgt, [tgt])
        res = {}
        for arm in ("V2_G", "GG"):
            m, n = pmacro(rows, None, "primary_novel_pauc5",
                          lambda r, arm=arm: r["arm"] == arm and r["target"] in tt)
            assert len(m) == 10 and all(k == 9 * len(tt) for k in n.values())
            res[arm] = m
        d = {p: 100 * (res["V2_G"][p] - res["GG"][p]) for p in res["V2_G"]}
        out.append(dict(check="X2", contrast="P4 V2_G-GG novel pAUC", target=tgt, **describe(d, 20261212)))
    return out


def x3():
    d1 = json.load(open(O / "D3_CONF/ANALYSIS/D3_RESULTS.json"))["primary_family"]
    d2 = json.load(open(O / "R7_CONF2/ANALYSIS/CONF2_RESULTS.json"))["primary"]
    src = {"H1_MLP": d1["H1_MLP"]["per_participant"], "H2": d1["H2"]["per_participant"],
           "P4": d2["P4"]["per_participant"]}
    out = []
    for h, per in src.items():
        ps = sorted(per)
        x = np.array([per[p] for p in ps], float)
        means, pvals, pos = [], [], []
        for i in range(len(ps)):
            y = np.delete(x, i)
            means.append(y.mean())
            pvals.append(S.signflip_exact(y, "greater"))
            pos.append(int((y > 0).sum()))
        out.append(dict(check="X3", hypothesis=h, full_mean=float(x.mean()),
                        full_p_one=float(S.signflip_exact(x, "greater")),
                        lopo_mean_min=float(min(means)), lopo_mean_max=float(max(means)),
                        lopo_p_one_max=float(max(pvals)), lopo_p_one_min=float(min(pvals)),
                        lopo_pos_min=min(pos), n_lopo=len(ps),
                        n_lopo_p_le_0025=int(sum(p <= 0.025 for p in pvals))))
    return out


def x4():
    proto = json.loads((CODE_ROOT / "protocols/CONFIRMATORY_PROTOCOL_V2.json").read_text())
    arms = {k: tuple(v) for k, v in proto["evaluation"]["arms"].items()}
    m1 = A.m1_thresholds([O / r for r in proto["evaluation"]["m1_roots"]])
    root = O / proto["evaluation"]["score_root"]
    splits = sorted(p.name for p in root.glob("test_*__cal_*"))
    assert len(splits) == 90
    want = ("V2_G", "STAT960", "H_GG", "H_V2", "GG")
    tg2 = proto["safety"]["targets"]
    store = defaultdict(list)
    for s in splits:
        idx = np.load(root / s / "private/index.npz")
        for arm in want:
            root_rel, bdir = arms[arm]
            for tgt in tg2:
                sc = np.load(root / s / root_rel.replace("/", "_") / bdir / tgt / "scores_conf2.npz")
                t = m1[(s, bdir, tgt, 0.01)]
                for pop in ("AALTO", "SBU"):
                    _, inv = np.unique(idx[f"{pop}_participant"], return_inverse=True)
                    fu = np.bincount(inv, weights=(sc[pop] > t).astype(float)) / np.bincount(inv)
                    store[(pop, arm, tgt)].append(fu)

    def per_user(arm):
        return {pop: np.mean([np.mean(np.stack(store[(pop, arm, t)]), axis=0) for t in tg2], axis=0)
                for pop in ("AALTO", "SBU")}

    ref = per_user("STAT960")
    out = []
    for arm in ("V2_G", "H_GG", "H_V2", "GG"):
        pu = per_user(arm)
        allu = np.concatenate([pu[p] - ref[p] for p in ("AALTO", "SBU")]) * 100
        g = np.random.default_rng(20261203)
        boots = np.array([g.choice(allu, len(allu)).mean() for _ in range(10000)])
        out.append(dict(check="X4", arm=arm, reference="STAT960", users=int(len(allu)),
                        mean_diff_pp=float(allu.mean()), upper_975_pp=float(np.quantile(boots, 0.975)),
                        lower_025_pp=float(np.quantile(boots, 0.025)),
                        arm_fpr_pct=float(np.concatenate([pu[p] for p in ("AALTO", "SBU")]).mean() * 100),
                        ref_fpr_pct=float(np.concatenate([ref[p] for p in ("AALTO", "SBU")]).mean() * 100),
                        aalto_diff_pp=float((pu["AALTO"] - ref["AALTO"]).mean() * 100),
                        sbu_diff_pp=float((pu["SBU"] - ref["SBU"]).mean() * 100)))
    frozen = json.load(open(O / "R7_CONF2/ANALYSIS/CONF2_RESULTS.json"))["safety"]
    v = out[0]
    assert abs(v["mean_diff_pp"] - frozen["mean_diff_pp"]) < 1e-9 and abs(v["upper_975_pp"] - frozen["upper_975_pp"]) < 1e-9, \
        ("safety not reproduced", v, frozen)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    res = dict(X1=x1(), X2=x2(), X3=x3(), X4=x4())
    (OUT / "PRESUB_RESULTS.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        for r in v:
            print(json.dumps({kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in r.items()}))


if __name__ == "__main__":
    main()
