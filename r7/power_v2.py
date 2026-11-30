#!/usr/bin/env python3
"""D0-v2 design input (written before the R6 dev results were looked at): dev effect sizes and power of
P1-P4 on the already-inspected A_conf, with the human-timing proxy stratum H = X1 u X2 (set-equal
weights; the A_conf2 primary-novel stratum is human-like timing) and, for reference, P = X1 u X2 u N.
Endpoint as D0-v2: McClish pAUC5 vs Test-normal, participant macro over 9 splits, mean over RF/XGB/MLP.
Power: resample the 10 participants with replacement jointly for all hypotheses (observed effects, not
shifted), exact one-sided sign-flip, Holm over the family; power = share of draws rejecting each one.
Demotion rule (R0): power < 0.5 -> key secondary; recompute with the remaining family until stable."""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

CODE_ROOT = Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code")
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

O = R.V2_OUT_ROOT
T = ["random_forest", "xgboost", "mlp"]
PAT = np.array(list(itertools.product((-1, 1), repeat=10)))


def wauc(neg, sets):
    pos = np.concatenate(sets)
    w = np.concatenate([np.full(len(s), 1.0 / (len(sets) * len(s))) for s in sets])
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    ww = np.r_[np.ones(len(neg)), w * len(pos) / w.sum()]
    return float(roc_auc_score(y, np.r_[neg, pos], sample_weight=ww, max_fpr=0.05))


def p_greater(d):
    obs = d.sum()
    return float(np.mean(PAT @ d >= obs - 1e-12))


def holm_reject(ps, alpha):
    order = sorted(ps, key=ps.get)
    rej = {}
    ok = True
    for i, h in enumerate(order):
        ok = ok and ps[h] <= alpha / (len(order) - i)
        rej[h] = ok
    return rej


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r6", default=str(O / "R6_MAIN"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r6 = Path(a.r6)
    arms = {"V2_G": (r6 / "runner", r6 / "dev", "spec__V2_rf_ext_G"), "V2_R": (r6 / "runner", r6 / "dev", "spec__V2_rf_ext_R"),
            "SMIX_V2": (r6 / "runner", r6 / "dev", "spec__V2_smix_ext"), "H_V2": (r6 / "runner", r6 / "dev", "spec__H_V2"),
            "GRUOLD_G": (r6 / "runner", r6 / "dev", "spec__V2_gru_old_G"), "GRUOLD_R": (r6 / "runner", r6 / "dev", "spec__V2_gru_old_R"),
            "GG": (O / "B_MAIN", O / "D3_CONF", "rq2__recon_hid"), "STAT960": (O / "B_MAIN", O / "D3_CONF", "spec__STAT960"),
            "H_GG": (O / "B_MAIN", O / "D3_CONF", "spec__H_GG")}
    splits = sorted(p.name for p in (r6 / "dev").glob("test_*__cal_*"))
    R.need(len(splits) == 90, "R6 dev incomplete")
    val = defaultdict(lambda: defaultdict(list))
    for sp in splits:
        p = sp.removeprefix("test_").split("__cal_")[0]
        for arm, (mr, dr, bd) in arms.items():
            for t in T:
                neg = np.load(mr / sp / bd / t / "seed20261107/scores.npz")["test"]
                d = np.load(dr / sp / bd / t / ("scores_conf.npz" if dr.name == "D3_CONF" else "scores_dev.npz"))
                val[("H", arm)][p].append(wauc(neg, [d["X1"], d["X2"]]))
                val[("P", arm)][p].append(wauc(neg, [d["X1"], d["X2"], d["N"]]))
    ps = sorted(val[("H", "V2_G")])
    m = {k: np.array([np.mean(v[p]) for p in ps]) for k, v in val.items()}
    HYP = {"P1": ("V2_G", "V2_R"), "P2": ("V2_G", "SMIX_V2"), "P3": ("V2_G", "STAT960"), "P4": ("V2_G", "GG")}
    SEC = {"GRUOLD_G_vs_R": ("GRUOLD_G", "GRUOLD_R"), "H_V2_vs_H_GG": ("H_V2", "H_GG"), "H_V2_vs_STAT960": ("H_V2", "STAT960")}
    res = {}
    for stratum in ("H", "P"):
        d = {h: (m[(stratum, x)] - m[(stratum, y)]) * 100 for h, (x, y) in {**HYP, **SEC}.items()}
        eff = {h: dict(mean_pp=float(v.mean()), wins=int((v > 0).sum()), p_one_sided=p_greater(v)) for h, v in d.items()}
        fam = list(HYP)
        g = np.random.default_rng(20261204)
        while True:
            hits = defaultdict(int)
            for _ in range(4000):
                idx = g.integers(0, 10, 10)
                rej = holm_reject({h: p_greater(d[h][idx]) for h in fam}, 0.025)
                for h in fam:
                    hits[h] += rej[h]
            pw = {h: hits[h] / 4000 for h in fam}
            low = [h for h in fam if pw[h] < 0.5]
            if not low or len(fam) == 0:
                break
            fam = [h for h in fam if h not in low]
            if not fam:
                break
        res[stratum] = dict(effects=eff, final_family=fam, power_final=pw if fam else {})
    R.atomic_json(Path(a.out), res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
