#!/usr/bin/env python3
"""X9a (2026-12-02, post hoc, descriptive; pre-registered in working/LOG.md): two-level bootstrap of the
confirmed contrasts that adds attack-side sampling variance. Each draw resamples the sessions of every attack set
with replacement (the same draw for all splits and banks, since the sets are shared) and the ten Test
participants with replacement, recomputes per-split McClish pAUC (FPR <= 5%) with the stored scores, and
forms the participant-macro contrast.
  H1-MLP  A_conf primary (X1, X2, N equally weighted), MLP, 0.5[(RG-RR)+(GG-GR)]
  H2      A_conf primary, H_GG - H_RR, mean of RF and XGBoost
  P4      A_conf2 novel stratum (NB, NH, NG equally weighted), V2_G - GG, mean of RF, XGBoost, MLP
Draw 0 (no resampling) must reproduce the stored point estimates."""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

O = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
OUT = O / "R11_X9"
SEED, NDRAW = 20261202, 2000
SPLITS = sorted(p.name for p in (O / "D3_CONF").glob("test_*"))
PART = sorted({s[5:9] for s in SPLITS})
H = {
    "H1-MLP": dict(root="D3", sets=("X1", "X2", "N"), targets=("mlp",),
                   arms={"ablation__random_window_guided_parent": .5, "rq2__recon_hid": .5,
                         "rq2__random_iterative": -.5, "ablation__guided_window_random_parent": -.5}),
    "H2": dict(root="D3", sets=("X1", "X2", "N"), targets=("random_forest", "xgboost"),
               arms={"spec__H_GG": 1, "spec__H_RR": -1}),
    "P4": dict(root="R7", sets=("NB", "NH", "NG"), targets=("random_forest", "xgboost", "mlp"),
               arms={"R6_MAIN/runner|spec__V2_rf_ext_G": 1, "B_MAIN|rq2__recon_hid": -1}),
}
DATA = {}


def load():
    for h, d in H.items():
        idx0 = None
        for s in SPLITS:
            if d["root"] == "D3":
                idx = np.load(O / "D3_CONF" / s / "private/index.npz", allow_pickle=True)
            else:
                idx = np.load(O / "R7_CONF2" / s / "private/index.npz", allow_pickle=True)
            sess = {k: idx[f"{k}_session"] for k in d["sets"]}
            if idx0 is None:
                idx0 = sess
                DATA[(h, "sessions")] = {k: np.unique(v) for k, v in sess.items()}
            else:
                assert all(np.array_equal(idx0[k], sess[k]) for k in d["sets"]), (h, s)
            for arm in d["arms"]:
                for t in d["targets"]:
                    if d["root"] == "D3":
                        neg = np.load(O / "B_MAIN" / s / arm / t / "seed20261107/scores.npz")["test"]
                        sc = np.load(O / "D3_CONF" / s / arm / t / "scores_conf.npz")
                    else:
                        root, b = arm.split("|")
                        neg = np.load(O / root / s / b / t / "seed20261107/scores.npz")["test"]
                        sc = np.load(O / "R7_CONF2" / s / root.replace("/", "_") / b / t / "scores_conf2.npz")
                    DATA[(h, s, arm, t)] = (neg, {k: sc[k] for k in d["sets"]})
        DATA[(h, "index")] = idx0


def pauc(neg, pos, wpos):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    w = np.r_[np.ones(len(neg)), wpos * len(pos) / wpos.sum()]
    return float(roc_auc_score(y, np.r_[neg, pos], sample_weight=w, max_fpr=0.05))


def contrast(h, draw):
    """draw: dict set -> resampled session ids (None = all, once); returns per-participant contrast (pp)."""
    d = H[h]
    idx = DATA[(h, "index")]
    sel = {}
    for k in d["sets"]:
        sess = idx[k]
        if draw is None:
            sel[k] = np.arange(len(sess))
        else:
            pos_of = {u: np.flatnonzero(sess == u) for u in DATA[(h, "sessions")][k]}
            sel[k] = np.concatenate([pos_of[u] for u in draw[k]])
    per = {}
    for s in SPLITS:
        v = 0.0
        for arm, wt in d["arms"].items():
            for t in d["targets"]:
                neg, sc = DATA[(h, s, arm, t)]
                pos = np.concatenate([sc[k][sel[k]] for k in d["sets"]])
                w = np.concatenate([np.full(len(sel[k]), 1.0 / (len(d["sets"]) * len(sel[k]))) for k in d["sets"]])
                v += wt * pauc(neg, pos, w) / len(d["targets"])
        per.setdefault(s[5:9], []).append(100 * v)
    return np.array([np.mean(per[p]) for p in PART])


def one(i):
    rng = np.random.default_rng([SEED, i])
    out = {}
    for h in H:
        draw = {k: rng.choice(u, size=len(u), replace=True) for k, u in DATA[(h, "sessions")].items()}
        pp = contrast(h, draw)
        pi = rng.integers(0, len(PART), len(PART))
        out[h] = (float(pp[pi].mean()), float(pp.mean()))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    load()
    point = {h: contrast(h, None) for h in H}
    print({h: round(float(v.mean()), 3) for h, v in point.items()}, flush=True)
    stored = {"H1-MLP": 4.57, "H2": 1.89, "P4": 2.42}
    assert all(abs(point[h].mean() - stored[h]) < 0.006 for h in H), "point estimates not reproduced"
    with mp.get_context("fork").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 96) as pool:
        res = pool.map(one, range(NDRAW), chunksize=4)
    rng = np.random.default_rng(SEED + 1)
    out = {}
    for h in H:
        two = np.array([r[h][0] for r in res])
        sess_only = np.array([r[h][1] for r in res])
        part_only = np.array([point[h][rng.integers(0, 10, 10)].mean() for _ in range(NDRAW)])
        out[h] = dict(point=float(point[h].mean()), per_participant=dict(zip(PART, map(float, point[h]))),
                      two_level_ci=[float(x) for x in np.quantile(two, [0.025, 0.975])],
                      session_only_ci=[float(x) for x in np.quantile(sess_only, [0.025, 0.975])],
                      participant_only_ci=[float(x) for x in np.quantile(part_only, [0.025, 0.975])],
                      two_level_share_le0=float((two <= 0).mean()))
    json.dump(dict(draws=NDRAW, seed=SEED, results=out), open(OUT / "X9_BOOT.json", "w"), indent=1)
    for h, v in out.items():
        print(h, round(v["point"], 2), "two-level", [round(x, 2) for x in v["two_level_ci"]], "sessions",
              [round(x, 2) for x in v["session_only_ci"]], "participants", [round(x, 2) for x in v["participant_only_ci"]],
              "P(<=0)", v["two_level_share_le0"])


if __name__ == "__main__":
    main()
