#!/usr/bin/env python3
"""Pre-submission statistical checks (2026-12-01; descriptive; pre-registered in working/LOG.md).

(i)  decomposition of the confirmed contrasts by attack set: H1-MLP and H2 on X1 / X2 / N (A_conf),
     P4 on NB / NH / NG (A_conf2 novel stratum)
(ii) difference-in-differences for the corpus argument: per participant
     [V2_G - GG on the novel stratum] - [V2_G - GG on real SBU (or Aalto) users' typing as positives]
(iii) crossed Test x Calibration participant bootstrap (analysis/stats.two_way_cluster_bootstrap) of the
     confirmed contrasts, next to the participant percentile bootstrap.
Read-only over stored rows and scores."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "analysis"))
import stats as S  # noqa: E402

O = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
OUT = O / "R10_STATS"
D3 = list(csv.DictReader(open(O / "D3_CONF/ANALYSIS/D3_ROWS.csv")))
C2 = list(csv.DictReader(open(O / "R7_CONF2/ANALYSIS/CONF2_ROWS.csv")))
PROTO2 = json.loads((CODE_ROOT / "protocols/CONFIRMATORY_PROTOCOL_V2.json").read_text())


def per_split(rows, weights, targets, metric):
    """split -> contrast value (mean over targets), and split -> test participant."""
    acc = defaultdict(float)
    cnt = defaultdict(int)
    for r in rows:
        if r["arm"] in weights and r["target"] in targets and r.get(metric, "") not in ("", "nan"):
            acc[(r["split"], r["target"])] += weights[r["arm"]] * float(r[metric])
            cnt[(r["split"], r["target"])] += 1
    need = len(weights)
    vals = defaultdict(list)
    for (s, t), v in acc.items():
        assert cnt[(s, t)] == need, (s, t, cnt[(s, t)])
        vals[s].append(v)
    return {s: float(np.mean(v)) for s, v in vals.items()}


def participant(splitvals):
    acc = defaultdict(list)
    for s, v in splitvals.items():
        acc[s.removeprefix("test_").split("__cal_")[0]].append(v)
    assert all(len(v) == 9 for v in acc.values()) and len(acc) == 10
    return {p: 100 * float(np.mean(v)) for p, v in acc.items()}


def describe(d, seed=20261221):
    x = np.array([d[p] for p in sorted(d)])
    lo, hi = S.bootstrap_ci(x, seed=seed)
    return dict(mean=float(x.mean()), lo=float(lo), hi=float(hi), pos=int((x > 0).sum()),
                p_one=float(S.signflip_exact(x, "greater")), p_two=float(S.signflip_exact(x, "two-sided")))


H1MLP = ({"RG": 0.5, "RR": -0.5, "GG": 0.5, "GR": -0.5}, ("mlp",))
H2 = ({"H_GG": 1, "H_RR": -1}, ("random_forest", "xgboost"))
P4 = ({"V2_G": 1, "GG": -1}, ("random_forest", "xgboost", "mlp"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(decomposition={}, did={}, two_way={})
    for name, (w, tg), rows, sets in (("H1_MLP", H1MLP, D3, ("P", "X1", "X2", "N")), ("H2", H2, D3, ("P", "X1", "X2", "N")),
                                      ("P4", P4, C2, ("primary_novel", "NB", "NH", "NG"))):
        for s in sets:
            res["decomposition"][f"{name}|{s}"] = describe(participant(per_split(rows, w, tg, f"{s}_pauc5")))
        # (iii) crossed bootstrap on the confirmatory endpoint
        endpoint = "P_pauc5" if rows is D3 else "primary_novel_pauc5"
        sv = per_split(rows, w, tg, endpoint)
        tw = S.two_way_cluster_bootstrap([dict(split=s, v=v) for s, v in sv.items()], "v", seed=20261222)
        res["two_way"][name] = dict(participant=describe(participant(sv)), crossed=tw)
    # (ii) difference-in-differences, recomputed from stored scores (same definitions as R9B corpus null)
    arms = PROTO2["evaluation"]["arms"]

    def pauc(neg, pos, w=None):
        y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        ww = None if w is None else np.r_[np.ones(len(neg)), w * len(pos) / w.sum()]
        return float(roc_auc_score(y, np.r_[neg, pos], sample_weight=ww, max_fpr=0.05))

    vals = defaultdict(lambda: defaultdict(list))
    for split in sorted(p.name for p in (O / "R7_CONF2").glob("test_*__cal_*")):
        part = split.removeprefix("test_").split("__cal_")[0]
        for arm in ("V2_G", "GG"):
            root, b = arms[arm]
            for t in ("random_forest", "xgboost", "mlp"):
                neg = np.load(O / root / split / b / t / "seed20261107/scores.npz")["test"]
                sc = np.load(O / "R7_CONF2" / split / root.replace("/", "_") / b / t / "scores_conf2.npz")
                sets = [sc["NB"], sc["NH"], sc["NG"]]
                w = np.concatenate([np.full(len(z), 1.0 / (3 * len(z))) for z in sets])
                vals[(arm, "novel")][part].append(pauc(neg, np.concatenate(sets), w))
                vals[(arm, "null_sbu")][part].append(pauc(neg, sc["SBU"]))
                vals[(arm, "null_aalto")][part].append(pauc(neg, sc["AALTO"]))
    pm = {k: {p: 100 * float(np.mean(v)) for p, v in d.items()} for k, d in vals.items()}
    for null in ("null_sbu", "null_aalto"):
        d = {p: (pm[("V2_G", "novel")][p] - pm[("GG", "novel")][p]) - (pm[("V2_G", null)][p] - pm[("GG", null)][p])
             for p in pm[("V2_G", "novel")]}
        res["did"][null] = describe(d)
    res["did"]["novel_diff"] = describe({p: pm[("V2_G", "novel")][p] - pm[("GG", "novel")][p] for p in pm[("V2_G", "novel")]})
    (OUT / "STATS_RESULTS.json").write_text(json.dumps(res, indent=1))
    for sec, d in res.items():
        for k, v in d.items():
            print(sec, k, json.dumps(v, default=lambda x: round(x, 3)))


if __name__ == "__main__":
    main()
