#!/usr/bin/env python3
"""R9b corpus-null analysis (definition logged before computing): how strongly each detector separates REAL
human typing from other corpora (Aalto EVAL_NORMAL, SBU) from the N10 Test participant's typing.
pAUC(FPR<=5%) with positives = external normal windows, negatives = Test-normal windows, per split x arm x target
(scores from the one-time A_conf2 scoring, R7_CONF2). Compared with the primary-novel-stratum pAUC of the
same models: if a bank's gain on human-derived attacks were only 'non-N10 typing looks like attack', its
corpus-null pAUC would rise by a similar amount."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code/analysis")
import stats as S  # noqa: E402

O = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
proto = json.loads(Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code/protocols/CONFIRMATORY_PROTOCOL_V2.json").read_text())


def pauc(neg, pos):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    return float(roc_auc_score(y, np.r_[neg, pos], max_fpr=0.05))


def wpauc(neg, sets):
    pos = np.concatenate(sets)
    w = np.concatenate([np.full(len(s), 1.0 / (len(sets) * len(s))) for s in sets])
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    ww = np.r_[np.ones(len(neg)), w * len(pos) / w.sum()]
    return float(roc_auc_score(y, np.r_[neg, pos], sample_weight=ww, max_fpr=0.05))


acc = defaultdict(lambda: defaultdict(list))
for split in sorted(p.name for p in (O / "R7_CONF2").glob("test_*__cal_*")):
    part = split.removeprefix("test_").split("__cal_")[0]
    for arm, (root, b) in proto["evaluation"]["arms"].items():
        for t in ("random_forest", "xgboost", "mlp"):
            neg = np.load(O / root / split / b / t / "seed20261107/scores.npz")["test"]
            sc = np.load(O / "R7_CONF2" / split / root.replace("/", "_") / b / t / "scores_conf2.npz")
            vals = dict(null_aalto=pauc(neg, sc["AALTO"]), null_sbu=pauc(neg, sc["SBU"]),
                        novel=wpauc(neg, [sc["NB"], sc["NH"], sc["NG"]]))
            for m, v in vals.items():
                acc[(arm, t, m)][part].append(v)
                acc[(arm, "mean3", m)][part].append(v)
macro = {k: {p: float(np.mean(v)) for p, v in d.items()} for k, d in acc.items()}
rows = [dict(arm=k[0], target=k[1], metric=k[2], value=100 * float(np.mean(list(d.values())))) for k, d in macro.items()]
out = O / "R9B_CORPUS_NULL"
out.mkdir(exist_ok=True)
with open(out / "CORPUS_NULL_ARMS.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
con = []
for x, y in (("V2_G", "GG"), ("H_V2", "H_GG"), ("V2_G", "STAT960"), ("H_V2", "STAT960"), ("V2_G", "V2_R")):
    for m in ("null_aalto", "null_sbu", "novel"):
        r = S.paired_contrast(macro[(x, "mean3", m)], macro[(y, "mean3", m)], seed=20261207)
        con.append(dict(contrast=f"{x}-{y}", metric=m, mean_delta_pp=r["mean_delta"], wins=r["wins"], p_two_sided=r["p_signflip"]))
with open(out / "CORPUS_NULL_CONTRASTS.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(con[0]))
    w.writeheader()
    w.writerows(con)
for arm in ("RR", "GG", "STAT960", "H_GG", "V2_G", "V2_R", "SMIX_V2", "H_V2"):
    v = {r["metric"]: r["value"] for r in rows if r["arm"] == arm and r["target"] == "mean3"}
    print(f"{arm:8s} null_aalto {v['null_aalto']:5.1f} null_sbu {v['null_sbu']:5.1f} novel {v['novel']:5.1f}")
for c in con:
    print(c)
