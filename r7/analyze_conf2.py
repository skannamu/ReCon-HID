#!/usr/bin/env python3
"""Phase R7 confirmatory analysis on A_conf2 (frozen in CONFIRMATORY_PROTOCOL_V2; runs once).

Endpoint: McClish pAUC(FPR<=5%) of each model on the primary-novel stratum (sets listed in the
protocol, set-equal window weights) against the split's Test-normal windows; per Test participant
the mean over its 9 splits and over the protocol's targets (RF, XGB, MLP). Primary contrasts:
exact one-sided sign-flip over the 10 Test participants, Holm over the protocol's primary family at
family-wise alpha 0.025. Safety family: V2_G vs STAT960 external-user FPR at the M1 1% threshold,
user-macro over Aalto EVAL_NORMAL + SBU (each user's FPR averaged over splits and targets);
non-inferior if the one-sided 97.5% bootstrap upper bound of the mean difference < margin.
Key secondaries are descriptive (two-sided sign-flip, Holm within family)."""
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

CODE_ROOT = Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code")
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "analysis"))
import stats as S  # noqa: E402
from transfer import runner as R  # noqa: E402

PROTOCOL = CODE_ROOT / "protocols/CONFIRMATORY_PROTOCOL_V2.json"
TAG = "D0V2_FROZEN"
O = R.V2_OUT_ROOT
TARGETS = ["random_forest", "xgboost", "mlp"]
SEED = 20261107
EXPECT_PER_PARTICIPANT = 9  # selftest sets this to None


def git(*args):
    return subprocess.run(["git", "-C", str(CODE_ROOT), *args], check=True, capture_output=True, text=True).stdout


def wauc(neg, pos, wpos, max_fpr=None):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    w = np.r_[np.ones(len(neg)), wpos * len(pos) / wpos.sum()]
    return float(roc_auc_score(y, np.r_[neg, pos], sample_weight=w, max_fpr=max_fpr))


def m1_thresholds(roots):
    out = {}
    for root in roots:
        for p in sorted(Path(root).glob("test_*/ROWS.csv")):
            for r in csv.DictReader(open(p)):
                if r["method"] == "M1_oof8":
                    b = r["bank_id"].replace(":", "__")
                    out[(r["split"], b, r["detector"], float(r["target_fpr"]))] = float(r["threshold"])
    return out


def stratum_rows(split, proto, arms, m1, ext_store):
    idx = np.load(O / proto["evaluation"]["score_root"] / split / "private/index.npz")
    strata = proto["strata"]
    rows = []
    for arm, (root_rel, bdir) in arms.items():
        for tgt in TARGETS:
            sv = np.load(O / root_rel / split / bdir / tgt / f"seed{SEED}" / "scores.npz")
            sc = np.load(O / proto["evaluation"]["score_root"] / split / root_rel.replace("/", "_") / bdir / tgt / "scores_conf2.npz")
            neg = sv["test"]
            thr = dict(zip([round(float(x), 4) for x in sv["target_fprs"]], sv["thresholds"]))
            row = dict(split=split, test=split.removeprefix("test_").split("__cal_")[0], arm=arm, target=tgt,
                       test_fpr_M0_1=float(np.mean(neg > thr[0.01])))
            for sname, sets in strata.items():
                pos = np.concatenate([sc[k] for k in sets])
                w = np.concatenate([np.full(len(sc[k]), 1.0 / (len(sets) * len(sc[k]))) for k in sets])
                row[f"{sname}_pauc5"] = wauc(neg, pos, w, 0.05)
                row[f"{sname}_auroc"] = wauc(neg, pos, w)
                row[f"{sname}_tpr_M0_1"] = float(np.sum(w * (pos > thr[0.01])) / w.sum())
                t1 = m1.get((split, bdir, tgt, 0.01))
                if t1 is not None:
                    row[f"{sname}_tpr_M1_1"] = float(np.sum(w * (pos > t1)) / w.sum())
            for k in proto["a_conf2"]["sets"]:
                pk = sc[k]
                row[f"{k}_pauc5"] = wauc(neg, pk, np.ones(len(pk)), 0.05)
                det = pk > thr[0.01]
                row[f"{k}_tpr_M0_1"] = float(np.mean(det))
                sess = idx[f"{k}_session"]
                row[f"{k}_session_any_M0_1"] = float(np.mean([det[sess == s].any() for s in np.unique(sess)]))
            for pop in ("AALTO", "SBU"):
                users = idx[f"{pop}_participant"]
                uniq, inv = np.unique(users, return_inverse=True)
                cnt = np.bincount(inv)
                for name, t in (("M0_1", thr[0.01]), ("M1_1", m1.get((split, bdir, tgt, 0.01)))):
                    if t is None:
                        continue
                    fu = np.bincount(inv, weights=(sc[pop] > t).astype(float)) / cnt
                    row[f"{pop.lower()}_fpr_{name}"] = float(fu.mean())
                    ext_store[(pop, arm, tgt, name)].append(fu)
            rows.append(row)
    return rows


def macro(rows, arm, targets, metric):
    vals = defaultdict(list)
    for r in rows:
        if r["arm"] == arm and r["target"] in targets and metric in r:
            vals[r["test"]].append(float(r[metric]))
    out = {}
    for p, v in vals.items():
        if EXPECT_PER_PARTICIPANT and len(v) != EXPECT_PER_PARTICIPANT * len(targets):
            raise ValueError(f"incomplete {arm} {targets} {metric} {p}: {len(v)}")
        out[p] = float(np.mean(v))
    return out


def contrast(rows, weights, targets, metric, seed, alternative):
    per = defaultdict(float)
    for arm, wt in weights.items():
        for p, v in macro(rows, arm, targets, metric).items():
            per[p] += wt * v
    d = np.array([per[p] for p in sorted(per)]) * 100
    res = S.paired_contrast({p: per[p] for p in per}, {p: 0.0 for p in per}, seed=seed)  # scales to pp
    res["p_one_sided"] = S.signflip_exact(d, alternative="greater")
    res["p_two_sided"] = S.signflip_exact(d, alternative="two-sided")
    res["per_participant_pp"] = {p: per[p] * 100 for p in sorted(per)}
    res["alternative"] = alternative
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--selftest-protocol", default="")
    ap.add_argument("--splits", type=int, default=90, help="selftest only: number of scored splits expected")
    a = ap.parse_args()
    global EXPECT_PER_PARTICIPANT
    if a.selftest_protocol:
        EXPECT_PER_PARTICIPANT = None
        proto = json.loads(Path(a.selftest_protocol).read_text())
        R.need(proto["status"] == "selftest", "selftest protocol")
    else:
        R.need(a.splits == 90, "confirmatory run uses all 90 splits")
        R.need(TAG in git("tag", "--list", TAG).split(), f"tag {TAG} missing")
        frozen = git("show", f"{TAG}:protocols/{PROTOCOL.name}")
        R.need(hashlib.sha256(frozen.encode()).hexdigest() == R.sha(PROTOCOL), "protocol hash")
        proto = json.loads(frozen)
        R.need(R.sha(Path(__file__)) == proto["evaluation"]["script_sha256"]["r7/analyze_conf2.py"], "analyzer changed")
    arms = {k: tuple(v) for k, v in proto["evaluation"]["arms"].items()}
    m1 = m1_thresholds([O / r for r in proto["evaluation"]["m1_roots"]])
    splits = sorted(p.name for p in (O / proto["evaluation"]["score_root"]).glob("test_*__cal_*"))
    R.need(len(splits) == a.splits and all((O / proto["evaluation"]["score_root"] / s / "DONE").exists() for s in splits),
           "not all 90 splits scored")
    ext_store = defaultdict(list)
    rows = []
    for s in splits:
        rows += stratum_rows(s, proto, arms, m1, ext_store)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("split", "test", "arm", "target"), k))
    with open(out / "CONF2_ROWS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    endpoint = proto["primary"]["endpoint_metric"]
    tg = tuple(proto["primary"]["targets"])
    prim = {h: contrast(rows, spec, tg, endpoint, 20261201, "greater") for h, spec in proto["primary"]["hypotheses"].items()}
    adj = S.holm({h: v["p_one_sided"] for h, v in prim.items()})
    for h in prim:
        prim[h]["p_holm"] = adj[h]
        prim[h]["rejected"] = bool(adj[h] <= proto["primary"]["alpha"])
    sec = {}
    for fam, spec in proto["key_secondary_families"].items():
        res = {}
        for name, c in spec["contrasts"].items():
            for t in spec["targets"]:
                tt = tuple(TARGETS) if t == "mean3" else (("random_forest", "xgboost") if t == "rf+xgb" else (t,))
                for m in spec["metrics"]:
                    try:
                        res[f"{name}|{t}|{m}"] = contrast(rows, c, tt, m, 20261202, "two-sided")
                    except ValueError:
                        pass
        adj2 = S.holm({k: v["p_two_sided"] for k, v in res.items()}) if res else {}
        for k in res:
            res[k]["p_holm_family"] = adj2[k]
        sec[fam] = res
    # safety family
    sf = proto["safety"]
    diffs = []
    for pop in sf["populations"]:
        for tgt in sf["targets"]:
            a_ = np.mean(np.stack(ext_store[(pop, sf["arm"], tgt, "M1_1")]), axis=0)
            b_ = np.mean(np.stack(ext_store[(pop, sf["reference"], tgt, "M1_1")]), axis=0)
            diffs.append((pop, tgt, a_ - b_))
    per_user = {}
    for pop in sf["populations"]:
        per_user[pop] = np.mean([d for p, t, d in diffs if p == pop], axis=0)
    allu = np.concatenate([per_user[p] for p in sf["populations"]]) * 100
    g = np.random.default_rng(20261203)
    boots = np.array([g.choice(allu, len(allu)).mean() for _ in range(10000)])
    ub = float(np.quantile(boots, 0.975))
    safety = dict(mean_diff_pp=float(allu.mean()), upper_975_pp=ub, margin_pp=sf["margin_pp"],
                  noninferior=bool(ub < sf["margin_pp"]), users=int(len(allu)))
    arms_tab = []
    metrics = [k for k in keys if k.endswith(("_pauc5", "_tpr_M0_1", "_tpr_M1_1", "_fpr_M0_1", "_fpr_M1_1",
                                              "_session_any_M0_1", "_auroc"))]
    for arm in arms:
        for t in TARGETS + ["mean3"]:
            tt = tuple(TARGETS) if t == "mean3" else (t,)
            r = dict(arm=arm, target=t)
            for m in metrics:
                try:
                    mm = macro(rows, arm, tt, m)
                    r[m] = 100 * float(np.mean(list(mm.values())))
                except ValueError:
                    pass
            arms_tab.append(r)
    with open(out / "CONF2_ARMS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "target"] + metrics)
        w.writeheader()
        w.writerows(arms_tab)
    res = dict(protocol_sha256=None if a.selftest_protocol else R.sha(PROTOCOL), primary=prim, safety=safety, key_secondary=sec,
               analyzer_sha256=R.sha(Path(__file__)))
    R.atomic_json(out / "CONF2_RESULTS.json", res)
    print(json.dumps({h: dict(mean=v["mean_delta"], wins=v["wins"], p=v["p_one_sided"], p_holm=v["p_holm"],
                              rejected=v["rejected"]) for h, v in prim.items()}))
    print(json.dumps(safety))


if __name__ == "__main__":
    main()
