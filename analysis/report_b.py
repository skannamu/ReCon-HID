#!/usr/bin/env python3
"""Phase B report (B1-B3) exactly as listed in protocols/B_BANK_SPECS_PROTOCOL.json.

Primary summary (protocol): standardised pAUC (FPR<=5%) per Test participant
(mean over its 9 splits), mean of RF and XGB. Always reported alongside:
calibrated TPR/FPR at 1/3/5%, AUROC, pAUC<=1%, and a matched-FPR TPR where the
arms of a comparison are evaluated at the mean of their realised Test FPRs in
each split (diagnostic; uses Test-normal scores). MLP is reported separately.
Exploratory: A_final was inspected before Phase B was designed.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats as S  # noqa: E402

ARM_OF_BANK = {"rq2:random_iterative": "RR", "ablation:guided_window_random_parent": "GR",
               "ablation:random_window_guided_parent": "RG", "rq2:recon_hid": "GG",
               "rq2:static_mixed": "SMIX", "stage2:cge": "STAT2448", "spec:STAT960": "STAT960",
               "spec:H_GG": "H_GG", "spec:H_RR": "H_RR", "spec:H_RG": "H_RG", "spec:H_GR": "H_GR",
               "spec:H_SMIX": "H_SMIX"}
METRICS = ["pauc_std_le5", "pauc_std_le1", "auroc", "A_final_tpr", "test_normal_fpr", "A_final_tpr_at3",
           "test_normal_fpr_at3", "A_final_tpr_at5", "test_normal_fpr_at5", "A_final_session_any_rate",
           "oracle_tpr_at_test1"]
# contrast: name -> {arm: weight}; families with Holm, as fixed in the protocol
FAMILIES = {
    "RQ1_baselines": {
        "GG_vs_SMIX": {"GG": 1, "SMIX": -1},
        "GG_vs_STAT960": {"GG": 1, "STAT960": -1},
        "GG_vs_STAT2448": {"GG": 1, "STAT2448": -1},
        "PG_vs_SMIX": {"GG": .5, "RG": .5, "SMIX": -1},
        "PG_vs_STAT960": {"GG": .5, "RG": .5, "STAT960": -1},
    },
    "B3_guidance_inside_hybrid": {
        "H_GG_vs_H_RR": {"H_GG": 1, "H_RR": -1},
        "H_RG_vs_H_RR": {"H_RG": 1, "H_RR": -1},
        "H_parent_main": {"H_GG": .5, "H_RG": .5, "H_GR": -.5, "H_RR": -.5},
    },
    "B3_practical_value": {
        "H_GG_vs_H_SMIX": {"H_GG": 1, "H_SMIX": -1},
        "H_GG_vs_STAT960": {"H_GG": 1, "STAT960": -1},
    },
}


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def tpr_at(test, afinal, f):
    thr = test.max() if f <= 0 else float(np.quantile(test, 1.0 - f, method="higher"))
    return float(np.mean(afinal > thr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    met = {(r["split"], r["bank_id"], r["detector"]): r for r in read(root / "METRICS_A3.csv")
           if int(r["model_seed"]) == a.seed}
    rows = []
    for p in sorted(root.glob("test_*/RESULTS.csv")):
        for r in read(p):
            if int(r["model_seed"]) != a.seed:
                continue
            bid = r["bank_id"]
            key = "spec:" + bid.split(":", 1)[1] if bid.startswith("spec:") else bid
            arm = ARM_OF_BANK[key]
            m = met[(r["split"], r["bank_id"], r["detector"])]
            rows.append({**r, **{k: v for k, v in m.items() if k not in r}, "arm": arm})
    arms = sorted({r["arm"] for r in rows})
    dets = ("random_forest", "xgboost", "mlp")
    cell = {(r["split"], r["arm"], r["detector"]): r for r in rows}
    assert len(cell) == len(rows), "duplicate rows"
    splits = sorted({r["split"] for r in rows})
    assert len(splits) == 90 and len(cell) == 90 * len(arms) * len(dets), (len(splits), len(cell))

    def macro(arm, det, metric):
        return S.participant_macro([cell[(s, arm, det)] for s in splits], metric)

    out_arms = []
    for det in dets:
        for arm in arms:
            out_arms.append(dict(detector=det, arm=arm, **{m: 100 * st.mean(macro(arm, det, m).values()) for m in METRICS}))
    # primary summary: mean of RF and XGB per participant
    prim = {arm: {p: .5 * (macro(arm, "random_forest", "pauc_std_le5")[p] + macro(arm, "xgboost", "pauc_std_le5")[p])
                  for p in macro(arm, "random_forest", "pauc_std_le5")} for arm in arms}
    for arm in arms:
        out_arms.append(dict(detector="RF_XGB_mean", arm=arm, pauc_std_le5=100 * st.mean(prim[arm].values())))

    # matched-FPR TPR per contrast (arms of the contrast at the mean of their realised Test FPRs)
    score_cache = {}

    def scores(split, arm, det):
        k = (split, arm, det)
        if k not in score_cache:
            r = cell[k]
            bdir = r["bank_id"].replace(":", "__").replace("+", "-").replace("/", "_")
            if r["bank_id"].startswith("spec:"):
                bdir = "spec__" + r["bank_id"].split(":", 1)[1]
            z = np.load(root / split / bdir / det / f"seed{a.seed}" / "scores.npz")
            score_cache[k] = (z["test"], z["afinal"])
        return score_cache[k]

    out_con = []
    for fam, cons in FAMILIES.items():
        recs = {}
        for ci, (name, w) in enumerate(cons.items()):
            ps = sorted(prim[next(iter(w))])
            d = {p: sum(wt * prim[arm][p] for arm, wt in w.items()) for p in ps}
            rec = S.paired_contrast(d, {p: 0.0 for p in ps}, seed=97531 + ci, scale=100.0)
            extra = {}
            for det in ("random_forest", "xgboost", "mlp"):
                for m in ("pauc_std_le5", "A_final_tpr", "test_normal_fpr", "auroc"):
                    mm = {arm: macro(arm, det, m) for arm in w}
                    extra[f"{det}_{m}"] = 100 * st.mean(sum(wt * mm[arm][p] for arm, wt in w.items()) for p in ps)
                # matched FPR
                per_split = defaultdict(dict)
                for s in splits:
                    f = st.mean(float(cell[(s, arm, det)]["test_normal_fpr"]) for arm in w)
                    for arm in w:
                        per_split[arm][s] = tpr_at(*scores(s, arm, det), f)
                mf = {arm: S.participant_macro([dict(split=s, v=per_split[arm][s]) for s in splits], "v") for arm in w}
                extra[f"{det}_tpr_matched_fpr"] = 100 * st.mean(sum(wt * mf[arm][p] for arm, wt in w.items()) for p in ps)
            recs[name] = (rec, extra)
        holm = S.holm({k: v[0]["p_signflip"] for k, v in recs.items()})
        for name, (rec, extra) in recs.items():
            out_con.append(dict(family=fam, contrast=name, primary_mean_pp=rec["mean_delta"],
                                ci95_low=rec["ci95_low"], ci95_high=rec["ci95_high"], wins=rec["wins"],
                                losses=rec["losses"], p_signflip=rec["p_signflip"], p_holm=holm[name], **extra))
    pre = Path(a.out_prefix)
    for nm, data in (("ARMS", out_arms), ("CONTRASTS", out_con)):
        keys = list(dict.fromkeys(k for r in data for k in r))
        with open(f"{pre}_{nm}.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(data)
    Path(f"{pre}_META.json").write_text(json.dumps(dict(
        seed=a.seed, arms=arms, primary="pAUC<=5% per Test participant, mean of RF and XGB",
        families={k: list(v) for k, v in FAMILIES.items()}, analysis_type="post_hoc_exploratory",
        protocol="protocols/B_BANK_SPECS_PROTOCOL.json"), indent=2) + "\n")
    for r in out_con:
        print(f"{r['family'][:12]:<12} {r['contrast']:<16} pAUC5 {r['primary_mean_pp']:+.2f} [{r['ci95_low']:+.2f},{r['ci95_high']:+.2f}] "
              f"W{r['wins']}/L{r['losses']} p={r['p_signflip']:.4f} holm={r['p_holm']:.4f} | "
              f"TPRcal RF {r['random_forest_A_final_tpr']:+.2f} XGB {r['xgboost_A_final_tpr']:+.2f} | "
              f"FPRcal RF {r['random_forest_test_normal_fpr']:+.2f} XGB {r['xgboost_test_normal_fpr']:+.2f} | "
              f"TPR@matchedFPR RF {r['random_forest_tpr_matched_fpr']:+.2f} XGB {r['xgboost_tpr_matched_fpr']:+.2f} MLP {r['mlp_tpr_matched_fpr']:+.2f}")


if __name__ == "__main__":
    main()
