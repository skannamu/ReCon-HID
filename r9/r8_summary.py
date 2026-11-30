#!/usr/bin/env python3
"""R8 summary (descriptive): participant-macro full evasion / window TPR / first-evasion query per arm x target
for each attacker, v1 (Phase E outputs) and v2 (R8) rows side by side; selected two-sided sign-flip contrasts."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code/analysis")
import stats as S
O = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
SRC = {  # attacker -> list of (root, rows file, method filter)
    "E1_Q120": [(O / "E1", "E_ROWS.csv", "recon_adaptive"), (O / "R8_E1", "E_ROWS.csv", "recon_adaptive")],
    "E1_random_parent": [(O / "E1", "E_ROWS.csv", "random_parent_search"), (O / "R8_E1", "E_ROWS.csv", "random_parent_search")],
    "Q600": [(O / "E1_Q600", "E_ROWS.csv", "recon_adaptive"), (O / "R8_Q600", "E_ROWS.csv", "recon_adaptive")],
    "E2_v1space_adaptive": [(O / "E2", "E2_ROWS.csv", "human_space_adaptive")],
    "E2v2_adaptive": [(O / "R8_E2V2_V1", "E2_ROWS.csv", "human_space_adaptive"), (O / "R8_E2V2_V2", "E2_ROWS.csv", "human_space_adaptive")],
    "E2v2_random": [(O / "R8_E2V2_V1", "E2_ROWS.csv", "random_parent_search"), (O / "R8_E2V2_V2", "E2_ROWS.csv", "random_parent_search")],
    "E3_zero_query": [(O / "R8_E3", "E3_ROWS.csv", None)],
}
MET = ["session_full_evasion", "window_tpr", "first_evasion_query", "keys_per_s_max_evading"]
PAIRS = {"V2_G_vs_GG": ("V2_G", "GG"), "V2_G_vs_V2_R": ("V2_G", "V2_R"), "H_V2_vs_H_GG": ("H_V2", "H_GG"),
         "H_V2_vs_STAT960": ("H_V2", "STAT960"), "V2_G_vs_STAT960": ("V2_G", "STAT960"), "GG_vs_STAT960": ("GG", "STAT960"),
         "GRUOLD_G_vs_R": ("GRUOLD_G", "GRUOLD_R"), "H_GG_vs_STAT960": ("H_GG", "STAT960")}
out_rows, con = [], []
for att, srcs in SRC.items():
    acc = defaultdict(lambda: defaultdict(list))
    for root, fname, meth in srcs:
        for f in sorted(root.glob(f"test_*/{fname}")):
            for r in csv.DictReader(open(f)):
                if meth and r.get("method") != meth:
                    continue
                p = r["split"].removeprefix("test_").split("__cal_")[0]
                for m in MET:
                    v = r.get(m)
                    if v in (None, "", "nan", "None"):
                        if m == "first_evasion_query":
                            v = "nan"
                        else:
                            continue
                    acc[(r["arm"], r["target"], m)][p].append(float(v))
    for (arm, t, m), d in acc.items():
        vals = [np.nanmean(v) if not np.all(np.isnan(v)) else np.nan for v in d.values()]
        out_rows.append(dict(attacker=att, arm=arm, target=t, metric=m, value=float(np.nanmean(vals)), participants=len(d)))
    for name, (x, y) in PAIRS.items():
        for t in ("random_forest", "xgboost", "mlp"):
            a, b = acc.get((x, t, "session_full_evasion")), acc.get((y, t, "session_full_evasion"))
            if not a or not b or sorted(a) != sorted(b):
                continue
            res = S.paired_contrast({p: float(np.mean(a[p])) for p in a}, {p: float(np.mean(b[p])) for p in b}, seed=20261205)
            con.append(dict(attacker=att, contrast=name, target=t, mean_delta_pp=res["mean_delta"], wins=res["wins"],
                            losses=res["losses"], p_two_sided=res["p_signflip"]))
(O / "R9_R8_SUMMARY").mkdir(exist_ok=True)
for fn, rows in (("R8_ARMS.csv", out_rows), ("R8_CONTRASTS.csv", con)):
    with open(O / "R9_R8_SUMMARY" / fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for att in SRC:
    print("==", att)
    for arm in ("RR", "GG", "SMIX", "STAT960", "H_GG", "V2_G", "V2_R", "SMIX_V2", "H_V2", "GRUOLD_G", "GRUOLD_R", "SURROGATE"):
        v = {r["target"]: r["value"] for r in out_rows if r["attacker"] == att and r["arm"] == arm and r["metric"] == "session_full_evasion"}
        if v:
            print(f"  {arm:9s} " + " ".join(f"{k[:3]}={100*x:5.1f}" for k, x in sorted(v.items())))
