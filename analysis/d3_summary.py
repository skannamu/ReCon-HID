"""Print a compact summary of a D3 analysis directory (for LOG / dossier)."""
import csv
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
res = json.loads((d / "D3_RESULTS.json").read_text())
print("## primary family")
for h, v in res["primary_family"].items():
    print(f"{h}: delta {v['mean_delta']:+.2f} pp [{v['ci95_low']:+.2f}, {v['ci95_high']:+.2f}], "
          f"{v['wins']}/{v['n_participants']}, p {v['p_signflip']:.4f}, Holm {v['p_holm']:.4f}, "
          f"{'REJECTED' if v['rejected'] else 'not rejected'}")
h3 = res["H3"]
print("H3:", {k: h3.get(k) for k in ("tested", "rejected", "geometric_ratio", "ci95_ratio", "p_noninferiority",
                                      "mean_fpr_H_GG", "mean_fpr_STAT960", "n_units")})
arms = list(csv.DictReader(open(d / "D3_ARMS.csv")))
cols = ["P_pauc5", "P_pauc1", "P_auroc", "P_tpr_M0_1", "test_fpr_M0_1", "P_tpr_M1_1", "X1_pauc5", "X2_pauc5",
        "N_pauc5", "R_pauc5", "X1_tpr_M0_1", "X2_tpr_M0_1", "N_tpr_M0_1", "R_tpr_M0_1", "sbu_fpr_M0_1",
        "sbu_fpr_M1_1", "q1_fpr_M0_1"]
for tg in ("random_forest+xgboost", "random_forest", "xgboost", "mlp", "lstm_d5"):
    print(f"\n## arms target={tg} (percent)")
    print("arm," + ",".join(cols))
    for r in arms:
        if r["target"] == tg:
            print(r["arm"] + "," + ",".join(f"{100 * float(r[c]):.2f}" if r.get(c) not in (None, "") else "" for c in cols))
sec = list(csv.DictReader(open(d / "D3_SECONDARY_CONTRASTS.csv")))
print("\n## selected secondary contrasts (P_pauc5, P_tpr_M0_1)")
for r in sec:
    if r["metric"] in ("P_pauc5", "P_tpr_M0_1", "sbu_fpr_M0_1") and r["target"] in ("random_forest+xgboost", "mlp", "lstm_d5"):
        print(f"{r['family']:28s} {r['contrast']:16s} {r['metric']:12s} {r['target']:22s} "
              f"{float(r['mean_delta_pp']):+7.2f} [{float(r['ci95_low']):+.2f},{float(r['ci95_high']):+.2f}] "
              f"{r['wins']}/{int(r['wins']) + int(r['losses'])} p={float(r['p']):.4f} holm={float(r['p_holm']):.4f}")
