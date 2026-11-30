#!/usr/bin/env python3
"""Session-level, threshold-free comparison (descriptive): session score = max window score; negatives =
Test-normal non-overlapping 84-keystroke segments (max over windows fully inside), positives = A_conf2
sessions of each set (and NT by STRING_DELAY). McClish pAUC(FPR<=5%) and AUROC; participant macro."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code")
from transfer import runner as R
O = R.V2_OUT_ROOT
proto = json.loads(Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code/protocols/CONFIRMATORY_PROTOCOL_V2.json").read_text())
meta = {json.loads(p.read_text())["session_id"]: json.loads(p.read_text()) for p in (O / "R7_ACONF2/NT").glob("nt_*/metadata.json")}
SEG = 84
acc = defaultdict(lambda: defaultdict(list))
splits = sorted(p.name for p in (O / "R7_CONF2").glob("test_*__cal_*"))
for sp in splits:
    part = sp.removeprefix("test_").split("__cal_")[0]
    idx = np.load(O / "R7_CONF2" / sp / "private/index.npz")
    for arm, (root, bd) in proto["evaluation"]["arms"].items():
        wi = np.load(O / root / sp / "private/window_index.npz")
        sess, st, en = wi["test_session"], wi["test_start_k"], wi["test_end_k"]
        seg = st // SEG
        inside = (en // SEG) == seg
        key = np.char.add(sess.astype(str), np.char.add("#", seg.astype(str)))[inside]
        u, inv = np.unique(key, return_inverse=True)
        for t in ("random_forest", "xgboost", "mlp"):
            neg_w = np.load(O / root / sp / bd / t / "seed20261107/scores.npz")["test"][inside]
            neg = np.full(len(u), -np.inf)
            np.maximum.at(neg, inv, neg_w)
            sc = np.load(O / "R7_CONF2" / sp / root.replace("/", "_") / bd / t / "scores_conf2.npz")
            groups = {}
            for s in ("NB", "NH", "NG", "NT", "KX1", "KX2"):
                ss = idx[f"{s}_session"]
                uu, ii = np.unique(ss, return_inverse=True)
                mx = np.full(len(uu), -np.inf)
                np.maximum.at(mx, ii, sc[s])
                groups[s] = mx
                if s == "NT":
                    for dl in sorted({int(meta[x]["string_delay_ms"]) for x in uu}):
                        groups[f"NT_d{dl:03d}"] = mx[np.array([int(meta[x]["string_delay_ms"]) == dl for x in uu])]
            groups["NOVEL"] = None
            for g, pos in groups.items():
                if g == "NOVEL":
                    continue
                y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
                s_ = np.r_[neg, pos]
                acc[(arm, t, g, "pauc5")][part].append(roc_auc_score(y, s_, max_fpr=0.05))
                acc[(arm, t, g, "auroc")][part].append(roc_auc_score(y, s_))
rows = [dict(arm=k[0], target=k[1], set=k[2], metric=k[3], value=100 * float(np.mean([np.mean(v) for v in d.values()])))
        for k, d in acc.items()]
out = O / "R9_TOOL_DOSE"
with open(out / "SESSION_PAUC.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
sets = ["NB", "NH", "NG", "KX1", "KX2", "NT", "NT_d000", "NT_d050", "NT_d100", "NT_d200"]
print("arm(mean3,pAUC5) " + " ".join(f"{s:>7s}" for s in sets))
for arm in ("GG", "RR", "SMIX", "STAT960", "H_GG", "V2_G", "H_V2"):
    vals = []
    for s in sets:
        v = [r["value"] for r in rows if r["arm"] == arm and r["set"] == s and r["metric"] == "pauc5"]
        vals.append(np.mean(v) if v else float("nan"))
    print(f"{arm:16s} " + " ".join(f"{x:7.1f}" for x in vals))
