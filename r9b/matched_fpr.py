#!/usr/bin/env python3
"""R9b sensitivity analyses requested by the adversarial review (definitions logged before computing).
(A) FPR-matched full evasion: per split x arm x target, threshold = 98% quantile (method 'higher') of the
    Test-normal window scores (common 2% window FPR; uses Test normal = oracle operating point); a fresh
    attack session fully evades if none of its windows exceeds it.
(B) Threshold-free session pAUC(FPR<=5%): session score = max window score; negatives = Test-normal
    non-overlapping 84-keystroke segments (max over windows fully inside).
Sources: E1 / R8_E1 (adaptive + random-parent), E1_Q600 / R8_Q600, R9B_E3 (fresh + round0), R9B_E2V2_V1/_V2,
and the A_conf2 tool stratum (R7_CONF2 NT). Participant macro (mean over a participant's splits, then over 10)."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code")
sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code/analysis")
import stats as S  # noqa: E402

O = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
ARMS = {"rq2__random_iterative": ("B_MAIN", "RR"), "rq2__recon_hid": ("B_MAIN", "GG"), "rq2__static_mixed": ("B_MAIN", "SMIX"),
        "spec__STAT960": ("B_MAIN", "STAT960"), "spec__H_GG": ("B_MAIN", "H_GG"), "spec__H_RR": ("B_MAIN", "H_RR"),
        "ablation__guided_window_random_parent": ("B_MAIN", "GR"), "ablation__random_window_guided_parent": ("B_MAIN", "RG"),
        "stage2__cge": ("B_MAIN", "STAT2448"), "spec__H_RG": ("B_MAIN", "H_RG"), "spec__H_GR": ("B_MAIN", "H_GR"),
        "spec__H_SMIX": ("B_MAIN", "H_SMIX"),
        "spec__V2_rf_ext_G": ("R6_MAIN/runner", "V2_G"), "spec__V2_rf_ext_R": ("R6_MAIN/runner", "V2_R"),
        "spec__V2_smix_ext": ("R6_MAIN/runner", "SMIX_V2"), "spec__H_V2": ("R6_MAIN/runner", "H_V2"),
        "spec__V2_gru_old_G": ("R6_MAIN/runner", "GRUOLD_G"), "spec__V2_gru_old_R": ("R6_MAIN/runner", "GRUOLD_R")}
SEG, F = 84, 0.02
_cache = {}


def normal_ref(split, bank, t):
    key = (split, bank, t)
    if key not in _cache:
        root = O / ARMS[bank][0]
        z = np.load(root / split / bank / t / "seed20261107/scores.npz")
        wi = np.load(root / split / "private/window_index.npz")
        st, en, ss = wi["test_start_k"], wi["test_end_k"], wi["test_session"]
        seg = st // SEG
        inside = (en // SEG) == seg
        k = np.char.add(ss.astype(str), np.char.add("#", seg.astype(str)))[inside]
        u, inv = np.unique(k, return_inverse=True)
        segmax = np.full(len(u), -np.inf)
        np.maximum.at(segmax, inv, z["test"][inside])
        thr = float(np.quantile(z["test"], 1 - F, method="higher"))
        _cache[key] = (thr, segmax)
    return _cache[key]


def session_max(sid, sc):
    u, inv = np.unique(sid, return_inverse=True)
    m = np.full(len(u), -np.inf)
    np.maximum.at(m, inv, sc)
    return m


def evaluate(split, bank, t, sid, sc):
    thr, segmax = normal_ref(split, bank, t)
    smax = session_max(sid, sc)
    y = np.r_[np.zeros(len(segmax)), np.ones(len(smax))]
    return dict(evasion_fpr2=float(np.mean(smax <= thr)),
                session_pauc5=float(roc_auc_score(y, np.r_[segmax, smax], max_fpr=0.05)))


def collect():
    rows = []
    srcs = [("E1_Q120", "recon_adaptive", O / "E1"), ("E1_Q120", "recon_adaptive", O / "R8_E1"),
            ("E1_random_parent", "random_parent_search", O / "E1"), ("E1_random_parent", "random_parent_search", O / "R8_E1"),
            ("Q600", "recon_adaptive", O / "E1_Q600"), ("Q600", "recon_adaptive", O / "R8_Q600")]
    for att, meth, root in srcs:
        for f in sorted(root.glob(f"test_*/{meth}/**/fresh_scores__*.npz")):
            split = f.relative_to(root).parts[0]
            b, t = f.stem.removeprefix("fresh_scores__").rsplit("__", 1)
            if b not in ARMS:
                continue
            z = np.load(f)
            rows.append(dict(attacker=att, split=split, arm=ARMS[b][1], target=t, **evaluate(split, b, t, z["session"], z["score"])))
    for att, pref in (("E3_zero_query", "fresh_scores__"), ("E3_round0_control", "round0_scores__")):
        for f in sorted((O / "R9B_E3").glob(f"test_*/{pref}*.npz")):
            split = f.parent.name
            b, t = f.stem.removeprefix(pref).rsplit("__", 1)
            z = np.load(f)
            rows.append(dict(attacker=att, split=split, arm=ARMS[b][1], target=t, **evaluate(split, b, t, z["session"], z["score"])))
    for root in (O / "R9B_E2V2_V1", O / "R9B_E2V2_V2"):
        for f in sorted(root.glob("test_*/fresh_scores__*.npz")):
            split = f.parent.name
            rest = f.stem.removeprefix("fresh_scores__")
            meth, rest = rest.split("__", 1)
            b, t = rest.rsplit("__", 1)
            z = np.load(f)
            att = "E2v2_adaptive" if meth == "human_space_adaptive" else "E2v2_random"
            rows.append(dict(attacker=att, split=split, arm=ARMS[b][1], target=t, **evaluate(split, b, t, z["session"], z["score"])))
    proto = json.loads((Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code/protocols/CONFIRMATORY_PROTOCOL_V2.json")).read_text())
    for split in sorted(p.name for p in (O / "R7_CONF2").glob("test_*__cal_*")):
        idx = np.load(O / "R7_CONF2" / split / "private/index.npz")
        for arm, (root, b) in proto["evaluation"]["arms"].items():
            for t in ("random_forest", "xgboost", "mlp"):
                sc = np.load(O / "R7_CONF2" / split / root.replace("/", "_") / b / t / "scores_conf2.npz")["NT"]
                rows.append(dict(attacker="tool_stratum", split=split, arm=arm, target=t, **evaluate(split, b, t, idx["NT_session"], sc)))
    return rows


def main():
    rows = collect()
    out = O / "R9B_MATCHED"
    out.mkdir(exist_ok=True)
    with open(out / "MATCHED_ROWS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        p = r["split"].removeprefix("test_").split("__cal_")[0]
        for m in ("evasion_fpr2", "session_pauc5"):
            acc[(r["attacker"], r["arm"], r["target"], m)][p].append(r[m])
            acc[(r["attacker"], r["arm"], "mean3", m)][p].append(r[m])
    macro = {k: {p: float(np.mean(v)) for p, v in d.items()} for k, d in acc.items()}
    tab = [dict(attacker=k[0], arm=k[1], target=k[2], metric=k[3], value=100 * float(np.mean(list(d.values()))), participants=len(d))
           for k, d in macro.items()]
    with open(out / "MATCHED_ARMS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tab[0]))
        w.writeheader()
        w.writerows(tab)
    pairs = [("GG", "STAT960"), ("H_GG", "STAT960"), ("V2_G", "STAT960"), ("H_V2", "STAT960"), ("GG", "RR"),
             ("V2_G", "V2_R"), ("GRUOLD_G", "GRUOLD_R"), ("V2_G", "GG"), ("H_V2", "H_GG"), ("GG", "SMIX")]
    con = []
    for att in sorted({r["attacker"] for r in rows}):
        for x, y in pairs:
            for t in ("random_forest", "xgboost", "mlp", "mean3"):
                for m in ("evasion_fpr2", "session_pauc5"):
                    a, b = macro.get((att, x, t, m)), macro.get((att, y, t, m))
                    if not a or not b or sorted(a) != sorted(b):
                        continue
                    res = S.paired_contrast(a, b, seed=20261206)
                    con.append(dict(attacker=att, contrast=f"{x}-{y}", target=t, metric=m, mean_delta_pp=res["mean_delta"],
                                    wins=res["wins"], losses=res["losses"], p_two_sided=res["p_signflip"]))
    with open(out / "MATCHED_CONTRASTS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(con[0]))
        w.writeheader()
        w.writerows(con)
    for att in sorted({r["attacker"] for r in rows}):
        print("==", att)
        for arm in ("RR", "GG", "SMIX", "STAT960", "H_GG", "V2_G", "V2_R", "SMIX_V2", "H_V2", "GRUOLD_G", "GRUOLD_R"):
            v = {(r["target"], r["metric"]): r["value"] for r in tab if r["attacker"] == att and r["arm"] == arm}
            if v:
                print(f"  {arm:9s} evasion@FPR2 " + "/".join(f"{v.get((t, 'evasion_fpr2'), float('nan')):5.1f}" for t in ("random_forest", "xgboost", "mlp"))
                      + "  sessionPAUC " + "/".join(f"{v.get((t, 'session_pauc5'), float('nan')):5.1f}" for t in ("random_forest", "xgboost", "mlp")))


if __name__ == "__main__":
    main()
