#!/usr/bin/env python3
"""X6/X7 analysis (2026-12-02, post hoc, exploratory; pre-registered in working/LOG.md). Ten designated splits,
one per Test participant, so the participant is the split. Checks first:
  (1) the nine reference banks reproduce the stored E4 rows and session maxima exactly (R10_E4);
  (2) the rule thresholds equal quantile_threshold of the stored R10_RULES Calibration scores.
Then: E4 full evasion per (mode, arm) as 3-learner means; participant contrasts (exact two-sided sign-flip);
passive rule alarms on E4 sessions; Test window FPR; A_conf2 strata pAUC and Aalto/SBU user-macro FPR at M0 for
the T banks and the reference banks on the same splits; A_conf (dev) pAUC for T banks and V2_G."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "analysis"))
import stats as S  # noqa: E402
from src.training_v9.scoring import quantile_threshold  # noqa: E402

O = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
X = O / "R11_TOOL"
OUT = X / "ANALYSIS"
OUT.mkdir(exist_ok=True)
SPLITS = (X / "logs/SPLITS.txt").read_text().split()
T3 = ["random_forest", "xgboost", "mlp"]
REF = ["RR", "GG", "SMIX", "STAT960", "H_GG", "V2_G", "V2_R", "SMIX_V2", "H_V2"]
BANKDIR = {"GG": ("B_MAIN", "rq2__recon_hid"), "STAT960": ("B_MAIN", "spec__STAT960"), "H_GG": ("B_MAIN", "spec__H_GG"),
           "V2_G": ("R6_MAIN/runner", "spec__V2_rf_ext_G"), "V2_R": ("R6_MAIN/runner", "spec__V2_rf_ext_R"),
           "H_V2": ("R6_MAIN/runner", "spec__H_V2"),
           "T_G": ("R11_TOOL/runner", "spec__V2_rf_tool_G"), "T_R": ("R11_TOOL/runner", "spec__V2_rf_tool_R"),
           "SMIX_T": ("R11_TOOL/runner", "spec__V2_smix_tool")}
res = {"splits": SPLITS}


def wauc(neg, pos, wpos, max_fpr=None):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    w = np.r_[np.ones(len(neg)), wpos * len(pos) / wpos.sum()]
    return float(roc_auc_score(y, np.r_[neg, pos], sample_weight=w, max_fpr=max_fpr))


# ---------------- (1) reproduction of E4 and (2) rule thresholds
n_eq = n_all = 0
bad = []
rows = {}
for s in SPLITS:
    old = np.load(O / "R10_E4" / s / "E4_SESSION_MAX.npz")
    new = np.load(X / "e4x" / s / "E4X_SESSION_MAX.npz")
    for k in old.files:  # amended before results were seen (LOG 2026-12-02 01:4x): MLP float rounding allowed
        n_all += 1
        if k in new.files and np.array_equal(old[k], new[k]):
            n_eq += 1
        elif not (k in new.files and k.endswith("__mlp") and np.abs(old[k].astype(float) - new[k].astype(float)).max() <= 1e-5):
            bad.append((s, k))
    ro = {(r["seed"], r["mode"], r["arm"], r["target"]): r for r in csv.DictReader(open(O / "R10_E4" / s / "E4_ROWS.csv"))}
    rn = {(r["seed"], r["mode"], r["arm"], r["target"]): r for r in csv.DictReader(open(X / "e4x" / s / "E4X_ROWS.csv"))}
    for k, r in ro.items():
        if r["arm"] == "SURROGATE":
            continue
        for c in ("full_evasion_m0", "full_evasion_fpr2", "threshold_m0", "first_evasion_query", "mu_delay", "keys_per_s_median"):
            if c in r and r[c] != rn[k].get(c) and not (r[c] not in ("", "nan") and float(r[c]) == float(rn[k][c])):
                bad.append((s, k, c))
    rec = json.loads((X / "e4x" / s / "RECEIPT.json").read_text())
    rz = np.load(O / "R10_RULES/SCORES" / s / "scores.npz")
    for nm, key in (("reg", "interval_regularity__cal"), ("hold", "short_hold__cal")):
        t = float(quantile_threshold(rz[key], target_fpr=0.01))
        if t != rec["rule_thresholds"][nm]:
            bad.append((s, "rule_threshold_" + nm, t, rec["rule_thresholds"][nm]))
    rows[s] = list(csv.DictReader(open(X / "e4x" / s / "E4X_ROWS.csv")))
res["integrity"] = dict(e4_session_max_bit_equal=n_eq, e4_session_max_total=n_all, mismatches=bad[:20],
                        rule="RF/XGB maxima bit-identical, MLP maxima within 1e-5, all reference result rows identical")
print("integrity", n_eq, "/", n_all, "mismatches", len(bad))
if bad:
    json.dump(res, open(OUT / "R11_RESULTS.json", "w"), indent=1)
    sys.exit("STOP: integrity check failed")


# ---------------- E4 summaries: participant value = mean over learners and seeds
def pv(mode, arm, metric, learners=T3):
    out = {}
    for s in SPLITS:
        v = [float(r[metric]) for r in rows[s] if r["mode"] == mode and r["arm"] == arm and r["target"] in learners
             and r[metric] not in ("", "nan")]
        out[S.test_participant(s)] = 100 * float(np.mean(v)) if v else float("nan")
    return out


arms = sorted({r["arm"] for s in SPLITS for r in rows[s]})
summ = {}
for mode in ("round0", "zero_query", "score"):
    for arm in arms:
        for met in ("full_evasion_m0", "full_evasion_fpr2", "test_window_fpr_m0"):
            d = pv(mode, arm, met)
            summ[f"{mode}|{arm}|{met}"] = float(np.nanmean(list(d.values())))
        for t in T3:
            summ[f"{mode}|{arm}|full_evasion_m0|{t}"] = float(np.nanmean(list(pv(mode, arm, "full_evasion_m0", [t]).values())))
res["e4_summary"] = summ


def contrast(mode, a, b, met):
    da, db = pv(mode, a, met), pv(mode, b, met)
    d = np.array([da[p] - db[p] for p in sorted(da)])
    return dict(mean=float(d.mean()), wins=int((d < 0).sum()), ties=int((d == 0).sum()), p_two_sided=float(S.signflip_exact(d)),
                per_participant={p: float(da[p] - db[p]) for p in sorted(da)})


con = {}
for mode in ("zero_query", "score"):
    for a, b in (("T_G", "V2_G"), ("T_G", "T_R"), ("T_G", "SMIX_T"), ("T_R", "V2_R"), ("T_G", "GG"), ("T_G", "STAT960"),
                 ("V2_G", "V2_R"), ("GG", "RR"), ("L_GG", "GG"), ("L_V2_G", "V2_G"), ("L_STAT960", "STAT960"), ("L_T_G", "T_G")):
        for met in ("full_evasion_m0", "full_evasion_fpr2"):
            con[f"{mode}|{a}-{b}|{met}"] = contrast(mode, a, b, met)
res["e4_contrasts"] = con

# speed and final parameters of score-mode attacks (median over participants of the 3-learner mean)
par = {}
for arm in arms:
    for met in ("keys_per_s_median", "mu_delay", "mu_jitter", "mu_hold", "mu_hold_jitter", "first_evasion_query"):
        v = [np.nanmean([float(r[met]) for r in rows[s] if r["mode"] == "score" and r["arm"] == arm and r[met] not in ("", "nan")] or [np.nan])
             for s in SPLITS]
        par[f"{arm}|{met}"] = float(np.nanmedian(v))
res["e4_attack_params"] = par

# ---------------- passive rules on E4 sessions
pas = {}
for s in SPLITS:
    z = np.load(X / "e4x" / s / "E4X_SESSION_MAX.npz")
    for k in z.files:
        if not k.startswith("rule_"):
            continue
        rule, key = k[5:].split("__", 1)
        alarm = z[k] > 0
        if key.startswith("sc_"):
            _, arm, t = key.split("__")
            mx = z[key]
            thr = float(next(r["threshold_m0"] for r in rows[s] if r["mode"] == "score" and r["arm"] == arm and r["target"] == t))
            ev = mx <= thr
            pas.setdefault(f"score|{arm}|{rule}|all", []).append(alarm.mean())
            if ev.any():
                pas.setdefault(f"score|{arm}|{rule}|evading", []).append(alarm[ev].mean())
        else:
            pas.setdefault(f"{key.split('_s')[0]}|{rule}", []).append(alarm.mean())
res["passive_rules"] = {k: 100 * float(np.mean(v)) for k, v in pas.items()}

# ---------------- A_conf2 strata, external FPR (M0), Test FPR: T banks vs reference on the same splits
proto = json.loads((CODE_ROOT / "protocols/CONFIRMATORY_PROTOCOL_V2.json").read_text())
c2 = {}
for s in SPLITS:
    idx = np.load(O / "R7_CONF2" / s / "private/index.npz")
    for arm, (root, bdir) in BANKDIR.items():
        for t in T3:
            sv = np.load(O / root / s / bdir / t / "seed20261107/scores.npz")
            if root == "R11_TOOL/runner":
                sc = np.load(X / "conf2" / s / bdir / t / "scores_conf2.npz")
            else:
                sc = np.load(O / "R7_CONF2" / s / root.replace("/", "_") / bdir / t / "scores_conf2.npz")
            neg = sv["test"]
            thr = dict(zip([round(float(x), 4) for x in sv["target_fprs"]], sv["thresholds"]))[0.01]
            r = dict(test_fpr=float(np.mean(neg > thr)))
            for sname, sets in proto["strata"].items():
                pos = np.concatenate([sc[k] for k in sets])
                w = np.concatenate([np.full(len(sc[k]), 1.0 / (len(sets) * len(sc[k]))) for k in sets])
                r[sname] = wauc(neg, pos, w, 0.05)
            for pop in ("AALTO", "SBU"):
                users = idx[f"{pop}_participant"]
                assert len(users) == len(sc[pop]), (s, arm, pop)
                uniq, inv = np.unique(users, return_inverse=True)
                r[pop.lower() + "_fpr"] = float((np.bincount(inv, weights=(sc[pop] > thr).astype(float)) / np.bincount(inv)).mean())
            for k, v in r.items():
                c2.setdefault((arm, k), {}).setdefault(S.test_participant(s), []).append(v)
c2m = {f"{a}|{k}": 100 * float(np.mean([np.mean(v) for v in d.values()])) for (a, k), d in c2.items()}
res["conf2_same_splits"] = c2m


def c2con(a, b, k):
    da, db = c2[(a, k)], c2[(b, k)]
    d = np.array([100 * (np.mean(da[p]) - np.mean(db[p])) for p in sorted(da)])
    return dict(mean=float(d.mean()), pos=int((d > 0).sum()), p_two_sided=float(S.signflip_exact(d)))


res["conf2_contrasts"] = {f"{a}-{b}|{k}": c2con(a, b, k) for a, b in (("T_G", "V2_G"), ("T_G", "T_R"), ("T_G", "SMIX_T"))
                          for k in ("primary_novel", "tool", "known_type", "all_attacks", "test_fpr", "aalto_fpr", "sbu_fpr")}

# ---------------- A_conf (dev) pAUC: T banks vs V2_G (both dev-scored the same way)
dev = {}
for s in SPLITS:
    for arm, root in (("V2_G", O / "R6_MAIN/dev"), ("T_G", X / "dev"), ("T_R", X / "dev"), ("SMIX_T", X / "dev")):
        bdir = BANKDIR[arm][1]
        for t in T3:
            sv = np.load(O / BANKDIR[arm][0] / s / bdir / t / "seed20261107/scores.npz")
            z = np.load(root / s / bdir / t / "scores_dev.npz")
            for k in ("X1", "X2", "N"):
                dev.setdefault((arm, k), []).append(wauc(sv["test"], z[k], np.ones(len(z[k])), 0.05))
res["aconf_dev_same_splits"] = {f"{a}|{k}": 100 * float(np.mean(v)) for (a, k), v in dev.items()}

json.dump(res, open(OUT / "R11_RESULTS.json", "w"), indent=1)
show = ["V2_G", "V2_R", "GG", "RR", "STAT960", "T_G", "T_R", "SMIX_T", "L_GG", "L_V2_G", "L_STAT960", "L_T_G"]
for mode in ("round0", "zero_query", "score"):
    print(mode, {a: (round(summ[f"{mode}|{a}|full_evasion_m0"], 1), round(summ[f"{mode}|{a}|full_evasion_fpr2"], 1)) for a in show})
print("test FPR m0", {a: round(summ[f"score|{a}|test_window_fpr_m0"], 2) for a in show})
for k in ("score|T_G-V2_G|full_evasion_m0", "score|T_G-T_R|full_evasion_m0", "score|T_G-SMIX_T|full_evasion_m0",
          "zero_query|T_G-V2_G|full_evasion_m0", "zero_query|T_G-T_R|full_evasion_m0", "score|L_V2_G-V2_G|full_evasion_m0",
          "score|L_GG-GG|full_evasion_m0", "score|L_T_G-T_G|full_evasion_m0", "score|T_G-V2_G|full_evasion_fpr2",
          "score|T_G-T_R|full_evasion_fpr2"):
    c = con[k]
    print(k, round(c["mean"], 1), "wins", c["wins"], "p", round(c["p_two_sided"], 4))
print("params", {k: round(v, 1) for k, v in par.items() if k.split("|")[0] in ("V2_G", "T_G", "T_R", "L_V2_G", "L_T_G")})
print("passive", {k: round(v, 1) for k, v in res["passive_rules"].items()})
print("conf2", {k: round(v, 1) for k, v in c2m.items()})
print("conf2 contrasts", {k: (round(v["mean"], 2), v["pos"], round(v["p_two_sided"], 3)) for k, v in res["conf2_contrasts"].items()})
print("aconf dev", {k: round(v, 1) for k, v in res["aconf_dev_same_splits"].items()})
