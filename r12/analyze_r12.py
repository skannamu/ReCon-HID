#!/usr/bin/env python3
"""R12 analysis (design R12 v2 §5-§6, frozen before collection; addenda 1-2 do not touch it).

M1 timing fidelity (host Raw Input vs command; device send lag), per arm.
M2 T arm detection at Calibration 1% (M0): session any-window and 3-of-5, per bank x learner and rule, for
   phys / twin / twin4. Aggregation: per session, mean over the splits of each Test participant, then mean over
   the 10 participants; rate = mean over sessions; paired difference phys - twin per session with a session
   bootstrap 95% interval (10 000 resamples, seed 20261211).
M3 E arms: full evasion (no window above M0) of each session against its own target (E_GG: GG RF, E_TG: T_G
   RF) at its designated split; phys vs twin, paired difference and bootstrap interval; transfer to the other
   banks and the content-substitution comparison (stored original E4 session) are descriptive.
R1 |phys - twin| <= 5 pp for every bank x learner (any-window); R2 short-hold rule phys - twin < -10 pp ->
narrow the claim; R3 |phys - twin| <= 10 pp for E_GG and for E_TG. Verdicts use point estimates."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

KIT = Path("/home/js/ReCon-HID/workspace/working/r12/kit_v1")
SETS = ("phys", "twin", "twin4")
ARMS_ALL = ("GG", "RR", "SMIX", "STAT960", "H_GG", "V2_G", "H_V2")
ARMS_TOOL = ("T_G", "T_R", "SMIX_T")
TARGETS = ("random_forest", "xgboost", "mlp")
RULES = ("short_hold", "interval_regularity")
B, BSEED = 10_000, 20261211


def k_of_n(flags, k=3, n=5):
    cs = np.concatenate(([0], np.cumsum(flags.astype(np.int64))))
    j = np.arange(len(flags))
    return bool(((cs[j + 1] - cs[np.maximum(j - n + 1, 0)]) >= k).any())


def q(x, p):
    return float(np.quantile(np.asarray(x, float), p))


def boot_ci(d, rng):
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intake", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    out.mkdir(parents=True, exist_ok=True)
    plan = {r["session_code"]: r for r in csv.DictReader(open(KIT / "SESSION_PLAN.csv", encoding="utf-8-sig"))}
    keys = defaultdict(list)
    for r in csv.DictReader(open(Path(a.intake) / "R12_KEYS.csv", encoding="utf-8")):
        keys[r["session_code"]].append({k: (v if k == "session_code" else int(v)) for k, v in r.items()})
    valid = sorted(keys, key=lambda c: int(plan[c]["record_order"]))
    rows_m1 = []

    # ---------------------------------------------------------------- M1
    by_arm = defaultdict(lambda: defaultdict(list))
    for c in valid:
        ks = sorted(keys[c], key=lambda r: r["idx"])
        arm = plan[c]["arm"]
        for i, k in enumerate(ks):
            ch, hh = (k["cmd_up_us"] - k["cmd_down_us"]) / 1e3, (k["host_up_ns"] - k["host_down_ns"]) / 1e6
            by_arm[arm]["hold_err"].append(abs(hh - ch))
            by_arm[arm]["lag"] += [(k["dev_down_us"] - k["cmd_down_us"]) / 1e3, (k["dev_up_us"] - k["cmd_up_us"]) / 1e3]
            if ch < 15:
                by_arm[arm]["short_host_hold"].append(hh)
            if i:
                ci = (k["cmd_down_us"] - ks[i - 1]["cmd_down_us"]) / 1e3
                hi = (k["host_down_ns"] - ks[i - 1]["host_down_ns"]) / 1e6
                by_arm[arm]["int_err"].append(abs(hi - ci))
    for arm in sorted(by_arm):
        d = by_arm[arm]
        sh = np.asarray(d["short_host_hold"])
        bins = {f"host_hold_{b}ms": float(np.mean(np.round(sh / 4) * 4 == b)) if len(sh) else float("nan")
                for b in (0, 4, 8, 12, 16)}
        bins["host_hold_20ms_plus"] = float(np.mean(np.round(sh / 4) * 4 >= 20)) if len(sh) else float("nan")
        rows_m1.append(dict(arm=arm, sessions=sum(plan[c]["arm"] == arm for c in valid),
                            interval_abs_err_ms_median=q(d["int_err"], .5), interval_abs_err_ms_p95=q(d["int_err"], .95),
                            interval_abs_err_ms_max=float(np.max(d["int_err"])),
                            hold_abs_err_ms_median=q(d["hold_err"], .5), hold_abs_err_ms_p95=q(d["hold_err"], .95),
                            hold_abs_err_ms_max=float(np.max(d["hold_err"])),
                            device_lag_ms_median=q(d["lag"], .5), device_lag_ms_max=float(np.max(d["lag"])),
                            cmd_hold_lt15_keys=int(len(sh)), **bins))

    # ---------------------------------------------------------------- per split: session decisions
    splits = sorted(p.name for p in Path(a.scores).iterdir() if (p / "DONE").exists())
    R.need(len(splits) == 90, f"{len(splits)} scored splits")
    det = defaultdict(lambda: defaultdict(dict))   # (det_kind, arm, tgt, set) -> split -> code -> 0/1
    smax = defaultdict(lambda: defaultdict(dict))  # (arm, tgt, set) -> split -> code -> max score
    thr_chk = []
    for sp in splits:
        z = np.load(Path(a.scores) / sp / "SCORES.npz")
        grp = {}
        for s in SETS:
            sid, sk = z[f"SID__{s}"], z[f"SK__{s}"]
            o = np.lexsort((sk, sid))
            sid_o = sid[o]
            starts = np.flatnonzero(np.r_[True, sid_o[1:] != sid_o[:-1]])
            grp[s] = (o, sid_o, np.r_[starts, len(o)])
        items = [(arm, t, f"S__{arm}__{t}", f"THR__{arm}__{t}") for arm in ARMS_ALL + ARMS_TOOL for t in TARGETS]
        items += [("RULE", r, f"RULE__{r}", f"THR__RULE__{r}") for r in RULES]
        for arm, t, skey, tkey in items:
            if tkey not in z.files:
                continue
            thr = float(z[tkey])
            for s in SETS:
                o, sid_o, b = grp[s]
                v = z[f"{skey}__{s}"][o]
                for g in range(len(b) - 1):
                    c = str(sid_o[b[g]])
                    w = v[b[g]:b[g + 1]]
                    det[("any", arm, t, s)][sp][c] = int((w > thr).any())
                    det[("k3of5", arm, t, s)][sp][c] = int(k_of_n(w > thr))
                    smax[(arm, t, s)][sp][c] = float(w.max())
            if arm in ("GG", "T_G") and t == "random_forest":
                for c in valid:
                    if plan[c]["split"] == sp and plan[c]["target"] == f"{arm}/random_forest":
                        thr_chk.append(abs(thr - float(plan[c]["threshold_m0"])) < 1e-12)
    R.need(all(thr_chk) and len(thr_chk) == sum(plan[c]["arm"] != "T" for c in valid), "E threshold mismatch")
    part = lambda sp: sp.removeprefix("test_").split("__cal_")[0]  # noqa: E731

    def macro(d, codes):
        """per code: mean over participants of the mean over that participant's splits."""
        res = {}
        for c in codes:
            pp = defaultdict(list)
            for sp, m in d.items():
                if c in m:
                    pp[part(sp)].append(m[c])
            res[c] = float(np.mean([np.mean(v) for v in pp.values()]))
        return res

    rng = np.random.default_rng(BSEED)
    t_codes = [c for c in valid if plan[c]["arm"] == "T"]
    rows_m2, rows_delay = [], []
    for kind in ("any", "k3of5"):
        for arm, t in [(x, y) for x in ARMS_ALL + ARMS_TOOL for y in TARGETS] + [("RULE", r) for r in RULES]:
            if not det[(kind, arm, t, "phys")]:
                continue
            m = {s: macro(det[(kind, arm, t, s)], t_codes) for s in SETS}
            dpt = np.array([m["phys"][c] - m["twin"][c] for c in t_codes])
            dp4 = np.array([m["phys"][c] - m["twin4"][c] for c in t_codes])
            lo, hi = boot_ci(dpt, rng)
            lo4, hi4 = boot_ci(dp4, rng)
            rows_m2.append(dict(rule=kind, bank=arm, learner=t, sessions=len(t_codes),
                                phys=100 * np.mean(list(m["phys"].values())), twin=100 * np.mean(list(m["twin"].values())),
                                twin4=100 * np.mean(list(m["twin4"].values())), diff_phys_twin=100 * dpt.mean(),
                                ci_lo=100 * lo, ci_hi=100 * hi, diff_phys_twin4=100 * dp4.mean(),
                                ci4_lo=100 * lo4, ci4_hi=100 * hi4))
            for dl in sorted({int(plan[c]["delay_ms"]) for c in t_codes}):
                cc = [c for c in t_codes if int(plan[c]["delay_ms"]) == dl]
                rows_delay.append(dict(rule=kind, bank=arm, learner=t, delay_ms=dl, sessions=len(cc),
                                       **{s: 100 * np.mean([m[s][c] for c in cc]) for s in SETS}))

    # ---------------------------------------------------------------- M3
    rows_m3, rows_tr, rows_cs = [], [], []
    for earm, tarm in (("E_GG", "GG"), ("E_TG", "T_G")):
        cc = [c for c in valid if plan[c]["arm"] == earm]
        ev = {s: np.array([int(smax[(tarm, "random_forest", s)][plan[c]["split"]][c] <= float(plan[c]["threshold_m0"]))
                           for c in cc]) for s in SETS}
        d = ev["phys"] - ev["twin"]
        lo, hi = boot_ci(d, rng)
        rows_m3.append(dict(arm=earm, target=f"{tarm}/random_forest", sessions=len(cc), phys=100 * ev["phys"].mean(),
                            twin=100 * ev["twin"].mean(), twin4=100 * ev["twin4"].mean(),
                            diff_phys_twin=100 * d.mean(), ci_lo=100 * lo, ci_hi=100 * hi,
                            discordant_phys_only=int(((ev["phys"] == 1) & (ev["twin"] == 0)).sum()),
                            discordant_twin_only=int(((ev["phys"] == 0) & (ev["twin"] == 1)).sum())))
        orig = np.array([int(plan[c]["original_evades_m0"]) for c in cc])
        rows_cs.append(dict(arm=earm, sessions=len(cc), original_e4_payload=100 * orig.mean(),
                            twin_letters=100 * ev["twin"].mean(), phys_letters=100 * ev["phys"].mean()))
        for arm in ARMS_ALL + ARMS_TOOL:
            for t in TARGETS:
                r = {}
                for s in ("phys", "twin"):
                    d_s = det.get(("any", arm, t, s), {})
                    vals = [1 - d_s[plan[c]["split"]][c] for c in cc if plan[c]["split"] in d_s]
                    r[s] = 100 * float(np.mean(vals)) if vals else float("nan")
                rows_tr.append(dict(arm=earm, bank=arm, learner=t, sessions=len(cc), phys=r["phys"], twin=r["twin"]))

    # ---------------------------------------------------------------- rules R1-R3
    any_rows = [r for r in rows_m2 if r["rule"] == "any" and r["bank"] != "RULE"]
    worst = max(any_rows, key=lambda r: abs(r["diff_phys_twin"]))
    sh = next(r for r in rows_m2 if r["rule"] == "any" and r["bank"] == "RULE" and r["learner"] == "short_hold")
    verdict = dict(
        R1=dict(passed=bool(all(abs(r["diff_phys_twin"]) <= 5 for r in any_rows)), combos=len(any_rows),
                over_5pp=[{k: r[k] for k in ("bank", "learner", "phys", "twin", "diff_phys_twin", "ci_lo", "ci_hi")}
                          for r in any_rows if abs(r["diff_phys_twin"]) > 5],
                worst={k: worst[k] for k in ("bank", "learner", "diff_phys_twin", "ci_lo", "ci_hi")}),
        R2=dict(narrow_claim=bool(sh["diff_phys_twin"] < -10), phys=sh["phys"], twin=sh["twin"],
                diff=sh["diff_phys_twin"], ci=[sh["ci_lo"], sh["ci_hi"]]),
        R3={r["arm"]: dict(within_10pp=bool(abs(r["diff_phys_twin"]) <= 10), phys=r["phys"], twin=r["twin"],
                           diff=r["diff_phys_twin"], ci=[r["ci_lo"], r["ci_hi"]]) for r in rows_m3})

    def wcsv(name, rs):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    wcsv("M1_TIMING.csv", rows_m1)
    wcsv("M2_DETECTION.csv", rows_m2)
    wcsv("M2_BY_DELAY.csv", rows_delay)
    wcsv("M3_EVASION.csv", rows_m3)
    wcsv("M3_TRANSFER.csv", rows_tr)
    wcsv("M3_CONTENT_SUBSTITUTION.csv", rows_cs)
    R.atomic_json(out / "VERDICTS.json", dict(verdict, sessions_valid=len(valid), t_sessions=len(t_codes),
                                             splits=len(splits), bootstrap=dict(B=B, seed=BSEED),
                                             analyzer_sha256=R.sha(Path(__file__)), finished=R.now_iso()))
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
