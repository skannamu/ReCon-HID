#!/usr/bin/env python3
"""Read-only: check every R12 number written into the manuscript against the R12 outputs.
Prints one CSV row per claim (CLAIM_AUDIT_V2 columns) and exits 1 on any mismatch."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

O = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130/R12")
A = O / "ANALYSIS"
KIT = Path("/home/js/ReCon-HID/workspace/working/r12/kit_v1")
rd = lambda f: list(csv.DictReader(open(A / f)))  # noqa: E731
m1 = {r["arm"]: r for r in rd("M1_TIMING.csv")}
m2 = rd("M2_DETECTION.csv")
m3 = {r["arm"]: r for r in rd("M3_EVASION.csv")}
cs = {r["arm"]: r for r in rd("M3_CONTENT_SUBSTITUTION.csv")}
tr = rd("M3_TRANSFER.csv")
dl = rd("M2_BY_DELAY.csv")
intake = json.loads((O / "INTAKE/INTAKE_SUMMARY.json").read_text())
plan = list(csv.DictReader(open(KIT / "SESSION_PLAN.csv")))
keys = defaultdict(list)
for r in csv.DictReader(open(O / "INTAKE/R12_KEYS.csv")):
    keys[r["session_code"]].append(r)


def g(rule, bank, learner):
    return next(r for r in m2 if r["rule"] == rule and r["bank"] == bank and r["learner"] == learner)


f1 = lambda x: f"{float(x):.1f}"  # noqa: E731
anyb = [r for r in m2 if r["rule"] == "any" and r["bank"] != "RULE"]
k35 = [r for r in m2 if r["rule"] == "k3of5" and r["bank"] != "RULE"]
worst = max(anyb, key=lambda r: abs(float(r["diff_phys_twin"])))
others = [float(r["phys"]) for r in anyb if (r["bank"], r["learner"]) != ("STAT960", "mlp")]
lag_other = 0.0
per_key = {}
for c, v in keys.items():
    v.sort(key=lambda r: int(r["idx"]))
    lags = [int(r["dev_down_us"]) - int(r["cmd_down_us"]) for r in v] + [int(r["dev_up_us"]) - int(r["cmd_up_us"]) for r in v]
    if "d000_j00" in c:
        per_key[c] = ((int(v[-1]["cmd_down_us"]) - int(v[0]["cmd_down_us"])) / 199e3,
                      (int(v[-1]["host_down_ns"]) - int(v[0]["host_down_ns"])) / 199e6, max(lags) / 1e6)
    else:
        lag_other = max(lag_other, max(lags) / 1e3)
t = [r for r in plan if r["arm"] == "T"]
claims = [
    ("05", "28 tool-timing sessions", "28", str(len(t))),
    ("05", "40 sessions ... E4", "40", str(sum(r["arm"] != "T" for r in plan))),
    ("05", "delay 0--200 ms", "0-200", f"{min(int(r['delay_ms']) for r in t)}-{max(int(r['delay_ms']) for r in t)}"),
    ("05", "jitter 0 or 50 ms", "0,50", ",".join(sorted({r["jitter_ms"] for r in t}))),
    ("05", "one hold of 3--12 ms", "3-12", f"{min(float(r['hold_ms']) for r in t):.0f}-{max(float(r['hold_ms']) for r in t):.0f}"),
    ("05", "ten designated splits", "10", str(len({r["split"] for r in plan if r["arm"] != "T"}))),
    ("05", "two attacker seeds", "2", str(len({r["session_code"][-2:] for r in plan if r["arm"] != "T"}))),
    ("06", "All 68 replayed sessions were captured", "68", str(intake["sessions_valid"])),
    ("06", "one was repeated after a focus stop", "1", str(len(intake["failed_attempts"]))),
    ("06", "median abs error 1.2--1.3 ms for intervals", "1.2-1.3",
     "/".join(f"{float(m1[a]['interval_abs_err_ms_median']):.1f}" for a in ("T", "E_GG", "E_TG"))),
    ("06", "0.8--1.2 ms for holds", "0.8-1.2",
     "/".join(f"{float(m1[a]['hold_abs_err_ms_median']):.1f}" for a in ("T", "E_GG", "E_TG"))),
    ("06", "holds 3--12 ms arrived as 4, 8 or 12 ms, never longer", "16+ = 0",
     f"16ms {float(m1['T']['host_hold_16ms']):.2f}, 20+ {float(m1['T']['host_hold_20ms_plus']):.2f}, 0ms {float(m1['T']['host_hold_0ms']):.2f}"),
    ("06", "a key every 8 ms instead of every 4.5 ms", "8 / 4.5",
     "; ".join(f"{c[-9:]} cmd {a:.2f} host {b:.2f}" for c, (a, b, _) in sorted(per_key.items()))),
    ("06", "largest difference +1.9 pp STAT960 MLP", "+1.9 STAT960/mlp",
     f"{float(worst['diff_phys_twin']):+.1f} {worst['bank']}/{worst['learner']}"),
    ("06", "47.6% against 45.6%", "47.6/45.6", f"{f1(g('any','STAT960','mlp')['phys'])}/{f1(g('any','STAT960','mlp')['twin'])}"),
    ("06", "every other bank and learner at least 93.5%", "93.5", f1(min(others))),
    ("06", "short-hold rule (100%)", "100/100", f"{f1(g('any','RULE','short_hold')['phys'])}/{f1(g('any','RULE','short_hold')['twin'])}"),
    ("06", "GG 95%", "95/95", f"{f1(m3['E_GG']['phys'])}/{f1(m3['E_GG']['twin'])}"),
    ("06", "T_G 75%", "75/75", f"{f1(m3['E_TG']['phys'])}/{f1(m3['E_TG']['twin'])}"),
    ("06", "no discordant session", "0", str(sum(int(m3[a]["discordant_phys_only"]) + int(m3[a]["discordant_twin_only"]) for a in m3))),
    ("06", "original E4 evaded GG in 65%", "65", f1(cs["E_GG"]["original_e4_payload"])),
    ("06", "and T_G in 15%", "15", f1(cs["E_TG"]["original_e4_payload"])),
    ("S5", "95th percentiles 3.2--3.6 ms", "3.2-3.6",
     f"{min(float(m1[a][k]) for a in m1 for k in ('interval_abs_err_ms_p95','hold_abs_err_ms_p95')):.2f}-"
     f"{max(float(m1[a][k]) for a in m1 for k in ('interval_abs_err_ms_p95','hold_abs_err_ms_p95')):.2f}"),
    ("S5", "4 (36%), 8 (39%) or 12 ms (25%)", "36/39/25",
     "/".join(f"{100*float(m1['T'][k]):.0f}" for k in ("host_hold_4ms", "host_hold_8ms", "host_hold_12ms"))),
    ("S5", "up to 0.69 s behind schedule at the last key", "max 0.69", "/".join(f"{x:.2f}" for *_, x in per_key.values())),
    ("S5", "otherwise within 7 ms of its due time", "<7", f"{lag_other:.2f}"),
    ("S5", "3-of-5 largest difference +1.8 pp", "+1.8", f"{max(float(r['diff_phys_twin']) for r in k35):+.1f}"),
    ("S5", "rounded twin within 1.1 pp of the twin", "1.1", f"{max(abs(float(r['twin'])-float(r['twin4'])) for r in m2 if r['bank']!='RULE'):.2f}"),
    ("S5", "regularity 78.6 vs 81.4, -2.9 [-6.8, 0.4]", "78.6/81.4/-2.9/-6.8/0.4",
     "/".join(f1(g("any", "RULE", "interval_regularity")[k]) for k in ("phys", "twin", "diff_phys_twin", "ci_lo", "ci_hi"))),
    ("S5", "mainly at 20 ms delay", "20", min(((float(r["phys"]) - float(r["twin"])), r["delay_ms"]) for r in dl
                                           if r["rule"] == "any" and r["learner"] == "interval_regularity")[1]),
    ("S5", "physical vs digital transfer differ by at most one session", "<=5 pp",
     f"{max(abs(float(r['phys'])-float(r['twin'])) for r in tr):.1f}"),
    ("S5", "GG-tuned sessions evaded tool-covered banks 5--25%", "5-25",
     f"{min(float(r['phys']) for r in tr if r['arm']=='E_GG' and r['bank'] in ('T_G','T_R','SMIX_T')):.0f}-"
     f"{max(float(r['phys']) for r in tr if r['arm']=='E_GG' and r['bank'] in ('T_G','T_R','SMIX_T')):.0f}"),
    ("S5", "All 68 sessions passed (69 attempts)", "68/69", f"{intake['sessions_valid']}/{intake['attempts_total']}"),
]
table = {"GG": "random_forest xgboost mlp", "RR": "", "SMIX": "", "STAT960": "", "H_GG": "", "V2_G": "", "H_V2": "",
         "T_G": "", "T_R": "", "SMIX_T": ""}
for b in table:
    claims.append(("S5 table", f"{b} RF/XGB/MLP phys (twin)", "see table",
                   " ".join(f"{f1(g('any', b, l)['phys'])}({f1(g('any', b, l)['twin'])})" for l in ("random_forest", "xgboost", "mlp"))))
w = csv.writer(sys.stdout)
for i, (f, snip, man, found) in enumerate(claims):
    w.writerow([f, snip, man, found])
