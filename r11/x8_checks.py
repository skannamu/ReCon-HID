#!/usr/bin/env python3
"""X8 (2026-12-02, post hoc, descriptive; pre-registered in working/LOG.md): (i) participant-bootstrap 95%
intervals for false alarms per hour of the deployable choice (fa_limit 1) per bank x learner, for the
Calibration (R1B, R10_PERSIST_CAL) and enrolment (R1C, R10_PERSIST_ENR) curves; (ii) Study 2 development
effects (R6 POWER_V2, human-timing proxy) against the confirmatory effects (R7 CONF2_RESULTS)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

O = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
OUT = O / "R11_X8"
OUT.mkdir(exist_ok=True)
res = {}
rng = np.random.default_rng(20261202)
for name in ("R1B_CURVES", "R1C_ENR_CURVES", "R10_PERSIST_CAL", "R10_PERSIST_ENR"):
    rows = [r for r in csv.DictReader(open(O / name / "SUMMARY_DEPLOYABLE.csv")) if r["fa_limit"] == "1" and r["level"] == "participant"]
    by = {}
    for r in rows:
        by.setdefault((r["bank"], r["target"]), []).append(float(r["test_fa_per_hour"]))
    out = {}
    for k, v in sorted(by.items()):
        v = np.array(v)
        assert len(v) == 10, (name, k, len(v))
        bs = v[rng.integers(0, 10, (20000, 10))].mean(1)
        lo, hi = np.quantile(bs, [0.025, 0.975])
        out[f"{k[0]}|{k[1]}"] = dict(mean=float(v.mean()), lo=float(lo), hi=float(hi), pmin=float(v.min()), pmax=float(v.max()))
    los = [x["lo"] for x in out.values()]
    res[name] = dict(n_bank_learner=len(out), min_lower=float(min(los)), max_upper=float(max(x["hi"] for x in out.values())),
                     n_lower_below_1=int(sum(l < 1 for l in los)), mean_range=[float(min(x["mean"] for x in out.values())),
                                                                             float(max(x["mean"] for x in out.values()))],
                     rows=out)
pw = json.load(open(O / "R6_MAIN/ANALYSIS/POWER_V2.json"))
cf = json.load(open(O / "R7_CONF2/ANALYSIS/CONF2_RESULTS.json"))
res["dev_vs_conf"] = dict(dev_H=pw["H"]["effects"], dev_P=pw["P"]["effects"],
                          conf_primary=cf["primary"], conf_key_secondary=cf["key_secondary"])
json.dump(res, open(OUT / "X8_RESULTS.json", "w"), indent=1)
for n in ("R1B_CURVES", "R1C_ENR_CURVES", "R10_PERSIST_CAL", "R10_PERSIST_ENR"):
    r = res[n]
    print(n, "n", r["n_bank_learner"], "mean range %.2f-%.2f" % tuple(r["mean_range"]), "min lower %.2f" % r["min_lower"],
          "max upper %.2f" % r["max_upper"], "lower<1:", r["n_lower_below_1"])
print(json.dumps(cf["primary"])[:600])
print(json.dumps(cf["key_secondary"])[:900])
