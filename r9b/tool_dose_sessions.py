#!/usr/bin/env python3
"""R9b: session-pooled version (each session counts once; jitter cells not averaged separately).
Tool-stratum dose-response (D0-v2 key secondary 'tool stratum', descriptive): session detection
(any window over the Calibration 1% threshold) and window TPR of the NT sessions (DuckyScript 3.0 /
Flipper BadUSB timing emulation) by STRING_DELAY (and jitter), per arm x target; participant macro."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code")
from transfer import runner as R
O = R.V2_OUT_ROOT
proto = json.loads((Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code/protocols/CONFIRMATORY_PROTOCOL_V2.json")).read_text())
arms = proto["evaluation"]["arms"]
meta = {}
for p in (O / "R7_ACONF2/NT").glob("nt_*/metadata.json"):
    m = json.loads(p.read_text())
    meta[m["session_id"]] = m
splits = sorted(p.name for p in (O / "R7_CONF2").glob("test_*__cal_*"))
acc = defaultdict(lambda: defaultdict(list))
for sp in splits:
    part = sp.removeprefix("test_").split("__cal_")[0]
    idx = np.load(O / "R7_CONF2" / sp / "private/index.npz")
    sess = idx["NT_session"]
    for arm, (root, bd) in arms.items():
        for t in ("random_forest", "xgboost", "mlp"):
            sv = np.load(O / root / sp / bd / t / "seed20261107/scores.npz")
            thr = dict(zip([round(float(x), 4) for x in sv["target_fprs"]], sv["thresholds"]))[0.01]
            sc = np.load(O / "R7_CONF2" / sp / root.replace("/", "_") / bd / t / "scores_conf2.npz")["NT"]
            det = sc > thr
            for s in np.unique(sess):
                m = meta[s]
                key = (arm, t, int(m["string_delay_ms"]), "sess")
                acc[key][part].append(float(det[sess == s].any()))
                keyw = (arm, t, int(m["string_delay_ms"]), "win")
                acc[keyw][part].append(float(det[sess == s].mean()))
rows = []
for k, d in acc.items():
    rows.append(dict(arm=k[0], target=k[1], string_delay_ms=k[2], jitter_or_win=k[3],
                     value=100 * float(np.mean([np.mean(v) for v in d.values()])), participants=len(d)))
out = O / "R9B_TOOL_SESSIONS"
out.mkdir(exist_ok=True)
with open(out / "TOOL_DOSE.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# compact print: session detection pooled over jitter, mean over targets
tab = defaultdict(dict)
for k, d in acc.items():
    if k[3] == "win":
        continue
    tab[(k[0], k[2])].setdefault(k[1], []).append(np.mean([np.mean(v) for v in d.values()]))
delays = sorted({k[1] for k in tab})
print("arm      " + " ".join(f"{x:>6d}" for x in delays))
for arm in ("GG", "RR", "SMIX", "STAT960", "H_GG", "V2_G", "H_V2"):
    print(f"{arm:8s} " + " ".join(f"{100*np.mean([np.mean(v) for v in tab[(arm, dl)].values()]):6.1f}" for dl in delays))
