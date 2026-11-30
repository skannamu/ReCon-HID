#!/usr/bin/env python3
"""Baseline for session-level attack detection: the same 'any window over the Calibration 1% threshold'
rule applied to Test-normal typing cut into non-overlapping 84-keystroke segments (the A_conf2 session
length); a segment alarms if any 50-key window fully inside it exceeds the threshold. Participant macro."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code")
from transfer import runner as R
O = R.V2_OUT_ROOT
proto = json.loads(Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code/protocols/CONFIRMATORY_PROTOCOL_V2.json").read_text())
SEG = 84
acc = defaultdict(lambda: defaultdict(list))
splits = sorted(p.name for p in (O / "B_MAIN").glob("test_*__cal_*"))
for sp in splits:
    part = sp.removeprefix("test_").split("__cal_")[0]
    for arm, (root, bd) in proto["evaluation"]["arms"].items():
        wi = np.load(O / root / sp / "private/window_index.npz")
        sess, st, en = wi["test_session"], wi["test_start_k"], wi["test_end_k"]
        seg = st // SEG
        inside = (en // SEG) == seg
        key = np.char.add(sess.astype(str), np.char.add("#", seg.astype(str)))
        for t in ("random_forest", "xgboost", "mlp"):
            sv = np.load(O / root / sp / bd / t / "seed20261107/scores.npz")
            thr = dict(zip([round(float(x), 4) for x in sv["target_fprs"]], sv["thresholds"]))[0.01]
            det = (sv["test"] > thr) & inside
            u, inv = np.unique(key[inside], return_inverse=True)
            alarm = np.bincount(inv, weights=det[inside].astype(float)) > 0
            acc[(arm, t)][part].append(float(alarm.mean()))
rows = [dict(arm=a, target=t, segment_false_alarm=100 * float(np.mean([np.mean(v) for v in d.values()])))
        for (a, t), d in acc.items()]
out = O / "R9_TOOL_DOSE"
out.mkdir(exist_ok=True)
with open(out / "NORMAL_SEGMENT_BASELINE.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for arm in ("GG", "RR", "SMIX", "STAT960", "H_GG", "V2_G", "H_V2"):
    v = [r["segment_false_alarm"] for r in rows if r["arm"] == arm]
    print(arm, round(float(np.mean(v)), 1), [round(r["segment_false_alarm"], 1) for r in rows if r["arm"] == arm])
