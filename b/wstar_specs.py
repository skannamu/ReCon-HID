#!/usr/bin/env python3
"""B7: offline window re-selection W* from the stored round pools (no GPU, no retraining of
the source loop). For each split, source run and round k = 0..4: the full candidate pool of
that round, scored by the run's own frozen defender D_k (attack_predictions.csv), is ordered
bypass-first (is_bypass desc), then by decision score ascending, then global_index; windows
are taken in that order with at most 16 per session until 192. W*G uses the guided-parent
pools of the GG run (rq2 recon_hid), W*R the random-parent pools of the GR run (ablation
guided_window_random_parent). Gate statistics versus the original selections (the plan's C1
gate): share of selected windows that differ, and the bypass share of W* versus original.
B4 (same script, same pools): ALLWIN_G / ALLWIN_R = 192 windows per round drawn uniformly
without replacement from the same pool (numpy default_rng([20261130, split ordinal, round,
source index])), i.e. no window selection; together with the original GG/GR selection and
W* this isolates window selection while holding the pool and defender trajectory fixed.
Outputs runner spec files <out>/<split>/{WSTAR_G,WSTAR_R,ALLWIN_G,ALLWIN_R}.json and GATE.json."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

RQ2 = Path("/data/reconhid_js/reruns/N10_RQ2_NEW_RUNS")
ABL = Path("/data/reconhid_js/reruns/N10_ABLATION_NEW_RUNS")
SOURCES = {"WSTAR_G": (RQ2, "n10_rq2_smoke_n10_rq2_paper_fullrun_v1_{s}", "recon_hid"),
           "WSTAR_R": (ABL, "n10_rq2_smoke_ablation_fullv1_{s}", "guided_window_random_parent")}
CAP, BUDGET = 16, 192
FAMILIES = ["burst_pause", "constant_fast", "correction_heavy", "jittered_mimic", "overlap_dense", "shortcut_heavy"]
_sha = {}


def sha(p):
    if p not in _sha:
        _sha[p] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    return _sha[p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    splits = sorted(p.name for p in (R.V2_OUT_ROOT / "B_MAIN").glob("test_*__cal_*"))
    import numpy as np
    gate = []
    for si, sp in enumerate(splits):
        for so, (name, (root, pat, method)) in enumerate(SOURCES.items()):
            run = root / pat.format(s=sp) / sp / method / "fixed_training"
            items = defaultdict(list)
            uitems = defaultdict(list)
            for k in range(5):
                w = run / f"round_{k:02d}" / "weakness"
                pool = list(csv.DictReader(open(w / "attack_predictions.csv")))
                orig = {(r["source_window_path"], int(r["source_row_number"]))
                        for r in map(json.loads, open(w / "hard_negatives/lineage.jsonl"))}
                pool.sort(key=lambda r: (-int(r["is_bypass"]), float(r["decision_score"]), int(r["global_index"])))
                per, sel = defaultdict(int), []
                for r in pool:
                    if per[r["session_id"]] < CAP:
                        per[r["session_id"]] += 1
                        sel.append(r)
                    if len(sel) == BUDGET:
                        break
                R.need(len(sel) == BUDGET, f"{sp} {name} round {k}: only {len(sel)}")
                keys = {(r["source_window_path"], int(r["source_row_number"])) for r in sel}
                orig_rows = [r for r in pool if (r["source_window_path"], int(r["source_row_number"])) in orig]
                gate.append(dict(split=sp, bank=name, round=k, pool=len(pool), changed_share=1 - len(keys & orig) / BUDGET,
                                 bypass_wstar=sum(int(r["is_bypass"]) for r in sel) / BUDGET,
                                 bypass_orig=sum(int(r["is_bypass"]) for r in orig_rows) / max(len(orig_rows), 1),
                                 bypass_pool=sum(int(r["is_bypass"]) for r in pool) / len(pool),
                                 sessions_wstar=len(per), sessions_orig=len({r["session_id"] for r in orig_rows})))
                for r in sel:
                    items[r["source_window_path"]].append(int(r["source_row_number"]))
                rng = np.random.default_rng([20261130, si, k, so])
                for i in sorted(rng.choice(len(pool), BUDGET, replace=False)):
                    uitems[pool[i]["source_window_path"]].append(int(pool[i]["source_row_number"]))
            d = out / sp
            d.mkdir(parents=True, exist_ok=True)
            for nm, its in ((name, items), (name.replace("WSTAR", "ALLWIN"), uitems)):
                spec = dict(name=nm, arm=nm, split=sp, expect_windows=BUDGET * 5, expect_families=FAMILIES,
                            items=[dict(path=p, sha256=sha(p), rows=sorted(rows)) for p, rows in its.items()])
                (d / f"{nm}.json").write_text(json.dumps(spec, indent=1) + "\n")
    with open(out / "GATE_ROWS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(gate[0]))
        w.writeheader()
        w.writerows(gate)
    summ = {}
    for name in SOURCES:
        g = [x for x in gate if x["bank"] == name]
        bo = np.mean([x["bypass_orig"] for x in g])
        bw = np.mean([x["bypass_wstar"] for x in g])
        summ[name] = dict(changed_share_mean=float(np.mean([x["changed_share"] for x in g])),
                          bypass_orig_mean=float(bo), bypass_wstar_mean=float(bw),
                          bypass_ratio=float(bw / bo) if bo > 0 else None,
                          gate_window_change_ge_25pct=bool(np.mean([x["changed_share"] for x in g]) >= 0.25),
                          gate_bypass_x2=bool(bo > 0 and bw / bo >= 2))
    (out / "GATE.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
