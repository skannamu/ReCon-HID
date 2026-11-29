#!/usr/bin/env python3
"""Build Phase B spec banks for every split (protocols/B_BANK_SPECS_PROTOCOL.json).

Outputs <out>/<split>/<NAME>.json in the runner's spec format
({name, arm, split, items:[{path, sha256, rows}], expect_windows, expect_families}).
Deterministic: no random numbers are used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

STAGE2 = ("constant", "gaussian", "empirical")
STAGE2_FAMILIES = tuple("journal_" + m for m in STAGE2)  # scenario labels of Stage-2 windows
X_BANKS = {"RR": "rq2:random_iterative", "GR": "ablation:guided_window_random_parent",
           "RG": "ablation:random_window_guided_parent", "GG": "rq2:recon_hid", "SMIX": "rq2:static_mixed"}


def rows_of(path):
    from src.data_v2 import FeatureV2WindowDataset
    ds, _ = FeatureV2WindowDataset.from_paths([Path(path)])
    return [(s.row_number, s.session_id) for s in ds]


def half_round(path, keep=96):
    rank, ranked = {}, []
    for row, sess in rows_of(path):  # file order
        r = rank.get(sess, 0)
        rank[sess] = r + 1
        ranked.append((r % 2, r, row))
    ranked.sort()
    sel = sorted(row for _, _, row in ranked[:keep])
    R.need(len(sel) == keep, f"half-round count {len(sel)} in {path}")
    return sel


def x480(bank):
    return [dict(path=it["path"], sha256=it["sha256"], rows=half_round(it["path"]), round=it.get("round"))
            for it in bank["items"]]


def stat_n(bank, per_method):
    by_m = {}
    for it in bank["items"]:
        by_m.setdefault(it["method"], []).append(it)
    items = []
    for m in STAGE2:
        its = sorted(by_m[m], key=lambda x: x["candidate_id"])
        n = len(its)
        base = per_method // n
        extra = per_method - n * base
        for i, it in enumerate(its):
            k = base + 1 if i < extra else base
            rs = [row for row, _ in rows_of(it["path"])]
            pos = sorted({int(round(v)) for v in np.linspace(0, len(rs) - 1, k)})
            R.need(len(pos) == k, "stat positions not unique")
            items.append(dict(path=it["path"], sha256=it["sha256"], rows=[rs[p] for p in pos],
                              method=m, candidate_id=it["candidate_id"]))
    R.need(sum(len(i["rows"]) for i in items) == 3 * per_method, "stat total")
    return items


def write(out, split, name, arm, items, families):
    n = sum(len(i["rows"]) for i in items)
    spec = dict(name=name, arm=arm, split=split, items=items, expect_windows=n,
                expect_families=sorted(families), protocol="protocols/B_BANK_SPECS_PROTOCOL.json")
    p = out / split / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    R.atomic_json(p, spec)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    info = R.split_inputs(a.split)
    fam = set(info["train_families"])
    stat = R.resolve_bank("stage2:cge", a.split, info)
    s960, s480 = stat_n(stat, 320), stat_n(stat, 160)
    counts = {"STAT960": write(out, a.split, "STAT960", "STAT960", s960, STAGE2_FAMILIES),
              "STAT480": write(out, a.split, "STAT480", "STAT480", s480, STAGE2_FAMILIES)}
    for arm, tok in X_BANKS.items():
        half = x480(R.resolve_bank(tok, a.split, info))
        counts[arm + "480"] = write(out, a.split, arm + "480", arm + "480", half, fam)
        counts["H_" + arm] = write(out, a.split, "H_" + arm, "H_" + arm, s480 + half, fam | set(STAGE2_FAMILIES))
    R.need(all(v == (960 if k.startswith(("H_", "STAT960")) else 480) for k, v in counts.items()), f"counts {counts}")
    print("SPECS_OK", a.split, counts, flush=True)


if __name__ == "__main__":
    main()
