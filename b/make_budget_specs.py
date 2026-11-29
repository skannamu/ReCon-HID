#!/usr/bin/env python3
"""B9 budget curve specs (R-optional, descriptive): cumulative 2x2 / S-MIX banks of the
first k rounds (k = 1..5 -> 192, 384, 576, 768, 960 windows) for every split, in the
runner's spec format. Deterministic; reuses the runner bank plugins' item order."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

X_BANKS = {"RR": "rq2:random_iterative", "GR": "ablation:guided_window_random_parent",
           "RG": "ablation:random_window_guided_parent", "GG": "rq2:recon_hid", "SMIX": "rq2:static_mixed"}
FAMILIES = ["burst_pause", "constant_fast", "correction_heavy", "jittered_mimic", "overlap_dense", "shortcut_heavy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    splits = sorted(p.name for p in (R.V2_OUT_ROOT / "B_MAIN").glob("test_*__cal_*"))
    R.need(len(splits) == 90, "splits")
    n = 0
    for sp in splits:
        info = R.split_inputs(sp)
        for arm, tok in X_BANKS.items():
            bank = R.resolve_bank(tok, sp, info)
            items = bank["items"]
            R.need(len(items) == 5, f"{arm} {sp}: expected 5 round items, got {len(items)}")
            for k in range(1, 5):  # 5 rounds = the existing 960 bank
                spec = dict(name=f"{arm}_B{192 * k}", arm=f"{arm}_B{192 * k}", split=sp, expect_windows=192 * k, expect_families=FAMILIES,
                            items=[dict(path=it["path"], sha256=it["sha256"], rows=it.get("rows"))
                                   for it in items[:k]])
                d = out / sp
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{arm}_B{192 * k}.json").write_text(json.dumps(spec, indent=1) + "\n")
                n += 1
    print("specs", n)


if __name__ == "__main__":
    main()
