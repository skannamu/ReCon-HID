#!/usr/bin/env python3
"""R6: H_V2 = STAT480 (Phase B spec, unchanged) + V2_G480 (96 windows of each of the 5 V2_G round files,
chosen with the Phase B half_round rule: alternate within-session ranks, file order). Deterministic."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE_ROOT = Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code")
sys.path.insert(0, str(CODE_ROOT))
from b.make_bank_specs import half_round  # noqa: E402
from transfer import runner as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--loops", required=True, help="<root>/loops containing <split>/V2_<cfg>_G.json")
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    d = Path(a.loops) / a.split
    stat = json.loads((R.V2_OUT_ROOT / "B_SPECS" / a.split / "STAT480.json").read_text())
    g = json.loads((d / f"V2_{a.config}_G.json").read_text())
    R.need(len(g["items"]) == 5, "V2_G rounds")
    half = [dict(path=it["path"], sha256=it["sha256"], rows=half_round(it["path"])) for it in g["items"]]
    items = stat["items"] + half
    n = sum(len(i["rows"]) for i in items)
    R.need(n == 960, f"H_V2 size {n}")
    spec = dict(name="H_V2", arm="H_V2", split=a.split, items=items, expect_windows=960,
                expect_families=sorted(set(stat["expect_families"]) | set(g["expect_families"])))
    R.atomic_json(d / "H_V2.json", spec)
    print("H_V2_OK", a.split, flush=True)


if __name__ == "__main__":
    main()
