#!/usr/bin/env python3
"""Phase R A_conf2 known-type stratum (key secondary, reported separately from the novel stratum).
  KX1  González third-party synthesizer sessions re-drawn with a new seed, EXCLUDING every source
       file used in A_conf X1 (read from the 0600 private files; never printed). Conversion = d1.x1_gonzalez.convert('dd').
  KX2  is produced by the unchanged d1/x2_quack_sbu.py with a new seed (driver calls it directly).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from d1.common import write_session  # noqa: E402
from d1.x1_gonzalez import GROUPS, KEYS, SYNTHS, VARIANTS, ZIP, convert  # noqa: E402
from transfer import runner as R  # noqa: E402

A_CONF_X1 = R.V2_OUT_ROOT / "D1_CONF/X1"


def used_members():
    used = set()
    for p in A_CONF_X1.glob("*/private_source.json"):
        used.add(json.loads(p.read_text())["source_member"])
    return used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-cell", type=int, default=1, help="sessions per (synth, variant, group) cell")
    ap.add_argument("--confirmatory", action="store_true")
    a = ap.parse_args()
    R.need(a.confirmatory or 2_500_000_000 <= a.seed < 2_600_000_000, "dev runs must use the dev seed band")
    R.need(not a.confirmatory or a.seed >= 3_000_000_000, "confirmatory seeds must be >= 3e9")
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    used = used_members()
    R.need(len(used) == 250, f"expected 250 A_conf X1 source files, found {len(used)}")
    z = zipfile.ZipFile(ZIP)
    files = defaultdict(list)
    for n in z.namelist():
        if not n.endswith(".csv") or n.endswith("HUMAN.csv") or n in used:
            continue
        g = n.split("/", 1)[0]
        stem = n.rsplit("/", 1)[-1][:-4]
        variant, synth = stem.rsplit("-", 2)[-2], stem.rsplit("-", 1)[-1].replace("Synthesizer", "")
        files[(g, synth, variant)].append(n)
    rng = random.Random(a.seed)
    recs, private = [], []
    for synth in SYNTHS:
        for variant in VARIANTS:
            for g in GROUPS:
                order = sorted(files[(g, synth, variant)])
                rng.shuffle(order)
                k = 0
                for n in order:
                    rows = list(csv.DictReader(io.TextIOWrapper(z.open(n), "utf-8")))
                    if len(rows) < KEYS:
                        continue
                    strokes, rep = convert(rows, convention="dd")
                    sid = f"kx1_{synth.lower()}_{variant.lower()}_{g.lower()}_{k:02d}"
                    recs.append(write_session(out, sid, strokes, scenario=f"kx1_{synth.lower()}",
                                              input_source="conf2_kx1_gonzalez",
                                              metadata=dict(set="KX1", group=g, synth=synth, variant=variant,
                                                            seed=a.seed, keys=KEYS, repairs=rep),
                                              private_metadata=dict(source_member=n)))
                    k += 1
                    if k == a.per_cell:
                        break
                R.need(k == a.per_cell, f"not enough unused files for {g} {synth} {variant}")
    with (out / "KX1_MANIFEST.jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    summ = dict(set="KX1", seed=a.seed, confirmatory=a.confirmatory, sessions=len(recs),
                windows=sum(int(r["window_count"]) for r in recs), excluded_a_conf_files=len(used),
                script_sha256=R.sha(Path(__file__)))
    (out / "KX1_SUMMARY.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
