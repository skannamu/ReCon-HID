#!/usr/bin/env python3
"""D1 X1: González et al. third-party synthesizer sessions -> N10 schema-v2 windows.

Conversion rule (protocols/D1_DESIGN_DRAFT_KO.md): row i = (VK_i, HT_i ms, FT_i ms).
Primary convention "dd" (session 3, 2026-11-30): FT_i = press of key i -> press of key i+1,
so p_0 = 1 s, p_{i+1} = p_i + FT_i, r_i = p_i + HT_i. Evidence (aggregates only): the
corpus' SBU-derived HUMAN files match SBU press->press intervals (median 144 vs 136-146 ms,
negatives 2% vs 0%, Spearman fingerprint with neighbouring holds) and not release->press
(median 36-47 ms, 27-30% negative). Sensitivity convention "ud": p_{i+1} = r_i + FT_i.
Minimal repairs are counted: non-increasing press -> p_prev + 1 ms; same key
re-pressed before release -> r_i = p_next - 1 ms; HT <= 0 -> 1 ms.
Session ids carry no source user id; the source file is kept in a 0600 private file.
Dev runs must use a dev seed (2.5e9 band); confirmatory generation only after D0 freeze.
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
from transfer import runner as R  # noqa: E402

ZIP = Path("/home/js/external_keystroke_datasets/gonzalez/DATASET.zip")
GROUPS = ("GAY", "GUN", "REVIEW", "LSIA", "KM")
SYNTHS = ("Average", "Gaussian", "Histogram", "NonStationaryHistogram", "Uniform")
VARIANTS = ("BetweenSubject", "WithinSubject100", "WithinSubject500", "WithinSubject2500", "WithinSubjectAll")
KEYS = 84
MS = 1_000_000


def convert(rows, keys=KEYS, convention="dd"):
    vk = [int(r["VK"]) for r in rows[:keys]]
    ht = [float(r["HT"]) for r in rows[:keys]]
    ft = [float(r["FT"]) for r in rows[:keys]]
    rep = defaultdict(int)
    p = [1_000 * MS]
    for i in range(1, len(vk)):
        h = ht[i - 1] if ht[i - 1] > 0 else 1.0
        step = ft[i - 1] if convention == "dd" else h + ft[i - 1]
        nxt = p[i - 1] + int(round(step * MS))
        if nxt <= p[i - 1]:
            nxt = p[i - 1] + MS
            rep["press_order"] += 1
        p.append(nxt)
    r = []
    for i in range(len(vk)):
        if ht[i] <= 0:
            rep["nonpositive_hold"] += 1
        rel = p[i] + int(round(max(ht[i], 1.0) * MS))
        # same key pressed again before release -> release just before the re-press
        for j in range(i + 1, len(vk)):
            if p[j] >= rel:
                break
            if vk[j] == vk[i]:
                rel = p[j] - MS
                rep["same_key_overlap"] += 1
                break
        r.append(max(rel, p[i] + MS))
    return list(zip(vk, p, r)), dict(rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-group", type=int, default=2)
    ap.add_argument("--groups", nargs="+", default=list(GROUPS))
    ap.add_argument("--synths", nargs="+", default=list(SYNTHS))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--confirmatory", action="store_true", help="only after D0 freeze")
    ap.add_argument("--ft-convention", choices=("dd", "ud"), default="dd",
                    help="dd = press->press (primary); ud = release->press (sensitivity only)")
    a = ap.parse_args()
    R.need(a.confirmatory or 2_500_000_000 <= a.seed < 2_600_000_000, "dev runs must use the dev seed band")
    R.need(not a.confirmatory or a.seed >= 3_000_000_000, "confirmatory seeds must be >= 3e9")
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    z = zipfile.ZipFile(ZIP)
    files = defaultdict(list)
    for n in z.namelist():
        if not n.endswith(".csv") or n.endswith("HUMAN.csv"):
            continue
        g = n.split("/", 1)[0]
        stem = n.rsplit("/", 1)[-1][:-4]
        variant, synth = stem.rsplit("-", 2)[-2], stem.rsplit("-", 1)[-1].replace("Synthesizer", "")
        files[(g, synth, variant)].append(n)
    rng = random.Random(a.seed)
    records, repairs = [], defaultdict(int)
    for synth in a.synths:
        for variant in a.variants:
            for g in a.groups:
                cand = sorted(files[(g, synth, variant)])
                R.need(cand, f"no files for {g} {synth} {variant}")
                order = cand[:]
                rng.shuffle(order)
                k = 0
                for n in order:
                    rows = list(csv.DictReader(io.TextIOWrapper(z.open(n), "utf-8")))
                    if len(rows) < KEYS:
                        continue
                    strokes, rep = convert(rows, convention=a.ft_convention)
                    sid = f"x1_{synth.lower()}_{variant.lower()}_{g.lower()}_{k:02d}"
                    rec = write_session(out, sid, strokes, scenario=f"x1_{synth.lower()}_{variant.lower()}",
                                        input_source="conf_x1_gonzalez",
                                        metadata=dict(set="X1", group=g, synth=synth, variant=variant, seed=a.seed,
                                                      ft_convention=a.ft_convention,
                                                      keys=KEYS, repairs=rep),
                                        private_metadata=dict(source_member=n))
                    records.append(rec)
                    for kk, v in rep.items():
                        repairs[kk] += v
                    k += 1
                    if k == a.per_group:
                        break
                R.need(k == a.per_group, f"not enough >= {KEYS}-row files for {g} {synth} {variant}")
    man = out / "X1_MANIFEST.jsonl"
    with man.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    summ = dict(set="X1", seed=a.seed, confirmatory=a.confirmatory, ft_convention=a.ft_convention,
                sessions=len(records),
                windows=sum(r["window_count"] for r in records), repairs=dict(repairs),
                zip_sha256=None, script_sha256=R.sha(Path(__file__)))
    (out / "X1_SUMMARY.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
