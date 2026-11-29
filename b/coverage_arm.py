#!/usr/bin/env python3
"""B5: defender-free coverage arm (R-optional). Same generator, budget and round seeds as
the RR run of each split; only the parent rule differs: parents are the most novel
candidates of the previous round (novelty = mean standardised policy-space distance to
the 5 nearest policies in the archive of all candidates generated so far; standardised by
the generator's clamp ranges), with the same family coverage rule as the original arms
(family_diverse_take, 8 parents). No defender is used. Round 0 = the RR run's shared
round-0 bank; rounds 1-4 select 192 windows uniformly at random from the new pool
(default_rng([20261130, split ordinal, round])). Output: runner spec <out>/<split>/B5_COVER.json
plus the generated pools (needed by the spec)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

RQ2 = Path("/data/reconhid_js/reruns/N10_RQ2_NEW_RUNS")
PARAMS = {"inter_key_mean_ms": (6, 350), "inter_key_jitter_ms": (0, 140), "hold_mean_ms": (2, 260),
          "hold_jitter_ms": (0, 100), "pause_probability": (0, .35), "pause_mean_ms": (250, 2500),
          "correction_probability": (0, .4), "modifier_probability": (0, .45), "repeat_probability": (0, .2),
          "overlap_probability": (0, .95)}
FAMILIES = ["burst_pause", "constant_fast", "correction_heavy", "jittered_mimic", "overlap_dense", "shortcut_heavy"]


def vec(policy):
    return np.array([(float(policy[k]) - lo) / (hi - lo) for k, (lo, hi) in PARAMS.items()])


def novelty_rank(entries, archive, k=5):
    A = np.array([vec(e["policy"]) for e in archive])
    out = []
    for e in entries:
        d = np.sqrt(((A - vec(e["policy"])) ** 2).sum(1))
        d = np.sort(d[d > 1e-12])[:k]
        out.append((-float(d.mean()), str(e["candidate_id"]), e))
    return [x[2] for x in sorted(out, key=lambda x: x[:2])]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    from src.coevolution_v9.raw_attack_generator import RawAttackGenerationConfig, generate_raw_attack_pool
    from src.coevolution_v9.selection_strategies import family_diverse_take
    from src.data_v2 import FeatureV2WindowDataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    R.need(not (out / "DONE").exists(), "done")
    out.mkdir(parents=True, exist_ok=True)
    splits = sorted(p.name for p in (R.V2_OUT_ROOT / "B_MAIN").glob("test_*__cal_*"))
    si = splits.index(a.split)
    rr = RQ2 / f"n10_rq2_smoke_n10_rq2_paper_fullrun_v1_{a.split}" / a.split / "random_iterative/fixed_training"
    r0 = rr / "round_00"
    hn = r0 / "weakness/hard_negatives/window.csv"
    items = [dict(path=str(hn), sha256=sha(hn), rows=None)]
    man0 = json.loads((r0 / "round_manifest.json").read_text())
    pool_man = Path(next((r0 / "attacks").rglob("attack_manifest.jsonl")))
    entries = [json.loads(l) for l in pool_man.read_text().splitlines() if l.strip()]
    archive = list(entries)
    log = []
    for k in range(1, 5):
        parents = family_diverse_take(novelty_rank(entries, archive), limit=8, require_full_coverage=True)
        R.need(len(parents) == 8, "parent budget")
        pp = out / f"round_{k:02d}_parents.jsonl"
        pp.write_text("".join(json.dumps(e) + "\n" for e in parents))
        mk = json.loads((rr / f"round_{k:02d}/round_manifest.json").read_text())["config"]["attack_generation"]
        info = generate_raw_attack_pool(
            output_root=out / f"round_{k:02d}", round_name=f"B5_A{k}",
            config=RawAttackGenerationConfig(candidates=int(mk["candidates"]),
                                             keystrokes_per_candidate=int(mk["keystrokes_per_candidate"]),
                                             seed=int(mk["seed"]), generation=int(mk["generation"]),
                                             mutation_strength=float(mk["mutation_strength"]),
                                             parent_policy_path=str(pp), families=tuple(FAMILIES)))
        entries = [json.loads(l) for l in Path(info["manifest_path"]).read_text().splitlines() if l.strip()]
        archive += entries
        pool = []
        for e in entries:
            ds, _ = FeatureV2WindowDataset.from_paths([e["window_path"]])
            pool += [(e["window_path"], s.row_number) for s in ds]
        rng = np.random.default_rng([20261130, si, k])
        pick = sorted(rng.choice(len(pool), 192, replace=False))
        by = {}
        for i in pick:
            by.setdefault(pool[i][0], []).append(int(pool[i][1]))
        items += [dict(path=p, sha256=sha(p), rows=sorted(r)) for p, r in by.items()]
        fams = [e["family"] for e in parents]
        log.append(dict(round=k, seed=int(mk["seed"]), pool_windows=len(pool),
                        parent_families={f: fams.count(f) for f in sorted(set(fams))},
                        archive_size=len(archive)))
    spec = dict(name="B5_COVER", arm="B5_COVER", split=a.split, expect_windows=960, expect_families=FAMILIES,
                items=items)
    (out / "B5_COVER.json").write_text(json.dumps(spec, indent=1) + "\n")
    R.atomic_json(out / "RECEIPT.json", dict(split=a.split, rounds=log, script_sha256=R.sha(Path(__file__)),
                                             round0_source=str(hn), finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, flush=True)


if __name__ == "__main__":
    main()
