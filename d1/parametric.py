#!/usr/bin/env python3
"""D1 N and R sets with the unchanged N10 raw-event generator.

N: two pre-declared new families (protocols/D1_DESIGN_DRAFT_KO.md). The generator's
policy.validate() only accepts the nine N10 family names, and _generate_raw_events
never reads policy.family, so the N policies are generated under the placeholder
label 'jittered_mimic' while the window scenario carries the new family name.
Seeds and mutation follow generate_raw_attack_pool (mutation 0.10 once, generation
10000, candidate seed = seed + 10000*100003 + index*997).
R: the three held-out families through generate_raw_attack_pool exactly as A_final
(24 candidates x 84 keystrokes, mutation 0.10), only the seed is new.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from d1.common import write_events_session  # noqa: E402
from transfer import runner as R  # noqa: E402

N_FAMILIES = {
    "metronome_slow": dict(inter_key_mean_ms=260.0, inter_key_jitter_ms=6.0, hold_mean_ms=95.0, hold_jitter_ms=5.0,
                           pause_probability=0.01, pause_mean_ms=600.0, correction_probability=0.01,
                           modifier_probability=0.0, repeat_probability=0.0, overlap_probability=0.02),
    "staccato_burst": dict(inter_key_mean_ms=55.0, inter_key_jitter_ms=40.0, hold_mean_ms=22.0, hold_jitter_ms=8.0,
                           pause_probability=0.22, pause_mean_ms=320.0, correction_probability=0.12,
                           modifier_probability=0.0, repeat_probability=0.06, overlap_probability=0.0),
}
GENERATION = 10_000
KEYS = 84


def gen_n(out, seed, per_family):
    from src.coevolution_v9.raw_attack_generator import RawAttackPolicy, _generate_raw_events, mutate_policy
    rng = np.random.default_rng(seed)
    fams = list(N_FAMILIES)
    recs = []
    for index in range(per_family * len(fams)):
        fam = fams[index % len(fams)]
        base = RawAttackPolicy(family="jittered_mimic", **N_FAMILIES[fam])
        policy = mutate_policy(base, rng=rng, strength=0.10)
        cseed = int(seed + GENERATION * 100_003 + index * 997)
        sid = f"n_{fam}_{index:04d}"
        events = _generate_raw_events(session_id=sid, policy=policy, logical_keystrokes=KEYS, seed=cseed)
        pol = policy.to_dict()
        pol["family"] = fam
        recs.append(write_events_session(out, sid, events, scenario=fam, input_source="conf_n_new_family",
                                         metadata=dict(set="N", family=fam, seed=cseed, master_seed=seed,
                                                       policy=pol, generator_placeholder_family="jittered_mimic")))
    return recs


def gen_r(out, seed, candidates):
    from src.coevolution_v9.raw_attack_generator import RawAttackGenerationConfig, generate_raw_attack_pool, \
        FINAL_HOLDOUT_FAMILIES
    cfg = RawAttackGenerationConfig(candidates=candidates, keystrokes_per_candidate=KEYS, seed=seed,
                                    generation=GENERATION, mutation_strength=0.10, parent_policy_path=None,
                                    families=FINAL_HOLDOUT_FAMILIES)
    info = generate_raw_attack_pool(output_root=Path(out) / "R_pool", round_name="A_conf_R", config=cfg)
    recs = [json.loads(l) for l in Path(info["manifest_path"]).read_text().splitlines() if l.strip()]
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("N", "R"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-family", type=int, default=12)
    ap.add_argument("--r-candidates", type=int, default=24)
    ap.add_argument("--confirmatory", action="store_true")
    a = ap.parse_args()
    R.need(a.confirmatory or 2_500_000_000 <= a.seed < 2_600_000_000, "dev runs must use the dev seed band")
    R.need(not a.confirmatory or a.seed >= 3_000_000_000, "confirmatory seeds must be >= 3e9")
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    out.mkdir(parents=True, exist_ok=True)
    recs = gen_n(out, a.seed, a.per_family) if a.set == "N" else gen_r(out, a.seed, a.r_candidates)
    with (out / f"{a.set}_MANIFEST.jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    summ = dict(set=a.set, seed=a.seed, confirmatory=a.confirmatory, sessions=len(recs),
                windows=sum(int(r["window_count"]) for r in recs), script_sha256=R.sha(Path(__file__)))
    (out / f"{a.set}_SUMMARY.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
