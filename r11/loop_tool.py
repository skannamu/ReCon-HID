#!/usr/bin/env python3
"""X6 (2026-12-02, post hoc, exploratory; pre-registered in working/LOG.md): loop v2 with the injector-tool
family added. Copy of loop2/loop.py (Phase R4) with three changes only: (1) the 'tool' space = the extended
space (6 ReCon + 4 human families) plus r11/tool_gen.FAMILY; (2) three parent groups (synthetic, human, tool),
each keeping at least four of the twelve parents; (3) tool candidates are built by r11/tool_gen.strokes.
Configs rf_tool (arms G, R) and smix_tool (static uniform mix of the 11 families). Original docstring:

Loop v2 (Phase R4): defender-in-the-loop parent-policy evolution with a replaceable source and an
extended policy space (design frozen in protocols/R0_DESIGN_V1.json before this code was written).

Configs: rf_old, rf_ext, gru_old, gru_ext (arms G = guided parents, R = random parents), smix_ext
(static uniform mix of the extended families, no source). Window selection is random-diverse in
every arm (window factor dropped). Per split, rounds reuse the RR run's generation/selection seeds
(as C2): 24 candidates x 72 keys, mutation 0.18, 192 windows per round, 5 rounds = 960 windows.
  old space: 6 ReCon families, 8 parents with family coverage (v1 rule), round 0 = RR round-0 bank
  ext space: 6 ReCon + 4 human families (loop2/human_gen.py); 12 parents with >= 4 per group
             (synthetic / human), ranked by the v1 criterion (bypass rate, mean score, min score);
             round 0 = a shared fresh pool (families rotated uniformly), 192 random-diverse windows
Sources (loop2/sources.py) are refitted every round on Train-normal + the cumulative bank.
Outputs per split: <out>/<split>/V2_<config>_<arm>.json (runner spec; compact bank CSVs in bank/),
RECEIPT.json, DONE. Candidate pools are deleted after each round (deterministically regenerable).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

RQ2 = Path("/data/reconhid_js/reruns/N10_RQ2_NEW_RUNS")
AALTO_CACHE = R.V2_OUT_ROOT / "R3_AALTO/private/aalto_attack_space.npz"
OLD = ["burst_pause", "constant_fast", "correction_heavy", "jittered_mimic", "overlap_dense", "shortcut_heavy"]
CONFIGS = {"rf_tool": ("rf", "tool"), "smix_tool": (None, "tool")}
KEYS, CANDS, PER_ROUND, MIN_PER_GROUP = 72, 24, 192, 4


def main():
    from loop2 import human_gen as H
    from r11 import tool_gen as T
    from d1.common import write_session
    from loop2.sources import make_source
    from d1.common import write_events_session
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.coevolution_v9.raw_attack_generator import (RawAttackGenerationConfig, RawAttackPolicy, _base_policy,
                                                         _generate_raw_events, generate_raw_attack_pool, mutate_policy)
    from src.coevolution_v9.selection_strategies import random_diverse_select, random_parent_entries
    from src.coevolution_v9.weakness_miner import _select_parent_entries
    from src.data_v2 import FeatureV2WindowDataset
    from src.journal_extension import detector_baselines as db
    from transfer.normal_rules import apply_rule

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--config", choices=sorted(CONFIGS), required=True)
    ap.add_argument("--arms", nargs="+", default=["G", "R"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--keep-pools", action="store_true")
    a = ap.parse_args()
    src_name, space = CONFIGS[a.config]
    arms = ["M"] if a.config == "smix_tool" else a.arms
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    done = out / f"DONE_{a.config}"
    R.need(not done.exists(), "done")
    out.mkdir(parents=True, exist_ok=True)
    (out / "bank").mkdir(exist_ok=True)
    info = R.split_inputs(a.split)
    train_raw, cal, _ = _load_frozen_normal_splits(dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"],
                                                   parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    norm = db._fit_normalizer(train)
    x_norm, x_cal = db._full_features(train, norm), db._full_features(cal, norm)
    rr = RQ2 / f"n10_rq2_smoke_n10_rq2_paper_fullrun_v1_{a.split}" / a.split / "random_iterative/fixed_training"
    mk = {k: json.loads((rr / f"round_{k:02d}/round_manifest.json").read_text())["config"] for k in range(5)}
    gen_cfg = {k: mk[k]["attack_generation"] for k in range(5)}
    sel_seed = {k: int(mk[k]["weakness_mining"]["selection_seed"]) for k in range(5)}
    fams = OLD + list(H.HUMAN_FAMILIES) + [T.FAMILY]
    group = {f: ("human" if f in H.HUMAN_FAMILIES else "tool" if f == T.FAMILY else "synthetic") for f in fams}
    donors = H.Donors(R.stage2_split_dir(a.split) / "01_train_normal_profile/normal_behavior_profile.json",
                      AALTO_CACHE)

    def feats(path):
        ds, _ = FeatureV2WindowDataset.from_paths([Path(path)])
        return ds, db._full_features(ds, norm)

    def gen_pool_ext(tag, k, parents):
        g = gen_cfg[k]
        seed, generation = int(g["seed"]), int(g["generation"])
        root = out / f"pool_{a.config}_{tag}_{k:02d}"
        R.need(not root.exists(), "pool exists " + str(root))
        rng = np.random.default_rng(seed)
        entries = []
        for i in range(CANDS):
            if parents:
                par = parents[i % len(parents)]
                pol = par["policy"]
                if pol.get("kind") == "tool":
                    polobj = T.mutate(T.ToolPolicy(u=tuple(pol["u"])), rng=rng, strength=float(g["mutation_strength"]))
                    fam, kind = T.FAMILY, "tool"
                elif pol.get("kind") == "human":
                    hp = H.mutate(H.HumanPolicy(**{x: pol[x] for x in pol if x != "kind"}), rng=rng,
                                  strength=float(g["mutation_strength"]), n_donors=donors.n_donors(pol["family"]))
                    fam, kind, polobj = hp.family, "human", hp
                else:
                    rp = mutate_policy(RawAttackPolicy(**{x: pol[x] for x in pol if x != "kind"}), rng=rng,
                                       strength=float(g["mutation_strength"]))
                    fam, kind, polobj = rp.family, "recon", rp
                parent_id = par["candidate_id"]
            else:
                fam = fams[(i + 4 * k) % len(fams)]
                parent_id = None
                if group[fam] == "tool":
                    polobj = T.mutate(T.base_policy(rng), rng=rng, strength=float(g["mutation_strength"]))
                    kind = "tool"
                elif group[fam] == "human":
                    polobj = H.mutate(H.base_policy(fam, donors.n_donors(fam), rng), rng=rng,
                                      strength=float(g["mutation_strength"]), n_donors=donors.n_donors(fam))
                    kind = "human"
                else:
                    polobj = mutate_policy(_base_policy(fam), rng=rng, strength=float(g["mutation_strength"]))
                    kind = "recon"
            cseed = int(seed + generation * 100_003 + i * 997)
            sid = f"v2{tag}_r{k}_c{i:04d}"
            if kind == "tool":
                pd = polobj.to_dict()
                rec = write_session(root, sid, T.strokes(polobj, KEYS, cseed), scenario=fam, input_source="loop2_tool",
                                    metadata=dict(family=fam, candidate_id=sid, parent=parent_id, policy=pd))
                entries.append(dict(candidate_id=sid, family=fam, window_path=rec["window_path"], policy=pd,
                                    group=group[fam]))
                continue
            if kind == "human":
                events = H.generate_events(sid, polobj, donors, KEYS, cseed)
                pd = polobj.to_dict()
            else:
                events = _generate_raw_events(session_id=sid, policy=polobj, logical_keystrokes=KEYS, seed=cseed)
                pd = dict(polobj.__dict__, kind="recon")
            rec = write_events_session(root, sid, events, scenario=fam, input_source="loop2_" + kind,
                                       metadata=dict(family=fam, candidate_id=sid, parent=parent_id, policy=pd))
            entries.append(dict(candidate_id=sid, family=fam, window_path=rec["window_path"], policy=pd,
                                group=group[fam]))
        return entries, root

    def gen_pool_old(tag, k, parents):
        g = gen_cfg[k]
        pp = out / f"parents_{a.config}_{tag}_{k:02d}.jsonl"
        pp.write_text("".join(json.dumps({x: v for x, v in e.items()}) + "\n" for e in parents))
        root = out / f"pool_{a.config}_{tag}_{k:02d}"
        R.need(not root.exists(), "pool exists " + str(root))
        info_ = generate_raw_attack_pool(
            output_root=root, round_name=f"V2{tag}_A{k}",
            config=RawAttackGenerationConfig(candidates=int(g["candidates"]),
                                             keystrokes_per_candidate=int(g["keystrokes_per_candidate"]),
                                             seed=int(g["seed"]), generation=int(g["generation"]),
                                             mutation_strength=float(g["mutation_strength"]),
                                             parent_policy_path=str(pp), families=tuple(OLD)))
        es = [json.loads(l) for l in Path(info_["manifest_path"]).read_text().splitlines() if l.strip()]
        return es, root

    def unscored_rows(entries):
        rows = []
        for e in entries:
            ds, _ = FeatureV2WindowDataset.from_paths([Path(e["window_path"])])
            for s in ds:
                rows.append(dict(global_index=len(rows), candidate_id=str(e["candidate_id"]), family=str(e["family"]),
                                 window_id=int(s.window_id), path=e["window_path"], row=int(s.row_number),
                                 decision_score=0.0, is_bypass=0))
        return rows

    def score_rows(entries, src):
        rows = []
        for e in entries:
            ds, x = feats(e["window_path"])
            sc = src.score(x)
            for s, v in zip(ds, sc):
                rows.append(dict(global_index=len(rows), candidate_id=str(e["candidate_id"]), family=str(e["family"]),
                                 window_id=int(s.window_id), decision_score=float(v), is_bypass=int(v <= src.thr),
                                 predicted_attack=int(v > src.thr), path=e["window_path"], row=int(s.row_number)))
        return rows

    def compact(sel, path):
        """Copy the selected window rows verbatim (same header) into one CSV; rows keep selection order."""
        want = {}
        for r in sel:
            want.setdefault(r["path"], set()).add(int(r["row"]))
        lines, header = {}, None
        for p, rws in want.items():
            with open(p, newline="", encoding="utf-8") as f:
                rd = csv.reader(f)
                h = next(rd)
                R.need(header is None or h == header, "window header mismatch")
                header = h
                for ln, row in enumerate(rd, start=2):
                    if ln in rws:
                        lines[(p, ln)] = row
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for r in sel:
                w.writerow(lines[(r["path"], int(r["row"]))])
        return dict(path=str(path), sha256=R.sha(path), rows=None)

    def take_quota(ranked, limit):
        sel, ids = [], set()
        for grp in ("synthetic", "human", "tool"):
            for e in [x for x in ranked if group[x["family"]] == grp][:MIN_PER_GROUP]:
                sel.append(e)
                ids.add(e["candidate_id"])
        for e in ranked:
            if len(sel) >= limit:
                break
            if e["candidate_id"] not in ids:
                sel.append(e)
                ids.add(e["candidate_id"])
        return sel

    def parents_for(arm, entries, rows, k):
        if space == "old":
            if arm == "G":
                return _select_parent_entries(entries, rows, limit=8, preserve_family_coverage=True)
            return random_parent_entries(entries, limit=8, seed=sel_seed[k] + 1, preserve_family_coverage=True)
        if arm == "G":
            ranked = _select_parent_entries(entries, rows, limit=len(entries), preserve_family_coverage=False)
        else:
            order = sorted(entries, key=lambda e: str(e["candidate_id"]))
            ranked = [order[int(i)] for i in np.random.default_rng(sel_seed[k] + 1).permutation(len(order))]
        return take_quota(ranked, 12)

    receipt = dict(split=a.split, config=a.config, source=src_name, space=space, arms={})
    # ---------------- round 0 (shared by the arms of this config)
    if False:
        hn0 = rr / "round_00/weakness/hard_negatives/window.csv"
        item0 = dict(path=str(hn0), sha256=R.sha(hn0), rows=None)
        entries0 = [json.loads(l) for l in Path(next((rr / "round_00/attacks").rglob("attack_manifest.jsonl")))
                    .read_text().splitlines() if l.strip()]
        pool0_root = None
    else:
        entries0, pool0_root = gen_pool_ext("S", 0, None)
        sel0 = random_diverse_select(unscored_rows(entries0), limit=PER_ROUND, seed=sel_seed[0])
        R.need(len(sel0) == PER_ROUND, "round-0 budget")
        item0 = compact(sel0, out / "bank" / f"{a.config}_round_00.csv")
    _, x0 = feats(item0["path"])
    for arm in arms:
        bank_x, items, log = [x0], [item0], []
        src = None
        rows = None
        if arm != "M":
            src = make_source(src_name, a.device).fit(x_norm, np.concatenate(bank_x), x_cal)
            rows = score_rows(entries0, src)
        entries = entries0
        for k in range(1, 5):
            if arm == "M":
                entries, root = gen_pool_ext("M", k, None)
                rws = unscored_rows(entries)
                parents = []
            else:
                parents = parents_for(arm, entries, rows, k)
                entries, root = (gen_pool_old if space == "old" else gen_pool_ext)(arm, k, parents)
                rws = score_rows(entries, src)
            sel = random_diverse_select(rws, limit=PER_ROUND, seed=sel_seed[k])
            R.need(len(sel) == PER_ROUND, "window budget")
            it = compact(sel, out / "bank" / f"{a.config}_{arm}_round_{k:02d}.csv")
            items.append(it)
            _, xk = feats(it["path"])
            bank_x.append(xk)
            fam_sel = {}
            for r in sel:
                fam_sel[r["family"]] = fam_sel.get(r["family"], 0) + 1
            log.append(dict(round=k, pool_windows=len(rws), source_threshold=(src.thr if src else None),
                            pool_bypass=(float(np.mean([r["is_bypass"] for r in rws])) if src else None),
                            parent_families=sorted(e["family"] for e in parents), selected_families=fam_sel))
            if not a.keep_pools:
                shutil.rmtree(root)
            if arm != "M":
                # parents of round k+1 come from pool_k scored by the source that existed when pool_k was
                # generated (as C2 and the v1 loop); then the source is refitted on the cumulative bank
                rows = rws
                if k < 4:
                    src = make_source(src_name, a.device).fit(x_norm, np.concatenate(bank_x), x_cal)
        name = f"V2_{a.config}_{arm}" if arm != "M" else "V2_smix_tool"
        fam_all = set()
        for it in items:
            with open(it["path"], newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    fam_all.add(row["scenario"])
        spec = dict(name=name, arm=name, split=a.split, expect_windows=960, expect_families=sorted(fam_all), items=items)
        R.atomic_json(out / f"{name}.json", spec)
        receipt["arms"][arm] = log
    if pool0_root is not None and not a.keep_pools:
        shutil.rmtree(pool0_root)
    receipt.update(script_sha256=R.sha(Path(__file__)), human_gen_sha256=R.sha(CODE_ROOT / "loop2/human_gen.py"),
                   sources_sha256=R.sha(CODE_ROOT / "loop2/sources.py"),
                   tool_gen_sha256=R.sha(CODE_ROOT / "r11/tool_gen.py"), finished=R.now_iso())
    R.atomic_json(out / f"RECEIPT_{a.config}.json", receipt)
    R.atomic_write_text(done, R.now_iso() + "\n")
    print("DONE", a.split, a.config, flush=True)


if __name__ == "__main__":
    main()
