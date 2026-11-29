#!/usr/bin/env python3
"""C2: RF-in-the-loop source (R-optional, CPU; RQ3 source-agnostic). The closed loop of the
paper with the source LSTM replaced by the target-type RandomForest (same RF settings as the
transfer targets, seed 20261107, normal rule R1, threshold = Calibration 1%).

Per split and arm (G = guided parents + guided windows, R = random parents + random windows),
using the vendored selection functions unchanged (_diverse_select, _select_parent_entries,
random_diverse_select, random_parent_entries) and the RR run's generation settings and round
seeds (24 candidates x 72 keys, mutation 0.18, 8 parents with family coverage):
  D_0 = RF(normal + shared round-0 bank of the RR run)
  for k = 1..4: parents from pool_{k-1} scored by D_{k-1}; pool_k generated; windows (192)
                selected from pool_k scored by D_{k-1}... (D_k = RF(normal + bank_0..k-1))
Output: runner spec <out>/<split>/C2_RF_{G,R}.json (960 windows) + pools + receipt. The banks
are then transferred to RF/XGB/MLP targets with transfer/runner.py and evaluated on A_final
(exploratory, like Phase B)."""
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
FAMILIES = ["burst_pause", "constant_fast", "correction_heavy", "jittered_mimic", "overlap_dense", "shortcut_heavy"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.coevolution_v9.raw_attack_generator import RawAttackGenerationConfig, generate_raw_attack_pool
    from src.coevolution_v9.selection_strategies import random_diverse_select, random_parent_entries
    from src.coevolution_v9.weakness_miner import _diverse_select, _select_parent_entries
    from src.data_v2 import FeatureV2WindowDataset
    from src.journal_extension import detector_baselines as db
    from src.training_v9.scoring import quantile_threshold
    from transfer.normal_rules import apply_rule

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    R.need(not (out / "DONE").exists(), "done")
    out.mkdir(parents=True, exist_ok=True)
    info = R.split_inputs(a.split)
    train_raw, cal, _ = _load_frozen_normal_splits(
        dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"], parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    norm = db._fit_normalizer(train)
    x_norm = db._full_features(train, norm)
    x_cal = db._full_features(cal, norm)
    rr = RQ2 / f"n10_rq2_smoke_n10_rq2_paper_fullrun_v1_{a.split}" / a.split / "random_iterative/fixed_training"
    hn0 = rr / "round_00/weakness/hard_negatives/window.csv"
    ds0, _ = FeatureV2WindowDataset.from_paths([hn0])
    x0 = db._full_features(ds0, norm)
    pool0_man = Path(next((rr / "round_00/attacks").rglob("attack_manifest.jsonl")))
    entries0 = [json.loads(l) for l in pool0_man.read_text().splitlines() if l.strip()]

    def fit(xa):
        m = R.make_model("random_forest", 20261107, len(x_norm), len(xa), 4)
        x = np.concatenate([x_norm, xa])
        y = np.r_[np.zeros(len(x_norm), int), np.ones(len(xa), int)]
        R.fit_model(m, "random_forest", x, y)
        m.n_jobs = 1
        ai = list(m.classes_).index(1)
        thr = float(quantile_threshold(m.predict_proba(x_cal)[:, ai], target_fpr=0.01))
        return m, ai, thr

    def score_pool(entries, m, ai, thr):
        rows, X = [], []
        for e in entries:
            ds, _ = FeatureV2WindowDataset.from_paths([e["window_path"]])
            sc = m.predict_proba(db._full_features(ds, norm))[:, ai]
            for s, v in zip(ds, sc):
                rows.append(dict(global_index=len(rows), candidate_id=str(e["candidate_id"]), family=str(e["family"]), session_id=s.session_id,
                                 window_id=int(s.window_id), decision_score=float(v), is_bypass=int(v <= thr),
                                 predicted_attack=int(v > thr), path=e["window_path"], row=int(s.row_number)))
        return rows

    receipt = {}
    for arm in ("G", "R"):
        m, ai, thr = fit(x0)
        bank_x = [x0]
        items = [dict(path=str(hn0), sha256=sha(hn0), rows=None)]
        entries = entries0
        rows = score_pool(entries, m, ai, thr)
        log = []
        for k in range(1, 5):
            mk = json.loads((rr / f"round_{k:02d}/round_manifest.json").read_text())["config"]
            g, wm = mk["attack_generation"], mk["weakness_mining"]
            if arm == "G":
                parents = _select_parent_entries(entries, rows, limit=8, preserve_family_coverage=True)
            else:
                parents = random_parent_entries(entries, limit=8, seed=int(wm["selection_seed"]) + 1,
                                                preserve_family_coverage=True)
            pp = out / f"{arm}_round_{k:02d}_parents.jsonl"
            pp.write_text("".join(json.dumps({kk: vv for kk, vv in e.items()}) + "\n" for e in parents))
            gen = generate_raw_attack_pool(
                output_root=out / f"{arm}_round_{k:02d}", round_name=f"C2{arm}_A{k}",
                config=RawAttackGenerationConfig(candidates=int(g["candidates"]),
                                                 keystrokes_per_candidate=int(g["keystrokes_per_candidate"]),
                                                 seed=int(g["seed"]), generation=int(g["generation"]),
                                                 mutation_strength=float(g["mutation_strength"]),
                                                 parent_policy_path=str(pp), families=tuple(FAMILIES)))
            entries = [json.loads(l) for l in Path(gen["manifest_path"]).read_text().splitlines() if l.strip()]
            rows = score_pool(entries, m, ai, thr)
            if arm == "G":
                sel = _diverse_select(rows, limit=192, include_detected_fillers=True)
            else:
                sel = random_diverse_select(rows, limit=192, seed=int(wm["selection_seed"]))
            R.need(len(sel) == 192, "window budget")
            by = {}
            for r in sel:
                by.setdefault(r["path"], []).append(r["row"])
            items += [dict(path=p, sha256=sha(p), rows=sorted(v)) for p, v in by.items()]
            dsk = []
            for p, v in by.items():
                ds, _ = FeatureV2WindowDataset.from_paths([p])
                br = {s.row_number: s for s in ds}
                dsk += [br[x] for x in sorted(v)]
            bank_x.append(db._full_features(FeatureV2WindowDataset(dsk), norm))
            log.append(dict(round=k, pool_windows=len(rows), pool_bypass=float(np.mean([r["is_bypass"] for r in rows])),
                            selected_bypass=float(np.mean([r["is_bypass"] for r in sel])), threshold=thr,
                            parent_families=sorted(e["family"] for e in parents)))
            m, ai, thr = fit(np.concatenate(bank_x))
        spec = dict(name=f"C2_RF_{arm}", arm=f"C2_RF_{arm}", split=a.split, expect_windows=960,
                    expect_families=FAMILIES, items=items)
        (out / f"C2_RF_{arm}.json").write_text(json.dumps(spec, indent=1) + "\n")
        receipt[arm] = log
    R.atomic_json(out / "RECEIPT.json", dict(split=a.split, arms=receipt, script_sha256=R.sha(Path(__file__)),
                                             finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, flush=True)


if __name__ == "__main__":
    main()
