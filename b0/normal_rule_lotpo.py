#!/usr/bin/env python3
"""B0: normal-rule freeze by leave-one-training-participant-out calibration transfer.

Implements protocols/B0_PROTOCOL.json for ONE training-participant set T
(--t-index 0..44, the unordered {test, cal} pairs in sorted order). Only
normal data of the 8 training participants of the reference split are used:
pseudo-train (6) / pseudo-cal (1) / pseudo-test (1). No A_final, no Test
participant of the reference split. Writes row CSVs only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402
from transfer.normal_rules import B0_RULES, apply_rule  # noqa: E402

PROTOCOL = CODE_ROOT / "protocols/B0_PROTOCOL.json"
PROTOCOL_SHA256 = "d70a855ff5dbdf86b868174ee4e8911676cef96bb3406f4bb9918c5f72260a0c"
PARTICIPANTS = ("p001", "p003", "p004", "p005", "p006", "p011", "p012", "p013", "p014", "p015")
DEFAULT_BANKS = ("rq2:random_iterative", "ablation:guided_window_random_parent",
                 "ablation:random_window_guided_parent", "rq2:recon_hid", "rq2:static_mixed", "stage2:cge")
TARGET_FPRS = (0.01, 0.03, 0.05)
SEED = 20261107


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-index", type=int, required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--rules", nargs="+", default=list(B0_RULES))
    ap.add_argument("--banks", nargs="+", default=list(DEFAULT_BANKS))
    ap.add_argument("--targets", nargs="+", default=["random_forest", "xgboost"])
    ap.add_argument("--pairs", nargs="+", type=int, default=[0, 1, 2, 3], help="pseudo-pair indices (subset for smoke)")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()

    import numpy as np
    from src.coevolution_v9.hardened_trainer import _subset_by_group_names
    from src.data_v2 import FeatureV2WindowDataset, load_manifest_entries, resolve_manifest_window_paths
    from src.journal_extension import detector_baselines as db
    from src.training_v9.scoring import quantile_threshold

    env = R.verify_environment(a.allow_dirty)
    R.need(hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() == PROTOCOL_SHA256, "B0 protocol changed")
    out_root = Path(a.out_root).resolve()
    R.need(R.within(out_root, R.V2_OUT_ROOT) and out_root != R.V2_OUT_ROOT.resolve(), "out-root outside V2 root")
    import shutil
    R.need(shutil.disk_usage(out_root.parent).free / 1e9 >= R.MIN_FREE_GB, "low disk space")

    pairs = list(itertools.combinations(PARTICIPANTS, 2))
    R.need(len(pairs) == 45 and 0 <= a.t_index < 45, "t-index out of range")
    test, cal = pairs[a.t_index]
    split = f"test_{test}__cal_{cal}"
    info = R.split_inputs(split)
    role = info["role"]
    T = sorted(role["train_groups"])
    R.need(len(T) == 8 and not set(T) & {test, cal}, "T invalid")
    pseudo = [(T[2 * i], T[2 * i + 1]) for i in range(4)]  # (pseudo-test, pseudo-cal)
    out = out_root / f"T{a.t_index:02d}_{test}_{cal}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    # normal data: same loader calls as _load_frozen_normal_splits, loaded once
    entries = load_manifest_entries(info["normal_manifest"], dataset_root=R.NORMAL_ROOT,
                                    verify_files=True, verify_hashes=True)
    full, _ = FeatureV2WindowDataset.from_paths(resolve_manifest_window_paths(entries, dataset_root=R.NORMAL_ROOT))
    R.need(all(s.label == "normal" for s in full), "normal labels")
    gm = str(role.get("group_mode", "participant"))
    banks = [R.resolve_bank(tok, split, info) for tok in a.banks]
    bank_ds = {b["bank_id"]: R.load_bank(b) for b in banks}
    normal_sessions = {s.session_id for s in full}
    for bid, ds in bank_ds.items():
        R.need(all(s.label == "attack" for s in ds), "bank labels " + bid)
        R.need(not {s.session_id for s in ds} & normal_sessions, "bank/normal session overlap " + bid)

    for pi in a.pairs:
        j, k = pseudo[pi]
        ptrain = [p for p in T if p not in (j, k)]
        tr_raw = _subset_by_group_names(full, group_mode=gm, group_names=ptrain)
        cal_ds = _subset_by_group_names(full, group_mode=gm, group_names=[k])
        test_ds = _subset_by_group_names(full, group_mode=gm, group_names=[j])
        for rule in a.rules:
            part = out / f"pair{pi}_{rule}.csv"
            if part.is_file():
                continue
            train, rep = apply_rule(tr_raw, rule, SEED)
            nz = db._fit_normalizer(train)
            xn, xc, xt = (db._full_features(d, nz) for d in (train, cal_ds, test_ds))
            rows = []
            for b in banks:
                xa = db._full_features(bank_ds[b["bank_id"]], nz)
                x = np.concatenate((xn, xa))
                y = np.concatenate((np.zeros(len(xn), dtype=np.int64), np.ones(len(xa), dtype=np.int64)))
                for target in a.targets:
                    tf = time.monotonic()
                    m = R.make_model(target, SEED, len(xn), len(xa), R.PILOT_N_JOBS)
                    R.fit_model(m, target, x, y)
                    if target == "random_forest":
                        m.n_jobs = 1
                    ai = list(m.classes_).index(1)
                    sc, st = m.predict_proba(xc)[:, ai], m.predict_proba(xt)[:, ai]
                    R.need(np.isfinite(sc).all() and np.isfinite(st).all(), "non-finite")
                    row = dict(t_index=a.t_index, ref_split=split, pair=pi, pseudo_test=j, pseudo_cal=k,
                               rule=rule, bank_id=b["bank_id"], arm=b["arm"], detector=target,
                               normal_train_windows=len(train), attack_train_windows=len(xa),
                               pseudo_cal_windows=len(xc), pseudo_test_windows=len(xt))
                    for f in TARGET_FPRS:
                        thr = quantile_threshold(sc, target_fpr=f)
                        tag = f"_at{int(round(f * 100))}"
                        row["threshold" + tag] = float(thr)
                        row["cal_fpr" + tag] = float(np.mean(sc > thr))
                        row["test_fpr" + tag] = float(np.mean(st > thr))
                    row["fit_seconds"] = round(time.monotonic() - tf, 2)
                    rows.append(row)
            tmp = part.with_name(part.name + ".partial")
            with tmp.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            os.replace(tmp, part)
            print("DONE", a.t_index, split, "pair", pi, rule, "normal_train", len(train), flush=True)
    receipt = dict(status="B0_T_PASS", t_index=a.t_index, ref_split=split, T=T, pseudo_pairs=pseudo,
                   pairs_run=a.pairs, rules=a.rules, banks=a.banks, targets=a.targets, seed=SEED,
                   protocol_sha256=PROTOCOL_SHA256, script_sha256=R.sha(Path(__file__)),
                   runner_sha256=R.sha(Path(R.__file__)), env=env, libraries=R.library_versions(),
                   host=platform.node(), elapsed_seconds=round(time.monotonic() - t0, 1),
                   finished_utc=datetime.now(timezone.utc).isoformat())
    R.atomic_json(out / f"RECEIPT_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json", receipt)
    print("B0_T_PASS", a.t_index, split, "sec", receipt["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
