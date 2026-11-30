#!/usr/bin/env python3
"""Phase R copy of b8/oof_threshold.py: --main-root points at the R6 runner output (deployed v2 models).
B8: out-of-fold pooled, participant-weighted thresholds for one split.

Implements protocols/B8_PROTOCOL.json. Fold models are new fits; the deployed
(main) model's Calibration/Test/A_final scores are read from B_MAIN.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CODE_ROOT = Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code")
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402
from transfer.normal_rules import apply_rule  # noqa: E402

PROTOCOL = CODE_ROOT / "protocols/B8_PROTOCOL.json"
PROTOCOL_SHA256 = "07170231a6d9bcc614db1c69d220cae0fb22a7938ea4441537fc504859fc37c2"
TARGET_FPRS = (0.01, 0.03, 0.05)
SEED = 20261107
B_MAIN = R.V2_OUT_ROOT / "B_MAIN"
SPECS = R.V2_OUT_ROOT / "B_SPECS"
BANKS = ["rq2:random_iterative", "ablation:guided_window_random_parent", "ablation:random_window_guided_parent",
         "rq2:recon_hid", "rq2:static_mixed", "stage2:cge"] + [
    f"spec:{SPECS}/{{split}}/{n}.json" for n in ("STAT960", "H_GG", "H_RR", "H_RG", "H_GR", "H_SMIX")]


def weighted_threshold(groups, f):
    """Smallest observed value v with mean_p share(scores_p > v) <= f (equal participant weight)."""
    vals = np.concatenate(groups)
    w = np.concatenate([np.full(len(g), 1.0 / (len(g) * len(groups))) for g in groups])
    order = np.argsort(vals, kind="mergesort")
    v, ww = vals[order], w[order]
    uniq, idx = np.unique(v, return_index=True)
    suffix = np.concatenate([np.cumsum(ww[::-1])[::-1], [0.0]])
    exceed = suffix[np.append(idx[1:], len(v))]
    ok = np.flatnonzero(exceed <= f + 1e-15)
    return float(uniq[ok[0]])


def weighted_fpr(groups, thr):
    return float(np.mean([np.mean(g > thr) for g in groups]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--banks", nargs="+", default=BANKS)
    ap.add_argument("--targets", nargs="+", default=["random_forest", "xgboost"])
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--main-root", default=None)
    a = ap.parse_args()
    global B_MAIN
    if a.main_root:
        B_MAIN = Path(a.main_root)

    from src.coevolution_v9.hardened_trainer import _subset_by_group_names
    from src.data_v2 import FeatureV2WindowDataset, load_manifest_entries, resolve_manifest_window_paths
    from src.journal_extension import detector_baselines as db

    env = R.verify_environment(a.allow_dirty)
    R.need(hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() == PROTOCOL_SHA256, "B8 protocol changed")
    out_root = Path(a.out_root).resolve()
    R.need(R.within(out_root, R.V2_OUT_ROOT) and out_root != R.V2_OUT_ROOT.resolve(), "out-root outside V2 root")
    import shutil
    R.need(shutil.disk_usage(out_root.parent).free / 1e9 >= R.MIN_FREE_GB, "low disk space")
    split = a.split
    out = out_root / split
    if (out / "DONE").is_file():
        print("SKIP_DONE", split, flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    info = R.split_inputs(split)
    role = info["role"]
    T = sorted(role["train_groups"])
    folds = [T[2 * i: 2 * i + 2] for i in range(4)]
    gm = str(role.get("group_mode", "participant"))
    entries = load_manifest_entries(info["normal_manifest"], dataset_root=R.NORMAL_ROOT,
                                    verify_files=True, verify_hashes=True)
    full, _ = FeatureV2WindowDataset.from_paths(resolve_manifest_window_paths(entries, dataset_root=R.NORMAL_ROOT))
    R.need(all(s.label == "normal" for s in full), "normal labels")
    banks = [R.resolve_bank(tok, split, info) for tok in a.banks]
    bank_ds = {b["bank_id"]: R.load_bank(b) for b in banks}
    idx = np.load(B_MAIN / split / "private/window_index.npz")
    a_sess = idx["afinal_session"]
    sess_lists = [np.flatnonzero(a_sess == s) for s in np.unique(a_sess)]

    oof = {(b["bank_id"], t): {} for b in banks for t in a.targets}
    for fold in folds:
        tr_raw = _subset_by_group_names(full, group_mode=gm, group_names=[p for p in T if p not in fold])
        train, _ = apply_rule(tr_raw, "equal", SEED)
        nz = db._fit_normalizer(train)
        xn = db._full_features(train, nz)
        xh = {p: db._full_features(_subset_by_group_names(full, group_mode=gm, group_names=[p]), nz) for p in fold}
        for b in banks:
            xa = db._full_features(bank_ds[b["bank_id"]], nz)
            x = np.concatenate((xn, xa))
            y = np.concatenate((np.zeros(len(xn), dtype=np.int64), np.ones(len(xa), dtype=np.int64)))
            for t in a.targets:
                m = R.make_model(t, SEED, len(xn), len(xa), R.PILOT_N_JOBS)
                R.fit_model(m, t, x, y)
                if t == "random_forest":
                    m.n_jobs = 1
                ai = list(m.classes_).index(1)
                for p in fold:
                    sc = m.predict_proba(xh[p])[:, ai].astype(np.float64)
                    R.need(np.isfinite(sc).all(), "non-finite OOF")
                    oof[(b["bank_id"], t)][p] = sc
        print("FOLD_DONE", split, fold, round(time.monotonic() - t0, 1), flush=True)

    rows = []
    for b in banks:
        for t in a.targets:
            mdir = B_MAIN / split / R.bank_dir_name(b["bank_id"]) / t / f"seed{SEED}"
            R.need((mdir / "DONE").is_file(), "B_MAIN fit missing " + str(mdir))
            res = json.loads((mdir / "RESULT.json").read_text())
            R.need(res["normal_rule"] == "equal" and int(res["model_seed"]) == SEED, "B_MAIN rule/seed")
            z = np.load(mdir / "scores.npz")
            groups = [oof[(b["bank_id"], t)][p] for p in T]
            odir = out / R.bank_dir_name(b["bank_id"]) / t
            odir.mkdir(parents=True, exist_ok=True)
            tmp = odir / "oof_scores.partial.npz"
            np.savez_compressed(tmp, participants=np.array(T), **{f"oof_{p}": oof[(b["bank_id"], t)][p] for p in T})
            os.replace(tmp, odir / "oof_scores.npz")
            for f in TARGET_FPRS:
                m0 = float(z["thresholds"][list(z["target_fprs"]).index(f)])
                thr = {"M0_cal_only": m0, "M1_oof8": weighted_threshold(groups, f),
                       "M2_oof8_plus_cal": weighted_threshold(groups + [z["cal"]], f)}
                for meth, th in thr.items():
                    det = z["afinal"] > th
                    rows.append(dict(split=split, bank_id=b["bank_id"], arm=b["arm"], detector=t, method=meth,
                                     target_fpr=f, threshold=th, test_fpr=float(np.mean(z["test"] > th)),
                                     cal_fpr=float(np.mean(z["cal"] > th)), afinal_tpr=float(det.mean()),
                                     afinal_session_any=float(np.mean([det[ix].any() for ix in sess_lists])),
                                     oof_pool_fpr=weighted_fpr(groups, th),
                                     oof_windows=int(sum(len(g) for g in groups))))
    with (out / "ROWS.partial.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(out / "ROWS.partial.csv", out / "ROWS.csv")
    receipt = dict(status="B8_SPLIT_PASS", split=split, folds=folds, banks=[b["bank_id"] for b in banks],
                   targets=a.targets, seed=SEED, protocol_sha256=PROTOCOL_SHA256,
                   script_sha256=R.sha(Path(__file__)), runner_sha256=R.sha(Path(R.__file__)), env=env,
                   libraries=R.library_versions(), host=platform.node(),
                   elapsed_seconds=round(time.monotonic() - t0, 1), finished_utc=datetime.now(timezone.utc).isoformat())
    R.atomic_json(out / "RECEIPT.json", receipt)
    R.atomic_write_text(out / "DONE", receipt["finished_utc"] + "\n")
    print("B8_SPLIT_PASS", split, "rows", len(rows), "sec", receipt["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
