#!/usr/bin/env python3
"""R12 scoring of one split (design R12 v2 §5; CPU inference only, no training).

Scores the R12 window sets (phys, twin, twin4 from build_windows.py) with the stored detectors of the split,
under the same integrity gates as X6 (r11/score_conf2_x.py):
  inputs      window files must match WINDOW_MANIFEST.jsonl hashes; every window labelled attack
  normaliser  fitted on the split's Train normal (rule 'equal', seed 20261107), as every V2 scorer
  models      M2 banks GG RR SMIX STAT960 H_GG (B_MAIN), V2_G H_V2 (R6_MAIN/runner) x RF/XGBoost/MLP on all 90
              splits; T_G T_R SMIX_T (R11_TOOL/runner) x 3 on the 10 designated splits. Each model must
              re-score the stored Test-normal windows bit-identically. Threshold: stored Calibration 1% (M0).
  rules       short_hold, interval_regularity (r10/rule_baselines.py functions); Calibration 1% threshold
              (quantile_threshold) from the stored R10_RULES Calibration scores, which must be reproduced
              bit-identically from this split's Calibration windows.
Output <out>/<split>/SCORES.npz: S__<arm>__<target>__<set>, THR__<arm>__<target>, RULE__<rule>__<set>,
THR__RULE__<rule>, SID__<set> (session codes), SK__<set> (window start keystroke).
Run with 4 BLAS threads (run_env.sh default): the stored MLP Test scores are reproduced bit-identically only at
that thread count (a 2-thread dry run failed the integrity gate, 2026-12-11)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "r10"))
from transfer import runner as R  # noqa: E402

O = R.V2_OUT_ROOT
SEED = 20261107
TARGETS = ["random_forest", "xgboost", "mlp"]
ARMS_ALL = {"GG": ("B_MAIN", "rq2__recon_hid"), "RR": ("B_MAIN", "rq2__random_iterative"),
            "SMIX": ("B_MAIN", "rq2__static_mixed"), "STAT960": ("B_MAIN", "spec__STAT960"),
            "H_GG": ("B_MAIN", "spec__H_GG"), "V2_G": ("R6_MAIN/runner", "spec__V2_rf_ext_G"),
            "H_V2": ("R6_MAIN/runner", "spec__H_V2")}
ARMS_TOOL = {"T_G": ("R11_TOOL/runner", "spec__V2_rf_tool_G"), "T_R": ("R11_TOOL/runner", "spec__V2_rf_tool_R"),
             "SMIX_T": ("R11_TOOL/runner", "spec__V2_smix_tool")}
SETS = ("phys", "twin", "twin4")


def main():
    import joblib
    import rule_baselines as RB
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.data_v2 import FeatureV2WindowDataset
    from src.journal_extension import detector_baselines as db
    from src.training_v9.scoring import quantile_threshold
    from transfer.normal_rules import apply_rule
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.monotonic()
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, O), "out outside V2 root")
    R.need(not (out / "DONE").exists(), "done")
    wdir = Path(a.windows).resolve()
    R.need((wdir / "DONE").exists(), "windows not built")
    man = [json.loads(x) for x in (wdir / "WINDOW_MANIFEST.jsonl").read_text().splitlines() if x.strip()]
    info = R.split_inputs(a.split)
    train_raw, cal, test = _load_frozen_normal_splits(dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"],
                                                      parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", SEED)
    norm = db._fit_normalizer(train)
    x_test = db._full_features(test, norm)
    res, dss, feats = {}, {}, {}
    for s in SETS:
        ws = [m for m in man if m["set"] == s]
        R.need(all(R.sha(Path(m["window_path"])) == m["window_sha256"] for m in ws), f"{s} window hash")
        ds, _ = FeatureV2WindowDataset.from_paths([Path(m["window_path"]) for m in ws])
        R.need(all(w.label == "attack" for w in ds), f"{s} label")
        code = {m["session_id"]: m["session_code"] for m in ws}
        res[f"SID__{s}"] = np.array([code[w.session_id] for w in ds])
        res[f"SK__{s}"] = np.array([w.start_keystroke_index for w in ds], np.int64)
        dss[s] = ds
        feats[s] = db._full_features(ds, norm)
    arms = dict(ARMS_ALL)
    if (O / "R11_TOOL/runner" / a.split).is_dir():
        arms.update(ARMS_TOOL)
    for arm, (root, bdir) in arms.items():
        for tgt in TARGETS:
            cdir = O / root / a.split / bdir / tgt / f"seed{SEED}"
            model = joblib.load(cdir / "model.joblib")
            if tgt == "random_forest":
                model.n_jobs = 1
            ai = list(model.classes_).index(1)
            sv = np.load(cdir / "scores.npz")
            R.need(np.array_equal(model.predict_proba(x_test)[:, ai], sv["test"]), f"integrity {arm}/{tgt}")
            res[f"THR__{arm}__{tgt}"] = np.float64(
                dict(zip([round(float(x), 4) for x in sv["target_fprs"]], sv["thresholds"]))[0.01])
            for s in SETS:
                v = model.predict_proba(feats[s])[:, ai].astype(np.float64)
                R.need(np.isfinite(v).all(), "non-finite score")
                res[f"S__{arm}__{tgt}__{s}"] = v
    rs = np.load(O / "R10_RULES/SCORES" / a.split / "scores.npz")
    for rule, fn in (("short_hold", RB.short_hold), ("interval_regularity", RB.regularity)):
        R.need(np.array_equal(fn(cal), rs[f"{rule}__cal"]), f"rule {rule}: Calibration scores not reproduced")
        res[f"THR__RULE__{rule}"] = np.float64(quantile_threshold(rs[f"{rule}__cal"], target_fpr=0.01))
        for s in SETS:
            res[f"RULE__{rule}__{s}"] = fn(dss[s]).astype(np.float64)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "SCORES.npz", **res)
    R.atomic_json(out / "RECEIPT.json", dict(split=a.split, arms=sorted(arms), windows=str(wdir),
                                             manifest_sha256=R.sha(wdir / "WINDOW_MANIFEST.jsonl"),
                                             scorer_sha256=R.sha(Path(__file__)),
                                             seconds=round(time.monotonic() - t0, 1), finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
