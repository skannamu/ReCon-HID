#!/usr/bin/env python3
"""Phase F: physical HID sessions (49 scored sessions, Pico HID -> Windows host capture)
re-scored by every B_MAIN model of every split (pre-collection protocol: 90 splits,
calibration-only threshold, Test participant as unit), plus the content-matched normal
control: Test-normal windows without modifier, correction or repeat keys (the physical
sessions contain only letters, no modifiers/corrections).

The physical window files were frozen by the intake pipelines (hash-checked here against
the list produced at protocol time). Source-LSTM scoring uses d3/score_lstm.py --inputs physical.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

OUT_ROOT = R.V2_OUT_ROOT
B_MAIN = OUT_ROOT / "B_MAIN"
BANKS = ["rq2__random_iterative", "ablation__guided_window_random_parent", "ablation__random_window_guided_parent",
         "rq2__recon_hid", "rq2__static_mixed", "stage2__cge", "spec__STAT960", "spec__H_GG", "spec__H_RR",
         "spec__H_RG", "spec__H_GR", "spec__H_SMIX"]
TARGETS = ["random_forest", "xgboost", "mlp"]
SEED = 20261107
FLAG_FEATURES = ("correction_key_flag", "repeat_flag", "shift_at_press", "ctrl_at_press", "alt_at_press",
                 "meta_at_press")


def main():
    import joblib
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.data_v2 import FeatureV2WindowDataset
    from src.features.schema import SEQUENCE_FEATURES
    from src.journal_extension import detector_baselines as db
    from transfer.normal_rules import apply_rule

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--physical-manifest", required=True, help="JSON list of {session_code, profile, path, sha256}")
    a = ap.parse_args()
    t0 = time.monotonic()
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, OUT_ROOT), "out outside V2 root")
    R.need(not (out / "DONE").exists(), "split already scored")
    out.mkdir(parents=True, exist_ok=True)
    phys = json.loads(Path(a.physical_manifest).read_text())
    R.need(len(phys) == 49 and all(R.sha(Path(p["path"])) == p["sha256"] for p in phys), "physical inputs")

    info = R.split_inputs(a.split)
    train_raw, cal, test = _load_frozen_normal_splits(
        dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"], parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    norm = db._fit_normalizer(train)
    x_test = db._full_features(test, norm)
    seq = test.sequence_array  # raw (unnormalised) features
    fi = [SEQUENCE_FEATURES.index(f) for f in FLAG_FEATURES]
    plain = ~np.any(seq[:, :, fi] > 0, axis=(1, 2))

    ds, _ = FeatureV2WindowDataset.from_paths([p["path"] for p in phys])
    by_path = {}
    x_phys = db._full_features(ds, norm)
    sess = np.array([s.session_id for s in ds])
    code_of = {}
    for p in phys:
        one, _ = FeatureV2WindowDataset.from_paths([p["path"]])
        code_of[one[0].session_id] = (p["session_code"], p["profile"])
    R.need(len(code_of) == 49, "physical session ids not unique")

    res = {}
    rows = []
    for b in BANKS:
        for t in TARGETS:
            cdir = B_MAIN / a.split / b / t / f"seed{SEED}"
            m = joblib.load(cdir / "model.joblib")
            if t == "random_forest":
                m.n_jobs = 1
            ai = list(m.classes_).index(1)
            sv = np.load(cdir / "scores.npz")
            ts = m.predict_proba(x_test)[:, ai]
            R.need(np.array_equal(ts, sv["test"]), f"integrity {b}/{t}")
            res[f"{b}__{t}"] = m.predict_proba(x_phys)[:, ai].astype(np.float64)
            thr = dict(zip([round(float(x), 4) for x in sv["target_fprs"]], sv["thresholds"]))
            rows.append(dict(bank=b, target=t, **{f"test_fpr_{int(f*100)}": float(np.mean(ts > thr[f])) for f in thr},
                             **{f"plain_test_fpr_{int(f*100)}": float(np.mean(ts[plain] > thr[f])) for f in thr},
                             **{f"thr_{int(f*100)}": float(thr[f]) for f in thr}))
    np.savez_compressed(out / "phys_scores.npz", session=sess, **res)
    R.atomic_json(out / "RECEIPT.json", dict(split=a.split, test=info["test"], cal=info["cal"],
                                             train=info["role"]["train_groups"], plain_test_windows=int(plain.sum()),
                                             test_windows=int(len(plain)), rows=rows,
                                             sessions={k: list(v) for k, v in code_of.items()},
                                             script_sha256=R.sha(Path(__file__)),
                                             seconds=round(time.monotonic() - t0, 1), finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, int(plain.sum()), len(plain), round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
