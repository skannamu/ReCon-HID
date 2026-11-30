#!/usr/bin/env python3
"""Phase R dev scoring (pilot R5 / full R6): score already-inspected development sets with models
fitted by transfer/runner.py. Never reads A_conf2 or Aalto EVAL_NORMAL.

Per split and bank dir: load <models_root>/<split>/<bank>/<target>/seed20261107/model.joblib,
re-score Test-normal (must equal the saved scores.npz['test'] bit for bit), then score the A_conf
dev sets X1, X2, N, R (D1_CONF/A_CONF_MANIFEST.json) and the D2 SBU external-normal windows.
Writes <out>/<split>/<bank>/<target>/scores_dev.npz and <out>/<split>/DONE_<tag>.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

TARGETS = ["random_forest", "xgboost", "mlp"]
SEED = 20261107


def load_ds(paths):
    from src.data_v2 import FeatureV2WindowDataset
    ds, _ = FeatureV2WindowDataset.from_paths([Path(p) for p in paths])
    return ds


def main():
    import joblib
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.journal_extension import detector_baselines as db
    from transfer.normal_rules import apply_rule
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--models-root", required=True)
    ap.add_argument("--banks", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--no-sbu", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    R.need(not (out / f"DONE_{a.tag}").exists(), "done")
    info = R.split_inputs(a.split)
    train_raw, cal, test = _load_frozen_normal_splits(dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"],
                                                      parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    norm = db._fit_normalizer(train)
    x_test = db._full_features(test, norm)
    aconf = json.loads((R.V2_OUT_ROOT / "D1_CONF/A_CONF_MANIFEST.json").read_text())
    feats = {}
    for name in ("X1", "X2", "N", "R"):
        feats[name] = db._full_features(load_ds([w["window_path"] for w in aconf["windows"] if w["set"] == name]), norm)
    if not a.no_sbu:
        sbu = [json.loads(l) for l in (R.V2_OUT_ROOT / "D2_EXT_NORMAL/SBU_MANIFEST.jsonl").read_text().splitlines() if l.strip()]
        ds = load_ds([r["window_path"] for r in sbu if not r["excluded"]])
        feats["SBU"] = db._full_features(ds, norm)
        sbu_p = np.array([s.participant_id for s in ds])
        (out).mkdir(parents=True, exist_ok=True)
        np.save(out / "sbu_participant.npy", sbu_p)
    for bdir in a.banks:
        for tgt in TARGETS:
            cdir = Path(a.models_root) / a.split / bdir / tgt / f"seed{SEED}"
            model = joblib.load(cdir / "model.joblib")
            if tgt == "random_forest":
                model.n_jobs = 1
            ai = list(model.classes_).index(1)
            R.need(np.array_equal(model.predict_proba(x_test)[:, ai], np.load(cdir / "scores.npz")["test"]),
                   f"integrity {bdir}/{tgt}")
            dst = out / bdir / tgt
            dst.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst / "scores_dev.npz", **{k: model.predict_proba(v)[:, ai] for k, v in feats.items()})
    R.atomic_write_text(out / f"DONE_{a.tag}", R.now_iso() + "\n")
    print("DONE", a.split, flush=True)


if __name__ == "__main__":
    main()
