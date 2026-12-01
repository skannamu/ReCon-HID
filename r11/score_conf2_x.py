#!/usr/bin/env python3
"""X6 (2026-12-02, post hoc, exploratory; pre-registered in working/LOG.md): score post hoc banks on the
already-used Study 2 confirmatory set A_conf2 and the Aalto/SBU external-normal windows.

This is NOT the confirmatory evaluator (r7/score_conf2.py, which runs once under the D0-v2 freeze); it
reads the same inputs with the same integrity checks (window hashes, labels, bit-identical re-scoring of the
stored Test-normal scores) and writes <out>/<split>/<bank>/<target>/scores_conf2.npz."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

O = R.V2_OUT_ROOT
TARGETS = ["random_forest", "xgboost", "mlp"]
SEED = 20261107
SETS = ["NB", "NH", "NG", "NT", "KX1", "KX2"]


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
    a = ap.parse_args()
    t0 = time.monotonic()
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, O), "out outside V2 root")
    R.need(not (out / "DONE").exists(), "done")
    proto = json.loads((CODE_ROOT / "protocols/CONFIRMATORY_PROTOCOL_V2.json").read_text())
    man = json.loads((O / proto["a_conf2"]["manifest"]).read_text())
    info = R.split_inputs(a.split)
    train_raw, cal, test = _load_frozen_normal_splits(dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"],
                                                      parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    norm = db._fit_normalizer(train)
    x_test = db._full_features(test, norm)
    feats = {}
    for name in SETS:
        ws = [w for w in man["windows"] if w["set"] == name]
        R.need(all(R.sha(Path(w["window_path"])) == w["window_sha256"] for w in ws), f"{name} window hash")
        ds = load_ds([w["window_path"] for w in ws])
        R.need(all(s.label == "attack" for s in ds), f"{name}: label")
        feats[name] = db._full_features(ds, norm)
    for name, mpath in (("AALTO", O / "R3_AALTO/EVAL_NORMAL_MANIFEST.jsonl"), ("SBU", O / "D2_EXT_NORMAL/SBU_MANIFEST.jsonl")):
        recs = [json.loads(l) for l in mpath.read_text().splitlines() if l.strip()]
        recs = [r for r in recs if not r["excluded"]]
        R.need(all(R.sha(Path(r["window_path"])) == r["window_sha256"] for r in recs), f"{name} window hash")
        ds = load_ds([r["window_path"] for r in recs])
        R.need(all(s.label == "normal" for s in ds), f"{name} label")
        feats[name] = db._full_features(ds, norm)
    for bdir in a.banks:
        for tgt in TARGETS:
            cdir = Path(a.models_root) / a.split / bdir / tgt / f"seed{SEED}"
            model = joblib.load(cdir / "model.joblib")
            if tgt == "random_forest":
                model.n_jobs = 1
            ai = list(model.classes_).index(1)
            R.need(np.array_equal(model.predict_proba(x_test)[:, ai], np.load(cdir / "scores.npz")["test"]),
                   f"integrity {bdir}/{tgt}")
            res = {k: model.predict_proba(v)[:, ai].astype(np.float64) for k, v in feats.items()}
            R.need(all(np.isfinite(v).all() for v in res.values()), "non-finite score")
            dst = out / bdir / tgt
            dst.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst / "scores_conf2.npz", **res)
    R.atomic_json(out / "RECEIPT.json", dict(split=a.split, banks=a.banks, scorer_sha256=R.sha(Path(__file__)),
                                             seconds=round(time.monotonic() - t0, 1), finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, flush=True)


if __name__ == "__main__":
    main()
