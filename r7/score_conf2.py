#!/usr/bin/env python3
"""Phase R7 confirmatory scoring of one split on A_conf2 (runs once per split, after the D0-v2 freeze
and the A_conf2 generation).

Models: v1 B_MAIN (12 banks) and the R6 v2 arms (V2_G, V2_R, SMIX_V2, H_V2), RF/XGB/MLP, seed 20261107.
Checks: clean repo, tag D0V2_FROZEN, protocol hash, scorer hash frozen in the protocol, every model
file hash equals the frozen model list, A_conf2 manifest generated under this protocol, and the
re-scored Test-normal windows equal the saved scores bit for bit. Scored sets: NB, NH, NG, NT, KX1,
KX2 (A_conf2), AALTO (Aalto EVAL_NORMAL, first use) and SBU (D2). The index file keeps per-window
session ids, window ids and end keystroke indices (R1 operational metrics).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

PROTOCOL = CODE_ROOT / "protocols/CONFIRMATORY_PROTOCOL_V2.json"
TAG = "D0V2_FROZEN"
O = R.V2_OUT_ROOT
TARGETS = ["random_forest", "xgboost", "mlp"]
SEED = 20261107
SETS = ["NB", "NH", "NG", "NT", "KX1", "KX2"]


def git(*args):
    return subprocess.run(["git", "-C", str(CODE_ROOT), *args], check=True, capture_output=True, text=True).stdout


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
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol-sha256", default="")
    ap.add_argument("--selftest-protocol", default="",
                    help="pipeline test only: untagged protocol whose A_conf2 = already-inspected A_conf/A_final windows")
    a = ap.parse_args()
    t0 = time.monotonic()
    selftest = bool(a.selftest_protocol)
    if selftest:
        proto = json.loads(Path(a.selftest_protocol).read_text())
        R.need(proto["status"] == "selftest", "selftest protocol")
        model_sha = None
        man = json.loads((O / proto["a_conf2"]["manifest"]).read_text())
    else:
        R.need(not git("status", "--porcelain").strip(), "repository dirty")
        R.need(TAG in git("tag", "--list", TAG).split(), f"tag {TAG} missing")
        frozen = git("show", f"{TAG}:protocols/{PROTOCOL.name}")
        R.need(hashlib.sha256(frozen.encode()).hexdigest() == R.sha(PROTOCOL) == a.protocol_sha256, "protocol hash")
        proto = json.loads(frozen)
        R.need(proto["status"] == "frozen", "protocol not frozen")
        R.need(R.sha(Path(__file__)) == proto["evaluation"]["script_sha256"]["r7/score_conf2.py"], "scorer changed")
        mlist = CODE_ROOT / proto["evaluation"]["model_list"]
        R.need(R.sha(mlist) == proto["evaluation"]["model_list_sha256"], "model list changed")
        model_sha = json.loads(mlist.read_text())
        man = json.loads((O / proto["a_conf2"]["manifest"]).read_text())
        R.need(man["protocol_sha256"] == R.sha(PROTOCOL), "A_conf2 generated under another protocol")
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, O), "out outside V2 root")
    R.need(not (out / "DONE").exists(), "split already scored: the confirmatory evaluation runs once")
    out.mkdir(parents=True, exist_ok=True)
    info = R.split_inputs(a.split)
    train_raw, cal, test = _load_frozen_normal_splits(dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"],
                                                      parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    norm = db._fit_normalizer(train)
    x_test = db._full_features(test, norm)
    feats, meta = {}, {}
    for name in SETS:
        ws = [w for w in man["windows"] if w["set"] == name]
        R.need(all(R.sha(Path(w["window_path"])) == w["window_sha256"] for w in ws), f"{name} window hash")
        ds = load_ds([w["window_path"] for w in ws])
        R.need(all(s.label == "attack" for s in ds), f"{name}: label")
        feats[name] = db._full_features(ds, norm)
        meta[name + "_session"] = np.array([s.session_id for s in ds])
        meta[name + "_scenario"] = np.array([s.scenario for s in ds])
        meta[name + "_window_id"] = np.array([s.window_id for s in ds])
    ext = (("AALTO", O / "D2_EXT_NORMAL/SBU_MANIFEST.jsonl"), ("SBU", O / "D2_EXT_NORMAL/SBU_MANIFEST.jsonl")) if selftest else \
        (("AALTO", O / "R3_AALTO/EVAL_NORMAL_MANIFEST.jsonl"), ("SBU", O / "D2_EXT_NORMAL/SBU_MANIFEST.jsonl"))
    for name, mpath in ext:  # selftest never reads Aalto EVAL_NORMAL (SBU stands in)
        recs = [json.loads(l) for l in mpath.read_text().splitlines() if l.strip()]
        recs = [r for r in recs if not r["excluded"]]
        R.need(all(R.sha(Path(r["window_path"])) == r["window_sha256"] for r in recs), f"{name} window hash")
        ds = load_ds([r["window_path"] for r in recs])
        R.need(all(s.label == "normal" for s in ds), f"{name} label")
        feats[name] = db._full_features(ds, norm)
        meta[name + "_participant"] = np.array([s.participant_id for s in ds])
    priv = out / "private"
    priv.mkdir(mode=0o700, exist_ok=True)
    np.savez_compressed(priv / "index.npz", **meta)
    os.chmod(priv / "index.npz", 0o600)
    rows = []
    for root_rel, banks in proto["evaluation"]["banks"].items():
        root = O / root_rel
        for bdir in banks:
            for tgt in TARGETS:
                cdir = root / a.split / bdir / tgt / f"seed{SEED}"
                mpath = cdir / "model.joblib"
                rel = str(mpath.relative_to(O))
                if not selftest:
                    R.need(R.sha(mpath) == model_sha[rel], f"model hash {rel}")
                model = joblib.load(mpath)
                if tgt == "random_forest":
                    model.n_jobs = 1
                ai = list(model.classes_).index(1)
                R.need(np.array_equal(model.predict_proba(x_test)[:, ai], np.load(cdir / "scores.npz")["test"]),
                       f"integrity {bdir}/{tgt}")
                res = {k: model.predict_proba(v)[:, ai].astype(np.float64) for k, v in feats.items()}
                R.need(all(np.isfinite(v).all() for v in res.values()), "non-finite score")
                dst = out / root_rel.replace("/", "_") / bdir / tgt
                dst.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dst / "scores_conf2.npz", **res)
                rows.append(dict(root=root_rel, bank=bdir, target=tgt, model_sha256=R.sha(mpath)))
    R.atomic_json(out / "RECEIPT.json", dict(split=a.split, git_head=git("rev-parse", "HEAD").strip(), selftest=selftest,
                                             protocol_sha256=None if selftest else R.sha(PROTOCOL), scorer_sha256=R.sha(Path(__file__)),
                                             rows=rows, seconds=round(time.monotonic() - t0, 1), finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, len(rows), round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
