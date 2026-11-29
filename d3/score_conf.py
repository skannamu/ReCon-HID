#!/usr/bin/env python3
"""D3 confirmatory scoring of one split (runs once per split, after A_conf generation).

For every frozen B_MAIN model of the split (12 banks x RF/XGB/MLP, seed 20261107):
  * verify the model file hash against the frozen model list;
  * rebuild the split's normaliser exactly as transfer/runner.py (rule R1) and re-score the
    Test-normal windows; they must equal the saved B_MAIN scores bit for bit (integrity);
  * score A_conf (sets X1, X2, N, R), the SBU external-normal windows (D2) and the Test
    participant's N10 windows rebuilt from 1 ms-quantised timestamps (D2 control).
Scores are saved as npz; all metrics/tests are computed by d3/analyze_conf.py.

--selftest replaces A_conf by the (already inspected) A_final windows split into three
pseudo-sets by family, SBU by the Calibration-normal windows and the q1ms windows by the
Test-normal windows. It never reads A_conf, D2 SBU or q1ms data.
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

PROTOCOL = CODE_ROOT / "protocols/CONFIRMATORY_PROTOCOL_V1.json"
TAG = "D0_FROZEN_V1"
OUT_ROOT = R.V2_OUT_ROOT
B_MAIN = OUT_ROOT / "B_MAIN"
D2 = OUT_ROOT / "D2_EXT_NORMAL"
BANK_DIRS = ["rq2__random_iterative", "ablation__guided_window_random_parent",
             "ablation__random_window_guided_parent", "rq2__recon_hid", "rq2__static_mixed", "stage2__cge",
             "spec__STAT960", "spec__H_GG", "spec__H_RR", "spec__H_RG", "spec__H_GR", "spec__H_SMIX"]
TARGETS = ["random_forest", "xgboost", "mlp"]
SEED = 20261107
SETS = ["X1", "X2", "N", "R"]


def git(*args):
    return subprocess.run(["git", "-C", str(CODE_ROOT), *args], check=True, capture_output=True, text=True).stdout


def load_ds(paths):
    from src.data_v2 import FeatureV2WindowDataset
    ds, _ = FeatureV2WindowDataset.from_paths(paths)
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
    ap.add_argument("--aconf", default=str(OUT_ROOT / "D1_CONF/A_CONF_MANIFEST.json"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--banks", nargs="+", default=BANK_DIRS)
    a = ap.parse_args()
    t0 = time.monotonic()
    out_root = Path(a.out).resolve()
    R.need(R.within(out_root, OUT_ROOT), "out outside V2 root")
    R.need(not git("status", "--porcelain").strip(), "repository dirty")
    if not a.selftest:
        R.need(a.banks == BANK_DIRS, "confirmatory run scores all banks")
        R.need(TAG in git("tag", "--list", TAG).split(), f"tag {TAG} missing")
        frozen = git("show", f"{TAG}:protocols/CONFIRMATORY_PROTOCOL_V1.json")
        R.need(hashlib.sha256(frozen.encode()).hexdigest() == R.sha(PROTOCOL) == a.protocol_sha256,
               "protocol hash mismatch")
        proto = json.loads(frozen)
        R.need(proto["status"] == "frozen", "protocol not frozen")
        R.need(R.sha(Path(__file__)) == proto["evaluation"]["script_sha256"]["d3/score_conf.py"],
               "scorer changed since freeze")
        model_sha = json.loads((CODE_ROOT / proto["evaluation"]["model_list"]).read_text())
        R.need(R.sha(CODE_ROOT / proto["evaluation"]["model_list"]) == proto["evaluation"]["model_list_sha256"],
               "model list changed")
        aconf = json.loads(Path(a.aconf).read_text())
        R.need(aconf["protocol_sha256"] == R.sha(PROTOCOL), "A_conf generated under another protocol")
    out = out_root / a.split
    R.need(not (out / "DONE").exists(), "split already scored: the confirmatory evaluation runs once")
    out.mkdir(parents=True, exist_ok=True)

    info = R.split_inputs(a.split)
    train_raw, cal, test = _load_frozen_normal_splits(
        dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"], parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    norm = db._fit_normalizer(train)
    x_test = db._full_features(test, norm)

    feats, meta = {}, {}
    if a.selftest:
        af = load_ds(info["attack_paths"])
        fams = sorted({s.scenario for s in af})
        for name, fam in zip(["X1", "X2", "N"], fams):
            sub = type(af)([s for s in af if s.scenario == fam])
            feats[name] = db._full_features(sub, norm)
            meta[name + "_session"] = np.array([s.session_id for s in sub])
            meta[name + "_scenario"] = np.array([s.scenario for s in sub])
        feats["SBU"] = db._full_features(cal, norm)
        meta["SBU_participant"] = np.array([s.session_id for s in cal])
        feats["Q1"] = x_test.copy()
    else:
        for name in SETS:
            paths = [w["window_path"] for w in aconf["windows"] if w["set"] == name]
            ds = load_ds(paths)
            R.need(all(s.label == "attack" for s in ds), f"{name}: label")
            feats[name] = db._full_features(ds, norm)
            meta[name + "_session"] = np.array([s.session_id for s in ds])
            meta[name + "_scenario"] = np.array([s.scenario for s in ds])
        sbu = [json.loads(l) for l in (D2 / "SBU_MANIFEST.jsonl").read_text().splitlines() if l.strip()]
        sbu = [r for r in sbu if not r["excluded"]]
        R.need(all(R.sha(Path(r["window_path"])) == r["window_sha256"] for r in sbu), "SBU window hash")
        ds = load_ds([r["window_path"] for r in sbu])
        R.need(all(s.label == "normal" for s in ds), "SBU label")
        feats["SBU"] = db._full_features(ds, norm)
        meta["SBU_participant"] = np.array([s.participant_id for s in ds])
        q = [json.loads(l) for l in (D2 / "private_n10_q1ms/N10_Q1MS_MANIFEST.jsonl").read_text().splitlines()
             if l.strip()]
        test_sessions = {s.session_id for s in test}
        qds = load_ds([r["q1ms_path"] for r in q if r["participant"] == info["test"]])
        qds = type(qds)([s for s in qds if s.session_id in test_sessions])
        R.need(len(qds) == len(test), f"q1ms windows {len(qds)} != test windows {len(test)}")
        feats["Q1"] = db._full_features(qds, norm)
    priv = out / "private"
    priv.mkdir(mode=0o700, exist_ok=True)
    np.savez_compressed(priv / "index.npz", **meta)
    os.chmod(priv / "index.npz", 0o600)

    rows = []
    for bdir in a.banks:
        for tgt in TARGETS:
            cdir = B_MAIN / a.split / bdir / tgt / f"seed{SEED}"
            mpath = cdir / "model.joblib"
            if not a.selftest:
                rel = str(mpath.relative_to(OUT_ROOT))
                R.need(R.sha(mpath) == model_sha[rel], f"model hash {rel}")
            model = joblib.load(mpath)
            if tgt == "random_forest":
                model.n_jobs = 1
            ai = list(model.classes_).index(1)
            saved = np.load(cdir / "scores.npz")
            ts = model.predict_proba(x_test)[:, ai]
            R.need(np.array_equal(ts, saved["test"]), f"integrity: re-scored Test normal differs {bdir}/{tgt}")
            res = {k: model.predict_proba(v)[:, ai].astype(np.float64) for k, v in feats.items()}
            R.need(all(np.isfinite(v).all() for v in res.values()), "non-finite score")
            dst = out / bdir / tgt
            dst.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst / "scores_conf.npz", **res)
            rows.append(dict(bank=bdir, target=tgt, model_sha256=R.sha(mpath), integrity="test_scores_identical",
                             n={k: int(len(v)) for k, v in res.items()}))
    R.atomic_json(out / "RECEIPT.json", dict(split=a.split, selftest=a.selftest, git_head=git("rev-parse", "HEAD").strip(),
                                             protocol_sha256=None if a.selftest else R.sha(PROTOCOL),
                                             scorer_sha256=R.sha(Path(__file__)), rows=rows,
                                             seconds=round(time.monotonic() - t0, 1), finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, len(rows), round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
