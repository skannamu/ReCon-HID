#!/usr/bin/env python3
"""R9b E3 rerun with score saving (identical attack to drafts/r8/surrogate_attack.py; additionally saves per-target fresh-session
window scores and scores the attacker's pre-optimisation round-0 pool as a control).
R8 E3: zero-query transfer attacker. The attacker never queries the deployed detector. It knows the
published method (raw-event ReCon generator, 612-d window features, recon_adaptive search) and has only
public data: SBU FIT-half normal typing (same participant split as E2, seed 2600000101). It
  1) builds a normal set from up to 300 FIT users (one session each, windows stride 5; half for
     training, half for the surrogate's 1% threshold), fits its own normaliser on it,
  2) generates its own initial attack pool (ReCon generator, 6 adaptive families, 120 sessions),
  3) trains a surrogate RF (transfer RF settings) and runs the unchanged recon_adaptive search
     (5 rounds x 24, Q = 120 surrogate queries) against the surrogate,
  4) scores the 24 fresh sessions with every target detector of the split (their own normaliser and
     Calibration 1% threshold) -> full evasion, window TPR, session detection.
Run once per split; the same fresh sessions are used for all targets (fair comparison)."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code")
sys.path.insert(0, str(CODE_ROOT))
from e import adaptive_search as E  # noqa: E402
from transfer import runner as R  # noqa: E402

SBU = Path("/home/js/external_keystroke_datasets/prosody_feature_v2")
SPLIT_SEED = 2_600_000_101
V1 = {"rq2__random_iterative": "RR", "rq2__recon_hid": "GG", "rq2__static_mixed": "SMIX", "spec__STAT960": "STAT960",
      "spec__H_GG": "H_GG", "spec__H_RR": "H_RR"}
V2 = {"spec__V2_rf_ext_G": "V2_G", "spec__V2_rf_ext_R": "V2_R", "spec__V2_smix_ext": "SMIX_V2", "spec__H_V2": "H_V2"}
TARGETS = ["random_forest", "xgboost", "mlp"]


def main():
    import joblib
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.coevolution_v9.raw_attack_generator import (ADAPTIVE_FAMILIES, RawAttackGenerationConfig,
                                                         generate_raw_attack_pool)
    from src.data_v2 import FeatureV2WindowDataset
    from src.journal_extension import detector_baselines as db
    from src.journal_extension.adaptive_attack_search import run_iterative_attack_search
    from src.journal_extension.matrix_detector_adapter import ThresholdDetectorAdapter
    from src.training_v9.scoring import quantile_threshold
    from transfer.normal_rules import apply_rule

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--r6-runner", default=str(R.V2_OUT_ROOT / "R6_MAIN/runner"))
    a = ap.parse_args()
    t0 = time.monotonic()
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    R.need(not (out / "DONE").exists(), "done")
    out.mkdir(parents=True, exist_ok=True)
    seed = int(SPLIT_SEED + 7 + sum(ord(c) for c in a.split))
    rng = np.random.default_rng(seed)
    # ---- attacker's public normal data (SBU FIT half)
    rows = list(csv.DictReader(open(SBU / "manifests/session_manifest.csv", encoding="utf-8-sig")))
    parts = sorted({r["participant_id"] for r in rows})
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(parts))
    fit = {parts[i] for i in perm[: len(parts) // 2]}
    by = {}
    for r in rows:
        if r["participant_id"] in fit:
            by.setdefault(r["participant_id"], []).append(r)
    users = sorted(by)
    pick = [users[i] for i in rng.permutation(len(users))[:300]]
    from d2.ext_normal import build_windows, read_events
    from src.features.window_builder import write_windows_csv
    paths = []
    priv = out / "private"
    priv.mkdir(mode=0o700, exist_ok=True)
    for j, u in enumerate(pick):
        r = by[u][int(rng.integers(len(by[u])))]
        raw = Path(r["raw_csv"])
        raw = raw if raw.is_absolute() else SBU / raw
        win = [w for i, w in enumerate(build_windows(read_events(raw), f"att_{j:03d}", r["subset"],
                                                     "external_prosody_browser_js", "normal")) if i % 5 == 0]
        if win:
            wp = priv / f"att_{j:03d}.csv"
            write_windows_csv(win, wp)
            paths.append(wp)
    nds, _ = FeatureV2WindowDataset.from_paths(paths)
    half = rng.permutation(len(nds))
    tr = FeatureV2WindowDataset([nds[int(i)] for i in half[: len(half) // 2]])
    ho = FeatureV2WindowDataset([nds[int(i)] for i in half[len(half) // 2:]])
    anorm = db._fit_normalizer(tr)
    feat_a = lambda ds: db._full_features(ds, anorm)  # noqa: E731
    # ---- attacker's own initial attack pool
    gen = generate_raw_attack_pool(output_root=out / "attacker_pool", round_name="E3_init",
                                   config=RawAttackGenerationConfig(candidates=120, keystrokes_per_candidate=72, seed=seed,
                                                                    generation=0, mutation_strength=0.18,
                                                                    parent_policy_path=None, families=ADAPTIVE_FAMILIES))
    ads, _ = FeatureV2WindowDataset.from_paths(gen["window_paths"])
    xn, xa = feat_a(tr), feat_a(ads)
    sur = R.make_model("random_forest", seed % (2 ** 31), len(xn), len(xa), 8)
    R.fit_model(sur, "random_forest", np.concatenate([xn, xa]), np.r_[np.zeros(len(xn), int), np.ones(len(xa), int)])
    sur.n_jobs = 1
    sai = list(sur.classes_).index(1)
    sthr = float(quantile_threshold(sur.predict_proba(feat_a(ho))[:, sai], target_fpr=0.01))
    adapter = ThresholdDetectorAdapter(name="E3_surrogate", threshold=sthr,
                                       scorer=lambda ds: sur.predict_proba(feat_a(ds))[:, sai])
    proto = copy.deepcopy(json.loads(E.EXT_PROTOCOL.read_text()))
    sdir = out / "recon_adaptive_surrogate"
    res = run_iterative_attack_search(protocol=proto, split_id=a.split, output_dir=sdir, method="recon_adaptive",
                                      adapter=adapter)
    fresh = E.load_sessions(res["fresh_manifest_path"])
    rates = {e["session_id"]: E.session_rate(e["raw_path"]) for e in fresh}
    # ---- targets (their own split pipeline)
    info = R.split_inputs(a.split)
    train_raw, cal, test = _load_frozen_normal_splits(dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"],
                                                      parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    tnorm = db._fit_normalizer(train)
    feat_t = lambda ds: db._full_features(ds, tnorm)  # noqa: E731
    out_rows = []
    r0 = E.load_sessions(next((sdir / "round_00" / "generation").rglob("*manifest*.jsonl")))
    r0_rates = {e["session_id"]: E.session_rate(e["raw_path"]) for e in r0}
    s_sid, s_sc = E.score_sessions(fresh, feat_a, sur, sai)
    out_rows.append(dict(split=a.split, arm="SURROGATE", target="attacker_rf", threshold=sthr, pool="fresh",
                         **E.session_metrics(fresh, s_sid, s_sc, sthr, rates)))
    for root, arms in ((R.V2_OUT_ROOT / "B_MAIN", V1), (Path(a.r6_runner), V2)):
        for b, arm in arms.items():
            for t in TARGETS:
                cdir = root / a.split / b / t / "seed20261107"
                m = joblib.load(cdir / "model.joblib")
                if t == "random_forest":
                    m.n_jobs = 1
                sv = np.load(cdir / "scores.npz")
                thr = float(dict(zip([round(float(x), 4) for x in sv["target_fprs"]], sv["thresholds"]))[0.01])
                ai = list(m.classes_).index(1)
                sid, sc = E.score_sessions(fresh, feat_t, m, ai)
                out_rows.append(dict(split=a.split, arm=arm, target=t, threshold=thr, pool="fresh",
                                     **E.session_metrics(fresh, sid, sc, thr, rates)))
                np.savez_compressed(out / f"fresh_scores__{b}__{t}.npz", session=sid, score=sc)
                sid0, sc0 = E.score_sessions(r0, feat_t, m, ai)
                out_rows.append(dict(split=a.split, arm=arm, target=t, threshold=thr, pool="round0",
                                     **E.session_metrics(r0, sid0, sc0, thr, r0_rates)))
                np.savez_compressed(out / f"round0_scores__{b}__{t}.npz", session=sid0, score=sc0)
    with open(out / "E3_ROWS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    E.cleanup(sdir, 5)
    import shutil
    shutil.rmtree(out / "attacker_pool")
    shutil.rmtree(priv)
    R.atomic_json(out / "RECEIPT.json", dict(split=a.split, attacker_normal_windows=len(nds), attacker_users=len(paths),
                                             surrogate_threshold=sthr, seed=seed, script_sha256=R.sha(Path(__file__)),
                                             seconds=round(time.monotonic() - t0, 1), finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
