#!/usr/bin/env python3
"""R12 step 1 (2026-12-10; design R12 v2, approved by the user): recover the final E4 search distributions.

E4 (r10/tool_cem.py, X6 in r11/e4_ext.py) stored only the final mean (mu) of each cross-entropy search.
This script re-runs the identical, seed-determined search for the two R12 E-arm targets on one split:
  GG   = rq2__recon_hid / random_forest   (B_MAIN)
  T_G  = spec__V2_rf_tool_G / random_forest (R11_TOOL/runner)
for attacker seeds 0 and 1, and stores mu, sigma and the 24 fresh parameter vectors.
Reproduction checks (must hold exactly): mu equals the stored mu_* of E4_ROWS.csv / E4X_ROWS.csv, and the
maximum window score of every regenerated fresh session equals the stored session maximum (E4_SESSION_MAX.npz /
E4X_SESSION_MAX.npz). CPU inference only; no model is trained. Generated session files are deleted."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from d1.common import write_session  # noqa: E402
from r10 import tool_cem as E  # noqa: E402
from transfer import runner as R  # noqa: E402

OUT_ROOT = R.V2_OUT_ROOT
TARGETS = {"GG": (OUT_ROOT / "B_MAIN", "rq2__recon_hid", OUT_ROOT / "R10_E4", "E4"),
           "T_G": (OUT_ROOT / "R11_TOOL/runner", "spec__V2_rf_tool_G", OUT_ROOT / "R11_TOOL/e4x", "E4X")}
LEARNER = "random_forest"
KEYS = ("delay", "jitter", "hold", "hold_jitter")


def main():
    import joblib
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.data_v2 import FeatureV2WindowDataset
    from src.journal_extension import detector_baselines as db
    from transfer.normal_rules import apply_rule

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, OUT_ROOT), "out outside V2 root")
    R.need(not (out / "DONE").exists(), "split already done")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp"
    split_off = sum(ord(c) for c in a.split)
    info = R.split_inputs(a.split)
    train_raw, _, _ = _load_frozen_normal_splits(dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"],
                                                 parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    tnorm = db._fit_normalizer(train)
    counter = [0]

    def make(U, rng):  # identical session construction to r10/tool_cem.make
        d = tmp / f"g{counter[0]:06d}"
        counter[0] += 1
        recs = []
        for i, u in enumerate(U):
            st = E.strokes_for(u, rng)
            recs.append(write_session(d, f"e4_{counter[0]:06d}_{i:03d}", st, scenario="e4_tool_cem",
                                      input_source="e4_tool_space", metadata=dict(u=[float(x) for x in u])))
        ds, _ = FeatureV2WindowDataset.from_paths([r["window_path"] for r in recs])
        sid = np.array([s.session_id for s in ds])
        ids = [r["session_id"] for r in recs]
        shutil.rmtree(d)
        return ds, sid, ids

    def per_session(sc, sid, ids):
        return [sc[sid == i] for i in ids]

    def cem(score_fn, seed):  # identical to r10/tool_cem.cem (threshold only affects first-evasion bookkeeping)
        rng = np.random.default_rng(seed)
        U = rng.uniform(0, 1, (E.POP, 4))
        mu = sig = None
        for rnd in range(E.ROUNDS):
            ds, sid, ids = make(U, rng)
            per = per_session(score_fn(ds), sid, ids)
            f = np.array([s.max() for s in per])
            mm = np.array([s.mean() for s in per])
            El = U[np.lexsort((mm, f))[:E.ELITE]]
            if rnd == 0:
                mu, sig = El.mean(0), np.maximum(El.std(0), E.SIG_MIN)
            else:
                mu = (1 - E.ALPHA) * mu + E.ALPHA * El.mean(0)
                sig = np.maximum((1 - E.ALPHA) * sig + E.ALPHA * El.std(0), E.SIG_MIN)
            U = np.clip(rng.normal(mu, sig, (E.POP, 4)), 0, 1)
        return mu, sig

    res = {"split": a.split, "learner": LEARNER, "targets": {}}
    ok_all = True
    for arm, (root, bank, eroot, tag) in TARGETS.items():
        cdir = root / a.split / bank / LEARNER / f"seed{E.MODEL_SEED}"
        m = joblib.load(cdir / "model.joblib")
        m.n_jobs = 1
        ai = list(m.classes_).index(1)
        sv = np.load(cdir / "scores.npz")
        thr = float(dict(zip([round(float(x), 4) for x in sv["target_fprs"]], sv["thresholds"]))[0.01])
        fn = (lambda ds, m=m, ai=ai: m.predict_proba(db._full_features(ds, tnorm))[:, ai])
        rows = list(csv.DictReader(open(eroot / a.split / f"{tag}_ROWS.csv")))
        stored_max = np.load(eroot / a.split / f"{tag}_SESSION_MAX.npz")
        res["targets"][arm] = {"bank": bank, "threshold_m0": thr, "seeds": {}}
        for si in (0, 1):
            sd = E.BASE_SEED + 1000 * si + split_off
            mu, sig = cem(fn, sd)
            rng = np.random.default_rng(sd + 1)  # identical to r10/tool_cem.fresh
            U = np.clip(rng.normal(mu, sig, (E.POP, 4)), 0, 1)
            ds, sid, ids = make(U, rng)
            mx = np.array([s.max() for s in per_session(fn(ds), sid, ids)])
            row = [r for r in rows if r["mode"] == "score" and r["arm"] == arm and r["target"] == LEARNER
                   and int(r["seed"]) == si]
            R.need(len(row) == 1, f"stored row {arm} {si}")
            mu_stored = np.array([float(row[0][f"mu_{k}"]) for k in KEYS])
            mu_ok = bool(np.allclose(E.params(mu), mu_stored, rtol=0, atol=1e-9))
            smax = stored_max[f"sc_s{si}__{arm}__{LEARNER}"]
            max_ok = bool(len(smax) == len(mx) and np.allclose(smax, mx, rtol=0, atol=1e-12))
            ok_all &= mu_ok and max_ok
            res["targets"][arm]["seeds"][str(si)] = dict(
                attacker_seed=sd, mu_u=mu.tolist(), sigma_u=sig.tolist(),
                mu_params=dict(zip(KEYS, E.params(mu).tolist())), fresh_u=U.tolist(),
                fresh_session_max=mx.tolist(), fresh_evades_m0=(mx <= thr).tolist(),
                stored_full_evasion_m0=float(row[0]["full_evasion_m0"]),
                check_mu_equal=mu_ok, check_session_max_equal=max_ok)
    if tmp.exists():
        shutil.rmtree(tmp)
    res["reproduced"] = ok_all
    res["script_sha256"] = R.sha(Path(__file__))
    res["tool_cem_sha256"] = R.sha(CODE_ROOT / "r10/tool_cem.py")
    res["finished"] = R.now_iso()
    R.atomic_json(out / "E4_RECOVERED.json", res)
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, "reproduced" if ok_all else "MISMATCH", flush=True)


if __name__ == "__main__":
    main()
