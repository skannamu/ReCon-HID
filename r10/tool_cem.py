#!/usr/bin/env python3
"""E4 (2026-12-01, pre-submission, exploratory; pre-registered in working/LOG.md before any run).

Outside-optimiser attacker in a commodity-tool timing space. It shares neither the policy space nor
the search procedure of the ReCon-HID generator or of the recon_adaptive attacker (E1/E3):
  space     u in [0,1]^4 -> per-character delay 0-400 ms, uniform jitter maximum 0-200 ms,
            key hold 3-150 ms, uniform hold jitter 0-60 ms; report spacing 4-12 ms per session;
            payload-like command strings with Shift chords (same payloads as the A_conf2 tool stratum)
  optimiser cross-entropy method: 24 candidates per round, the 6 with the lowest session maximum
            window score (ties: lower mean) refit a diagonal Gaussian (smoothing 0.7, sd floor 0.03);
            5 rounds (Q = 120), then 24 fresh sessions from the final distribution.
Modes: 'score' queries the deployed detector (score oracle, its Calibration 1% threshold M0);
'zero_query' attacks a surrogate Random Forest built only from public data (SBU FIT half, as E3) with
120 uniformly sampled sessions of this space as its attack class, then sends the fresh sessions to every
deployed detector. Round 0 is identical for all targets of a split and seed (pre-optimisation control).
Metrics: full evasion (no window above threshold) at M0 and at the common operating point (98% quantile,
method 'higher', of the stored Test-normal scores, as R9B), first evading query, fresh-session speed.
Generated session files are deleted after scoring."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from d1.common import write_session  # noqa: E402
from d4 import sbu_common as S  # noqa: E402
from transfer import runner as R  # noqa: E402

OUT_ROOT = R.V2_OUT_ROOT
V1 = {"rq2__random_iterative": "RR", "rq2__recon_hid": "GG", "rq2__static_mixed": "SMIX",
      "spec__STAT960": "STAT960", "spec__H_GG": "H_GG"}
V2 = {"spec__V2_rf_ext_G": "V2_G", "spec__V2_rf_ext_R": "V2_R", "spec__V2_smix_ext": "SMIX_V2", "spec__H_V2": "H_V2"}
TARGETS = ["random_forest", "xgboost", "mlp"]
MODEL_SEED = 20261107
ROUNDS, POP, ELITE, ALPHA, SIG_MIN = 5, 24, 6, 0.7, 0.03
LO = np.array([0.0, 0.0, 3.0, 0.0])
HI = np.array([400.0, 200.0, 150.0, 60.0])
SBU = Path("/home/js/external_keystroke_datasets/prosody_feature_v2")
SBU_SPLIT_SEED = 2_600_000_101
BASE_SEED = 2_610_000_000


def params(u):
    return LO + (HI - LO) * np.clip(u, 0.0, 1.0)


def strokes_for(u, rng):
    d, j, h, hj = params(u)
    base = float(rng.uniform(4.0, 12.0))
    st, t = [], 1_000 * S.MS
    for vk, sh in S.payload_chars(rng):
        t += int(round((base + d + (rng.uniform(0, j) if j > 0 else 0.0)) * S.MS))
        hold = int(round((h + (rng.uniform(0, hj) if hj > 0 else 0.0)) * S.MS))
        if sh:
            st.append([0xA0, t - S.MS, t + hold + S.MS])
        st.append([vk, t, t + hold])
    st.sort(key=lambda s: s[1])
    for i in range(len(st)):  # a key cannot be pressed again while it is down: release 1 ms before
        for k in range(i + 1, len(st)):
            if st[k][1] >= st[i][2]:
                break
            if st[k][0] == st[i][0]:
                st[i][2] = max(st[k][1] - S.MS, st[i][1] + S.MS)
                break
    return [tuple(s) for s in st]


def main():
    import joblib
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.data_v2 import FeatureV2WindowDataset
    from src.journal_extension import detector_baselines as db
    from src.training_v9.scoring import quantile_threshold
    from transfer.normal_rules import apply_rule

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--r6-runner", default=str(OUT_ROOT / "R6_MAIN/runner"))
    a = ap.parse_args()
    t0 = time.monotonic()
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
    models = {}
    for root, arms in ((OUT_ROOT / "B_MAIN", V1), (Path(a.r6_runner), V2)):
        for b, arm in arms.items():
            for t in TARGETS:
                cdir = root / a.split / b / t / f"seed{MODEL_SEED}"
                m = joblib.load(cdir / "model.joblib")
                if t == "random_forest":
                    m.n_jobs = 1
                sv = np.load(cdir / "scores.npz")
                thr = float(dict(zip([round(float(x), 4) for x in sv["target_fprs"]], sv["thresholds"]))[0.01])
                thr2 = float(np.quantile(sv["test"], 0.98, method="higher"))
                models[(arm, t)] = (m, list(m.classes_).index(1), thr, thr2)

    counter = [0]

    def make(U, rng):
        """Generate one session per row of U; return per-session window datasets index and rates."""
        d = tmp / f"g{counter[0]:06d}"
        counter[0] += 1
        recs, rates = [], []
        for i, u in enumerate(U):
            st = strokes_for(u, rng)
            recs.append(write_session(d, f"e4_{counter[0]:06d}_{i:03d}", st, scenario="e4_tool_cem",
                                      input_source="e4_tool_space", metadata=dict(u=[float(x) for x in u])))
            p = np.sort([s[1] for s in st])
            rates.append((len(p) - 1) / ((p[-1] - p[0]) / 1e9))
        ds, _ = FeatureV2WindowDataset.from_paths([r["window_path"] for r in recs])
        sid = np.array([s.session_id for s in ds])
        ids = [r["session_id"] for r in recs]
        shutil.rmtree(d)
        return ds, sid, ids, np.array(rates)

    def per_session(sc, sid, ids):
        return [sc[sid == i] for i in ids]

    def cem(score_fn, thr, seed):
        rng = np.random.default_rng(seed)
        U = rng.uniform(0, 1, (POP, 4))
        mu = sig = None
        first, q, round0 = None, 0, None
        for rnd in range(ROUNDS):
            ds, sid, ids, _ = make(U, rng)
            per = per_session(score_fn(ds), sid, ids)
            if rnd == 0:
                round0 = (ds, sid, ids)
            for s in per:
                q += 1
                if first is None and not (s > thr).any():
                    first = q
            f = np.array([s.max() for s in per])
            mm = np.array([s.mean() for s in per])
            E = U[np.lexsort((mm, f))[:ELITE]]
            if rnd == 0:
                mu, sig = E.mean(0), np.maximum(E.std(0), SIG_MIN)
            else:
                mu = (1 - ALPHA) * mu + ALPHA * E.mean(0)
                sig = np.maximum((1 - ALPHA) * sig + ALPHA * E.std(0), SIG_MIN)
            U = np.clip(rng.normal(mu, sig, (POP, 4)), 0, 1)
        return mu, sig, first, round0

    def fresh(mu, sig, seed):
        rng = np.random.default_rng(seed)
        U = np.clip(rng.normal(mu, sig, (POP, 4)), 0, 1)
        return make(U, rng)

    def evaluate(ds, sid, ids, rates, arm, t):
        m, ai, thr, thr2 = models[(arm, t)]
        sc = m.predict_proba(db._full_features(ds, tnorm))[:, ai]
        per = per_session(sc, sid, ids)
        mx = np.array([s.max() for s in per])
        ev = mx <= thr
        return dict(threshold_m0=thr, threshold_fpr2=thr2, full_evasion_m0=float(ev.mean()),
                    full_evasion_fpr2=float((mx <= thr2).mean()), window_tpr_m0=float((sc > thr).mean()),
                    keys_per_s_median=float(np.median(rates)) if rates is not None else float("nan"),
                    keys_per_s_max_evading=float(rates[ev].max()) if rates is not None and ev.any() else float("nan")), mx

    rows, maxes = [], {}
    # ---- attacker's public data for the zero-query surrogate (built once per split, as E3)
    sur = None
    if True:
        rng0 = np.random.default_rng(BASE_SEED + 7 + split_off)
        srows = list(csv.DictReader(open(SBU / "manifests/session_manifest.csv", encoding="utf-8-sig")))
        parts = sorted({r["participant_id"] for r in srows})
        perm = np.random.default_rng(SBU_SPLIT_SEED).permutation(len(parts))
        fit = {parts[i] for i in perm[: len(parts) // 2]}
        by = {}
        for r in srows:
            if r["participant_id"] in fit:
                by.setdefault(r["participant_id"], []).append(r)
        users = sorted(by)
        pick = [users[i] for i in rng0.permutation(len(users))[:300]]
        from d2.ext_normal import build_windows, read_events
        from src.features.window_builder import write_windows_csv
        priv = out / "private"
        priv.mkdir(mode=0o700, exist_ok=True)
        paths = []
        for j, u in enumerate(pick):
            r = by[u][int(rng0.integers(len(by[u])))]
            raw = Path(r["raw_csv"])
            raw = raw if raw.is_absolute() else SBU / raw
            win = [w for i, w in enumerate(build_windows(read_events(raw), f"att_{j:03d}", r["subset"],
                                                         "external_prosody_browser_js", "normal")) if i % 5 == 0]
            if win:
                wp = priv / f"att_{j:03d}.csv"
                write_windows_csv(win, wp)
                paths.append(wp)
        nds, _ = FeatureV2WindowDataset.from_paths(paths)
        half = rng0.permutation(len(nds))
        tr = FeatureV2WindowDataset([nds[int(i)] for i in half[: len(half) // 2]])
        ho = FeatureV2WindowDataset([nds[int(i)] for i in half[len(half) // 2:]])
        anorm = db._fit_normalizer(tr)
        ads, _, _, _ = make(rng0.uniform(0, 1, (120, 4)), rng0)
        xn, xa = db._full_features(tr, anorm), db._full_features(ads, anorm)
        sur = R.make_model("random_forest", (BASE_SEED + split_off) % (2 ** 31), len(xn), len(xa), 8)
        R.fit_model(sur, "random_forest", np.concatenate([xn, xa]), np.r_[np.zeros(len(xn), int), np.ones(len(xa), int)])
        sur.n_jobs = 1
        sai = list(sur.classes_).index(1)
        sthr = float(quantile_threshold(sur.predict_proba(db._full_features(ho, anorm))[:, sai], target_fpr=0.01))
        shutil.rmtree(priv)
        n_att_windows = len(nds)

    for si in a.seeds:
        sd = BASE_SEED + 1000 * si + split_off
        # zero-query: optimise against the surrogate only
        mu, sig, first, _ = cem(lambda ds: sur.predict_proba(db._full_features(ds, anorm))[:, sai], sthr, sd)
        ds, sid, ids, rates = fresh(mu, sig, sd + 1)
        ssc = sur.predict_proba(db._full_features(ds, anorm))[:, sai]
        smx = np.array([s.max() for s in per_session(ssc, sid, ids)])
        rows.append(dict(split=a.split, seed=si, mode="zero_query", arm="SURROGATE", target="attacker_rf",
                         full_evasion_m0=float((smx <= sthr).mean()), threshold_m0=sthr,
                         **{f"mu_{k}": float(v) for k, v in zip(("delay", "jitter", "hold", "hold_jitter"), params(mu))}))
        for (arm, t) in models:
            r, mx = evaluate(ds, sid, ids, rates, arm, t)
            rows.append(dict(split=a.split, seed=si, mode="zero_query", arm=arm, target=t, **r))
            maxes[f"zq_s{si}__{arm}__{t}"] = mx
        # score oracle against each deployed detector; round 0 identical across targets
        r0_done = False
        for (arm, t), (m, ai, thr, thr2) in models.items():
            mu, sig, first, round0 = cem(lambda ds, m=m, ai=ai: m.predict_proba(db._full_features(ds, tnorm))[:, ai], thr, sd)
            if not r0_done:
                for (arm2, t2) in models:
                    r, mx = evaluate(*round0, None, arm2, t2)
                    rows.append(dict(split=a.split, seed=si, mode="round0", arm=arm2, target=t2, **r))
                    maxes[f"r0_s{si}__{arm2}__{t2}"] = mx
                r0_done = True
            ds, sid, ids, rates = fresh(mu, sig, sd + 1)
            r, mx = evaluate(ds, sid, ids, rates, arm, t)
            rows.append(dict(split=a.split, seed=si, mode="score", arm=arm, target=t, first_evasion_query=first, **r,
                             **{f"mu_{k}": float(v) for k, v in zip(("delay", "jitter", "hold", "hold_jitter"), params(mu))}))
            maxes[f"sc_s{si}__{arm}__{t}"] = mx
    if tmp.exists():
        shutil.rmtree(tmp)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("split", "seed", "mode", "arm", "target"), k))
    with open(out / "E4_ROWS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out / "E4_SESSION_MAX.npz", **maxes)
    R.atomic_json(out / "RECEIPT.json", dict(split=a.split, seeds=a.seeds, rows=len(rows), surrogate_threshold=sthr,
                                             attacker_normal_windows=n_att_windows, script_sha256=R.sha(Path(__file__)),
                                             seconds=round(time.monotonic() - t0, 1), finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, len(rows), round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
