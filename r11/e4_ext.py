#!/usr/bin/env python3
"""X6/X7 (2026-12-02, post hoc, exploratory; pre-registered in working/LOG.md): the E4 outside optimiser
(r10/tool_cem.py, unchanged session construction, optimiser, seeds and surrogate) against
  reference  the nine E4 banks (must reproduce the stored E4 rows and session maxima exactly),
  X6         the tool-covered loop banks T_G, T_R, SMIX_T (r11/loop_tool.py),
  X7         layered detectors L_X = bank X OR the interval-regularity rule, X in {GG, V2_G, STAT960, T_G};
             each component at its own Calibration 1% threshold; window margin = max over components of
             (score - threshold) / (Calibration-normal IQR of that component); evasion iff every margin <= 0.
Passive (X7): every evaluated session set is also scored by the interval-regularity and short-hold rules
(R2/R10 definitions) at their Calibration 1% thresholds. All targets: RF, XGBoost, MLP; two attacker seeds."""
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
from r10 import tool_cem as E  # noqa: E402
from transfer import runner as R  # noqa: E402

OUT_ROOT = R.V2_OUT_ROOT
T_BANKS = {"spec__V2_rf_tool_G": "T_G", "spec__V2_rf_tool_R": "T_R", "spec__V2_smix_tool": "SMIX_T"}
LAYERED = ["GG", "V2_G", "STAT960", "T_G"]


def reg_rule(ds):
    return -ds.context_array.astype(np.float64)[:, 2]


def hold_rule(ds):
    return -np.median(ds.sequence_array.astype(np.float64)[:, :, 0], axis=1)


def iqr(v):
    q = np.quantile(v, [0.25, 0.75])
    s = float(q[1] - q[0])
    return s if s > 0 else float(np.std(v)) or 1.0


def main():
    import joblib
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.data_v2 import FeatureV2WindowDataset
    from src.journal_extension import detector_baselines as db
    from src.training_v9.scoring import quantile_threshold
    from transfer.normal_rules import apply_rule
    from src.features.schema import SEQUENCE_FEATURES, WINDOW_CONTEXT_FEATURES
    R.need(SEQUENCE_FEATURES[0] == "hold_time_s" and WINDOW_CONTEXT_FEATURES[2] == "active_press_interval_robust_cv",
           "feature layout")

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--r6-runner", default=str(OUT_ROOT / "R6_MAIN/runner"))
    ap.add_argument("--t-runner", default=str(OUT_ROOT / "R11_TOOL/runner"))
    a = ap.parse_args()
    t0 = time.monotonic()
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, OUT_ROOT), "out outside V2 root")
    R.need(not (out / "DONE").exists(), "split already done")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp"
    split_off = sum(ord(c) for c in a.split)

    info = R.split_inputs(a.split)
    train_raw, cal, test = _load_frozen_normal_splits(dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"],
                                                      parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    tnorm = db._fit_normalizer(train)
    rule_thr = {"reg": float(quantile_threshold(reg_rule(cal), target_fpr=0.01)),
                "hold": float(quantile_threshold(hold_rule(cal), target_fpr=0.01))}
    reg_iqr = iqr(reg_rule(cal))
    reg_test = reg_rule(test)
    rule_test_fpr = {"reg": float((reg_test > rule_thr["reg"]).mean()), "hold": float((hold_rule(test) > rule_thr["hold"]).mean())}

    targets = {}  # (arm, learner) -> dict(fn, thr, thr2, test_fpr)
    bank = {}
    for root, arms in ((OUT_ROOT / "B_MAIN", E.V1), (Path(a.r6_runner), E.V2), (Path(a.t_runner), T_BANKS)):
        for b, arm in arms.items():
            for t in E.TARGETS:
                cdir = root / a.split / b / t / f"seed{E.MODEL_SEED}"
                m = joblib.load(cdir / "model.joblib")
                if t == "random_forest":
                    m.n_jobs = 1
                sv = np.load(cdir / "scores.npz")
                thr = float(dict(zip([round(float(x), 4) for x in sv["target_fprs"]], sv["thresholds"]))[0.01])
                ai = list(m.classes_).index(1)
                fn = (lambda ds, m=m, ai=ai: m.predict_proba(db._full_features(ds, tnorm))[:, ai])
                bank[(arm, t)] = dict(fn=fn, thr=thr, iqr=iqr(sv["cal"]), test=sv["test"])
                targets[(arm, t)] = dict(fn=fn, thr=thr, thr2=float(np.quantile(sv["test"], 0.98, method="higher")),
                                         test_fpr=float((sv["test"] > thr).mean()))
    for arm in LAYERED:
        for t in E.TARGETS:
            b = bank[(arm, t)]

            def fn(ds, b=b):
                return np.maximum((b["fn"](ds) - b["thr"]) / b["iqr"], (reg_rule(ds) - rule_thr["reg"]) / reg_iqr)
            tm = np.maximum((b["test"] - b["thr"]) / b["iqr"], (reg_test - rule_thr["reg"]) / reg_iqr)
            targets[("L_" + arm, t)] = dict(fn=fn, thr=0.0, thr2=float(np.quantile(tm, 0.98, method="higher")),
                                            test_fpr=float((tm > 0).mean()))

    counter = [0]

    def make(U, rng):
        d = tmp / f"g{counter[0]:06d}"
        counter[0] += 1
        recs, rates = [], []
        for i, u in enumerate(U):
            st = E.strokes_for(u, rng)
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

    def cem(score_fn, thr, seed):  # identical to r10/tool_cem.cem
        rng = np.random.default_rng(seed)
        U = rng.uniform(0, 1, (E.POP, 4))
        mu = sig = None
        first, q, round0 = None, 0, None
        for rnd in range(E.ROUNDS):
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
            El = U[np.lexsort((mm, f))[:E.ELITE]]
            if rnd == 0:
                mu, sig = El.mean(0), np.maximum(El.std(0), E.SIG_MIN)
            else:
                mu = (1 - E.ALPHA) * mu + E.ALPHA * El.mean(0)
                sig = np.maximum((1 - E.ALPHA) * sig + E.ALPHA * El.std(0), E.SIG_MIN)
            U = np.clip(rng.normal(mu, sig, (E.POP, 4)), 0, 1)
        return mu, sig, first, round0

    def fresh(mu, sig, seed):
        rng = np.random.default_rng(seed)
        U = np.clip(rng.normal(mu, sig, (E.POP, 4)), 0, 1)
        return make(U, rng)

    def evaluate(ds, sid, ids, rates, key):
        T = targets[key]
        sc = T["fn"](ds)
        mx = np.array([s.max() for s in per_session(sc, sid, ids)])
        ev = mx <= T["thr"]
        return dict(threshold_m0=T["thr"], threshold_fpr2=T["thr2"], test_window_fpr_m0=T["test_fpr"],
                    full_evasion_m0=float(ev.mean()), full_evasion_fpr2=float((mx <= T["thr2"]).mean()),
                    window_tpr_m0=float((sc > T["thr"]).mean()),
                    keys_per_s_median=float(np.median(rates)) if rates is not None else float("nan"),
                    keys_per_s_max_evading=float(rates[ev].max()) if rates is not None and ev.any() else float("nan")), mx

    rows, maxes = [], {}

    def rules_passive(ds, sid, ids, key):
        for nm, fn in (("reg", reg_rule), ("hold", hold_rule)):
            maxes[f"rule_{nm}__{key}"] = np.array([s.max() for s in per_session(fn(ds) - rule_thr[nm], sid, ids)])

    # ---- zero-query surrogate: identical to r10/tool_cem
    rng0 = np.random.default_rng(E.BASE_SEED + 7 + split_off)
    srows = list(csv.DictReader(open(E.SBU / "manifests/session_manifest.csv", encoding="utf-8-sig")))
    parts = sorted({r["participant_id"] for r in srows})
    perm = np.random.default_rng(E.SBU_SPLIT_SEED).permutation(len(parts))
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
        raw = raw if raw.is_absolute() else E.SBU / raw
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
    sur = R.make_model("random_forest", (E.BASE_SEED + split_off) % (2 ** 31), len(xn), len(xa), 8)
    R.fit_model(sur, "random_forest", np.concatenate([xn, xa]), np.r_[np.zeros(len(xn), int), np.ones(len(xa), int)])
    sur.n_jobs = 1
    sai = list(sur.classes_).index(1)
    sthr = float(quantile_threshold(sur.predict_proba(db._full_features(ho, anorm))[:, sai], target_fpr=0.01))
    shutil.rmtree(priv)
    del nds, tr, ho, xn, xa

    for si in a.seeds:
        sd = E.BASE_SEED + 1000 * si + split_off
        mu, sig, first, _ = cem(lambda ds: sur.predict_proba(db._full_features(ds, anorm))[:, sai], sthr, sd)
        ds, sid, ids, rates = fresh(mu, sig, sd + 1)
        rules_passive(ds, sid, ids, f"zq_s{si}")
        for key in targets:
            r, mx = evaluate(ds, sid, ids, rates, key)
            rows.append(dict(split=a.split, seed=si, mode="zero_query", arm=key[0], target=key[1], **r))
            maxes[f"zq_s{si}__{key[0]}__{key[1]}"] = mx
        r0_done = False
        for key, T in targets.items():
            mu, sig, first, round0 = cem(T["fn"], T["thr"], sd)
            if not r0_done:
                rules_passive(*round0, f"r0_s{si}")
                for key2 in targets:
                    r, mx = evaluate(*round0, None, key2)
                    rows.append(dict(split=a.split, seed=si, mode="round0", arm=key2[0], target=key2[1], **r))
                    maxes[f"r0_s{si}__{key2[0]}__{key2[1]}"] = mx
                r0_done = True
            ds, sid, ids, rates = fresh(mu, sig, sd + 1)
            k = f"sc_s{si}__{key[0]}__{key[1]}"
            rules_passive(ds, sid, ids, k)
            r, mx = evaluate(ds, sid, ids, rates, key)
            rows.append(dict(split=a.split, seed=si, mode="score", arm=key[0], target=key[1], first_evasion_query=first, **r,
                             **{f"mu_{n}": float(v) for n, v in zip(("delay", "jitter", "hold", "hold_jitter"), E.params(mu))}))
            maxes[k] = mx
    if tmp.exists():
        shutil.rmtree(tmp)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("split", "seed", "mode", "arm", "target"), k))
    with open(out / "E4X_ROWS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out / "E4X_SESSION_MAX.npz", **maxes)
    R.atomic_json(out / "RECEIPT.json", dict(split=a.split, seeds=a.seeds, rows=len(rows), surrogate_threshold=sthr,
                                             rule_thresholds=rule_thr, rule_test_window_fpr=rule_test_fpr,
                                             script_sha256=R.sha(Path(__file__)), tool_cem_sha256=R.sha(CODE_ROOT / "r10/tool_cem.py"),
                                             seconds=round(time.monotonic() - t0, 1), finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, len(rows), round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
