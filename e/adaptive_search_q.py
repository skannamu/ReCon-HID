#!/usr/bin/env python3
"""Phase E: query-based adaptive attacker against the finished (frozen) B_MAIN detectors.

Implements the pre-specified journal-extension attack 'recon_adaptive' (11-01 protocol
journal_extension_protocol_v1_n10.json, never run before) with the vendored
src.journal_extension.adaptive_attack_search.run_iterative_attack_search, unchanged:
5 rounds x 24 candidate sessions (Q = 120 session queries), 8 parents, mutation 0.18,
parent priority (higher session bypass, lower mean score, lower min score), then 24 fresh
sessions from the final parents (new seed, mutation 0). Its matched defender-blind control
'random_parent_search' (same budget, random parents) is target independent and is run once
per split and scored by every detector.

Target = each B_MAIN model with its Calibration 1% threshold (M0). Oracles:
  score    : the detector's attack probability (pre-specified)
  decision : only the binary decision (score replaced by the 0/1 decision)
--rounds 25 gives Q = 600 (all other settings unchanged).
Outputs per (method, bank, target): round summaries, final parents, fresh-session scores and
metrics; the generated session files are deleted after scoring to bound disk use.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

EXT_PROTOCOL = Path("/data/reconhid_js/paper_final/04_configs/journal_extension_protocol_v1_n10.json")
EXT_PROTOCOL_SHA = None  # checked against E protocol at run time
B_MAIN = R.V2_OUT_ROOT / "B_MAIN"
ARM = {"rq2__random_iterative": "RR", "ablation__guided_window_random_parent": "GR",
       "ablation__random_window_guided_parent": "RG", "rq2__recon_hid": "GG", "rq2__static_mixed": "SMIX",
       "stage2__cge": "STAT2448", "spec__STAT960": "STAT960", "spec__H_GG": "H_GG", "spec__H_RR": "H_RR",
       "spec__H_RG": "H_RG", "spec__H_GR": "H_GR", "spec__H_SMIX": "H_SMIX"}
TARGETS = ["random_forest", "xgboost", "mlp"]
SEED = 20261107


def load_sessions(manifest_path):
    """-> list of (candidate_id, family, window_path, raw_path, policy)"""
    out = []
    for line in Path(manifest_path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out.append(r)
    return out


def session_rate(raw_path):
    with open(raw_path) as f:
        t = [int(r["timestamp_ns"]) for r in csv.DictReader(f) if r["action"] == "down"]
    t = np.sort(np.array(t))
    return float((len(t) - 1) / ((t[-1] - t[0]) / 1e9)) if len(t) > 1 and t[-1] > t[0] else float("nan")


def score_sessions(entries, featurize, model, ai):
    from src.data_v2 import FeatureV2WindowDataset
    ds, _ = FeatureV2WindowDataset.from_paths([e["window_path"] for e in entries])
    sid = np.array([s.session_id for s in ds])
    sc = model.predict_proba(featurize(ds))[:, ai]
    return sid, sc


def session_metrics(entries, sid, sc, thr, rates):
    det = sc > thr
    by = {e["session_id"]: i for i, e in enumerate(entries)}
    any_det = np.zeros(len(entries), bool)
    frac_undet = np.zeros(len(entries))
    for i, e in enumerate(entries):
        m = sid == e["session_id"]
        any_det[i] = det[m].any()
        frac_undet[i] = 1.0 - det[m].mean()
    ev = ~any_det
    r = np.array([rates[e["session_id"]] for e in entries])
    return dict(window_tpr=float(det.mean()), session_detect_any=float(any_det.mean()),
                session_full_evasion=float(ev.mean()), session_majority_evasion=float(np.mean(frac_undet >= 0.5)),
                mean_score=float(sc.mean()), keys_per_s_median=float(np.nanmedian(r)),
                keys_per_s_max_evading=float(np.nanmax(r[ev])) if ev.any() else float("nan"),
                keys_per_s_max_majority_evading=float(np.nanmax(r[frac_undet >= 0.5])) if (frac_undet >= 0.5).any()
                else float("nan"))


def first_evasion(rounds_entries, featurize, model, ai, thr):
    q = 0
    for entries in rounds_entries:
        sid, sc = score_sessions(entries, featurize, model, ai)
        for e in entries:
            q += 1
            if not (sc[sid == e["session_id"]] > thr).any():
                return q
    return None


def main():
    import joblib
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.journal_extension import detector_baselines as db
    import hashlib
    import inspect
    import src.journal_extension.adaptive_attack_search as AAS
    patched_sha = None
    if "--rounds" in sys.argv and sys.argv[sys.argv.index("--rounds") + 1] != "5":
        # E protocol amendment V1.1 (2026-11-30): the vendored function hard-codes rounds == 5;
        # Q600 uses a verbatim copy of it with only that guard relaxed to {5, 25}.
        src_text = inspect.getsource(AAS.run_iterative_attack_search)
        R.need(src_text.count("if rounds != 5:") == 1, "guard not found exactly once")
        patched = src_text.replace("if rounds != 5:", "if rounds not in (5, 25):")
        exec(compile(patched, "<run_iterative_attack_search, rounds guard relaxed>", "exec"), AAS.__dict__)
        patched_sha = hashlib.sha256(patched.encode()).hexdigest()
    run_iterative_attack_search = AAS.run_iterative_attack_search
    from src.journal_extension.matrix_detector_adapter import DecisionResult, ThresholdDetectorAdapter
    from transfer.normal_rules import apply_rule

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--oracle", choices=("score", "decision"), default="score")
    ap.add_argument("--banks", nargs="+", default=list(ARM))
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--keep-generation", action="store_true")
    a = ap.parse_args()
    t0 = time.monotonic()
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    R.need(not (out / "DONE").exists(), "split already done")
    out.mkdir(parents=True, exist_ok=True)
    proto = json.loads(EXT_PROTOCOL.read_text())
    proto = copy.deepcopy(proto)
    for m in ("recon_adaptive", "random_parent_search"):
        c = proto["attack_baselines"][m]
        R.need(c["search_rounds"] == 5 and c["candidate_sessions_per_round"] == 24, "unexpected frozen config")
        c["search_rounds"] = a.rounds
        c["total_generated_search_sessions"] = a.rounds * 24

    info = R.split_inputs(a.split)
    train_raw, cal, test = _load_frozen_normal_splits(
        dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"], parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    norm = db._fit_normalizer(train)
    featurize = lambda ds: db._full_features(ds, norm)  # noqa: E731

    models = {}
    for b in a.banks:
        for t in a.targets:
            cdir = B_MAIN / a.split / b / t / f"seed{SEED}"
            m = joblib.load(cdir / "model.joblib")
            if t == "random_forest":
                m.n_jobs = 1
            sv = np.load(cdir / "scores.npz")
            thr = float(dict(zip([round(float(x), 4) for x in sv["target_fprs"]], sv["thresholds"]))[0.01])
            models[(b, t)] = (m, list(m.classes_).index(1), thr)

    rows = []

    def finish(method, b, t, res, search_dir, rounds_entries):
        m, ai, thr = models[(b, t)]
        fresh = load_sessions(res["fresh_manifest_path"])
        rates = {e["session_id"]: session_rate(e["raw_path"]) for e in fresh}
        sid, sc = score_sessions(fresh, featurize, m, ai)
        row = dict(split=a.split, method=method, oracle=a.oracle if method == "recon_adaptive" else "none",
                   rounds=a.rounds, queries=a.rounds * 24 if method == "recon_adaptive" else 0,
                   bank=b, arm=ARM[b], target=t, threshold=thr, **session_metrics(fresh, sid, sc, thr, rates))
        row["first_evasion_query"] = first_evasion(rounds_entries, featurize, m, ai, thr)
        fams = [e["family"] for e in fresh]
        row["fresh_family_counts"] = json.dumps({f: fams.count(f) for f in sorted(set(fams))})
        np.savez_compressed(search_dir / f"fresh_scores__{b}__{t}.npz", session=sid, score=sc)
        rows.append(row)

    def gen_entries(search_dir, rounds):
        return [load_sessions(next((search_dir / f"round_{i:02d}" / "generation").rglob("*manifest*.jsonl")))
                for i in range(rounds)]

    # defender-blind control: once per split, scored by every target
    rdir = out / "random_parent_search"
    res = run_iterative_attack_search(protocol=proto, split_id=a.split, output_dir=rdir,
                                      method="random_parent_search", adapter=None)
    rounds_entries = gen_entries(rdir, a.rounds)
    for (b, t) in models:
        finish("random_parent_search", b, t, res, rdir, rounds_entries)
    if not a.keep_generation:
        cleanup(rdir, a.rounds)

    for (b, t), (m, ai, thr) in models.items():
        if a.oracle == "score":
            adapter = ThresholdDetectorAdapter(name=f"{ARM[b]}_{t}", threshold=thr,
                                               scorer=lambda ds, m=m, ai=ai: m.predict_proba(featurize(ds))[:, ai])
        else:
            class DecisionOnly(ThresholdDetectorAdapter):
                def score_dataset(self, ds):
                    r = super().score_dataset(ds)
                    return DecisionResult(decision_score=r.predicted_attack.astype(np.float64),
                                          predicted_attack=r.predicted_attack)
            adapter = DecisionOnly(name=f"{ARM[b]}_{t}_decision", threshold=thr,
                                   scorer=lambda ds, m=m, ai=ai: m.predict_proba(featurize(ds))[:, ai])
        sdir = out / "recon_adaptive" / b / t
        res = run_iterative_attack_search(protocol=proto, split_id=a.split, output_dir=sdir,
                                          method="recon_adaptive", adapter=adapter)
        finish("recon_adaptive", b, t, res, sdir, gen_entries(sdir, a.rounds))
        if not a.keep_generation:
            cleanup(sdir, a.rounds)

    with open(out / "E_ROWS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    R.atomic_json(out / "RECEIPT.json", dict(split=a.split, rounds=a.rounds, oracle=a.oracle, rows=len(rows),
                                             ext_protocol_sha256=R.sha(EXT_PROTOCOL), script_sha256=R.sha(Path(__file__)),
                                             patched_search_sha256=patched_sha,
                                             seconds=round(time.monotonic() - t0, 1), finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, len(rows), round(time.monotonic() - t0, 1), flush=True)


def cleanup(search_dir: Path, rounds: int):
    """Delete generated session files (raw/state/window) created by this search; keep summaries."""
    for i in range(rounds):
        g = search_dir / f"round_{i:02d}" / "generation"
        if g.is_dir():
            shutil.rmtree(g)
    g = search_dir / "fresh_generation"
    if g.is_dir():
        for p in g.rglob("*_manifest*.jsonl"):
            shutil.copy(p, search_dir / ("fresh_" + p.name))
        shutil.rmtree(g)


if __name__ == "__main__":
    main()
