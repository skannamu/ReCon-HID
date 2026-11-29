#!/usr/bin/env python3
"""D2 inputs (no scoring here): external SBU normal-user windows and the N10 1 ms
quantisation control, both through the unchanged N10 feature pipeline.

SBU (rule fixed before any scoring, session 3, 2026-11-30):
  * unit = SBU participant (1,058 included in the schema-v2 conversion), pooled over subsets;
  * per session: raw.csv -> FeatureExtractorV2.extract_states -> WindowBuilder (50 keys,
    stride 1) -> keep windows whose within-session position is a multiple of 5 (stride 5,
    as the N10 normal training subsample);
  * per participant: if more than --cap (100) windows remain, keep a uniform random subset
    drawn with numpy default_rng([seed, participant ordinal]); participants without windows
    are listed as excluded;
  * participant ids are replaced by ext_0001... (sorted source id order); the mapping is
    written only to a 0600 private file.
N10 q1ms control: every N10 normal session's raw timestamps floored to whole ms, then the
same pipeline (stride 1, all windows) under a 0700 private directory. The unquantised
rebuild is checked against the frozen window.csv first (numerically identical within 1e-9;
byte identity is not expected because of float summation order).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

SBU = Path("/home/js/external_keystroke_datasets/prosody_feature_v2")
N10 = Path("/data/reconhid_js/paper_final/01_dataset/normal_n10_clean")
MS = 1_000_000


def read_events(raw_csv: Path, quantise_ms: bool = False):
    from src.features.models import RawKeyEvent
    ev = []
    with open(raw_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ts = int(r["timestamp_ns"])
            if quantise_ms:
                ts = (ts // MS) * MS
            ev.append(RawKeyEvent(session_id=r["session_id"], raw_event_index=int(r["raw_event_index"]),
                                  timestamp_ns=ts, device_id_session_local=r["device_id_session_local"],
                                  make_code=int(r["make_code"]), extended_flag=int(r["extended_flag"]),
                                  vkey=int(r["vkey"]), message=int(r["message"]), action=r["action"]))
    return tuple(ev)


def build_windows(events, participant_id, scenario, input_source, label):
    from src.features.extractor import FeatureExtractorV2
    from src.features.validators import validate_windows
    from src.features.window_builder import WindowBuilder
    res = FeatureExtractorV2().extract_states(events, participant_id=participant_id, scenario=scenario,
                                              input_source=input_source, label=label)
    win = WindowBuilder().build(res.states)
    rep = validate_windows(win)
    if not rep.ok:
        raise ValueError(f"window validation failed: {rep.issues[:3]}")
    return win


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- SBU
def _sbu_participant(job):
    from src.features.window_builder import write_windows_csv
    anon, ordinal, sessions, seed, cap, stride, out = job
    pool = []
    n_all = 0
    for subset, raw_rel in sessions:
        raw = Path(raw_rel)
        raw = raw if raw.is_absolute() else SBU / raw
        win = build_windows(read_events(raw), anon, subset, "external_prosody_browser_js", "normal")
        n_all += len(win)
        pool.extend(w for i, w in enumerate(win) if i % stride == 0)
    rec = dict(participant=anon, sessions=len(sessions), windows_stride1=n_all, windows_stride=len(pool))
    if not pool:
        rec.update(selected=0, excluded=True)
        return rec
    if len(pool) > cap:
        rng = np.random.default_rng([seed, ordinal])
        keep = np.sort(rng.choice(len(pool), cap, replace=False))
        pool = [pool[i] for i in keep]
    path = Path(out) / "sbu" / anon / "window.csv"
    write_windows_csv(pool, path)
    rec.update(selected=len(pool), excluded=False, window_path=str(path), window_sha256=sha256_file(path))
    return rec


def run_sbu(a, out):
    rows = list(csv.DictReader(open(SBU / "manifests/session_manifest.csv", encoding="utf-8-sig")))
    by = defaultdict(list)
    for r in rows:
        by[r["participant_id"]].append((r["subset"], r["raw_csv"]))
    src_ids = sorted(by)
    R.need(len(src_ids) == 1058, f"expected 1058 SBU participants, got {len(src_ids)}")
    anon = {pid: f"ext_{i + 1:04d}" for i, pid in enumerate(src_ids)}
    priv = out / "private"
    priv.mkdir(mode=0o700, parents=True, exist_ok=True)
    mp = priv / "SBU_ID_MAP.json"
    mp.write_text(json.dumps(anon) + "\n")
    os.chmod(mp, 0o600)
    jobs = [(anon[pid], i, sorted(by[pid]), a.seed, a.cap, a.stride, str(out)) for i, pid in enumerate(src_ids)]
    if a.limit:
        jobs = jobs[: a.limit]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(_sbu_participant, jobs, chunksize=4))
    with (out / "SBU_MANIFEST.jsonl").open("w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    sel = [r["selected"] for r in recs]
    return dict(participants=len(recs), excluded=sum(r["excluded"] for r in recs), windows=int(sum(sel)),
                per_participant_min_median_max=[int(min(sel)), float(np.median(sel)), int(max(sel))],
                capped=sum(r["windows_stride"] > a.cap for r in recs))


# ---------------------------------------------------------------- N10 q1ms
def _n10_session(job):
    from src.features.window_builder import write_windows_csv
    sdir, out = job
    sdir = Path(sdir)
    orig = sdir / "window/window.csv"
    with open(orig, encoding="utf-8") as f:
        first = next(csv.DictReader(f))
    meta = dict(participant_id=first["participant_id"], scenario=first["scenario"],
                input_source=first["input_source"], label=first["label"])
    # equivalence check: unquantised rebuild must reproduce the frozen windows
    tmp = Path(out) / "private_n10_q1ms" / "_check" / sdir.parent.name / sdir.name / "window.csv"
    write_windows_csv(build_windows(read_events(sdir / "raw/raw.csv"), **meta), tmp)
    same_bytes = sha256_file(tmp) == sha256_file(orig)
    import pandas as pd
    a, b = pd.read_csv(orig), pd.read_csv(tmp)
    maxdiff = 0.0
    same = list(a.columns) == list(b.columns) and len(a) == len(b)
    if same:
        for c in a.columns:
            if a[c].dtype.kind in "fi" and b[c].dtype.kind in "fi":
                maxdiff = max(maxdiff, float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))))
            elif not (a[c].astype(str) == b[c].astype(str)).all():
                same = False
    same = bool(same and maxdiff <= 1e-9)
    tmp.unlink()
    q = build_windows(read_events(sdir / "raw/raw.csv", quantise_ms=True), **meta)
    dst = Path(out) / "private_n10_q1ms" / sdir.parent.name / sdir.name / "window.csv"
    write_windows_csv(q, dst)
    n_orig = sum(1 for _ in open(orig)) - 1
    return dict(participant=sdir.parent.name, session_dir=sdir.name, rebuild_identical=same, rebuild_bytes_identical=same_bytes,
                rebuild_max_abs_diff=maxdiff,
                windows_original=n_orig, windows_q1ms=len(q), q1ms_path=str(dst), q1ms_sha256=sha256_file(dst))


def run_n10(a, out):
    priv = out / "private_n10_q1ms"
    priv.mkdir(mode=0o700, parents=True, exist_ok=True)
    sess = sorted(p.parent.parent for p in N10.glob("p*/*/raw/raw.csv"))
    R.need(len(sess) == 74, f"expected 74 N10 sessions, got {len(sess)}")
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(_n10_session, [(str(s), str(out)) for s in sess]))
    p = priv / "N10_Q1MS_MANIFEST.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    os.chmod(p, 0o600)
    return dict(sessions=len(recs), rebuild_identical=sum(r["rebuild_identical"] for r in recs),
                rebuild_max_abs_diff=max(r["rebuild_max_abs_diff"] for r in recs),
                windows_original=sum(r["windows_original"] for r in recs),
                windows_q1ms=sum(r["windows_q1ms"] for r in recs),
                sessions_with_window_count_change=sum(r["windows_original"] != r["windows_q1ms"] for r in recs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", choices=("sbu", "n10", "both"), default="both")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--cap", type=int, default=100)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N participants only")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    out.mkdir(parents=True, exist_ok=True)
    summ = dict(seed=a.seed, cap=a.cap, stride=a.stride, script_sha256=R.sha(Path(__file__)),
                rule="see module docstring; fixed before any D2 scoring")
    if a.part in ("sbu", "both"):
        summ["sbu"] = run_sbu(a, out)
    if a.part in ("n10", "both"):
        summ["n10_q1ms"] = run_n10(a, out)
    (out / "D2_INPUTS_SUMMARY.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
