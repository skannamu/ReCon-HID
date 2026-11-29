#!/usr/bin/env python3
"""D1 X2: QUACK-style timing synthesizers fitted to external SBU human typing.

Participants of the SBU schema-v2 conversion are split by seed into FIT (timing
distributions) and SOURCE (key sequences) halves; N10 data are never used.
Per keystroke, hold HT and press->press interval DD (ms; the convention of the
González corpus used by QUACK!, see d1/x1_gonzalez.py) are drawn i.i.d. from the pooled
FIT values restricted to their [p1, p99] range (pauses up to p99 kept, longer breaks
dropped; session 3 fix after the dev smoke showed SDs of 0.8 s / 3.2 s from outliers):
  uniform   U[p1, p99]
  gaussian  normal with the trimmed mean/SD, truncated to [p1, p99] by rejection
  histogram bootstrap from the trimmed pooled values (HT and DD independently)
  nshist    bootstrap from the trimmed values of the same within-session position
            quartile (non-stationary histogram)
Key sequence: a random contiguous 84-key segment of a SOURCE session (VK codes).
Timeline: p_0 = 1 s, p_{i+1} = p_i + DD_{i+1}, r_i = p_i + HT_i; repairs as X1.
Source session ids are written only to 0600 private files.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from d1.common import write_session  # noqa: E402
from d1.x1_gonzalez import MS  # noqa: E402
from transfer import runner as R  # noqa: E402

ROOT = Path("/home/js/external_keystroke_datasets/prosody_feature_v2")
GENS = ("uniform", "gaussian", "histogram", "nshist")
KEYS = 84


def load_sessions():
    rows = list(csv.DictReader(open(ROOT / "manifests/session_manifest.csv", encoding="utf-8-sig")))
    return rows


def read_state(path):
    import pandas as pd
    df = pd.read_csv(path, usecols=["keystroke_index", "vkey", "hold_time_s", "press_interval_s",
                                    "pairing_status", "participant_id"])
    return df


def tnorm(rng, mu, sd, lo, hi, n):
    out = np.empty(0)
    while len(out) < n:
        x = rng.normal(mu, sd, 4 * n)
        out = np.r_[out, x[(x >= lo) & (x <= hi)]]
    return out[:n]


def timeline(vks, hts, fts):
    rep = defaultdict(int)
    p = [1_000 * MS]
    for i in range(1, len(vks)):
        nxt = p[i - 1] + int(round(fts[i] * MS))
        if nxt <= p[i - 1]:
            nxt = p[i - 1] + MS
            rep["press_order"] += 1
        p.append(nxt)
    out = []
    for i in range(len(vks)):
        rel = p[i] + int(round(max(hts[i], 1.0) * MS))
        for j in range(i + 1, len(vks)):
            if p[j] >= rel:
                break
            if vks[j] == vks[i]:
                rel = p[j] - MS
                rep["same_key_overlap"] += 1
                break
        out.append((int(vks[i]), p[i], max(rel, p[i] + MS)))
    return out, dict(rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-gen", type=int, default=30)
    ap.add_argument("--max-fit-sessions", type=int, default=0, help="0 = all FIT sessions")
    ap.add_argument("--confirmatory", action="store_true")
    a = ap.parse_args()
    R.need(a.confirmatory or 2_500_000_000 <= a.seed < 2_600_000_000, "dev runs must use the dev seed band")
    R.need(not a.confirmatory or a.seed >= 3_000_000_000, "confirmatory seeds must be >= 3e9")
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    sess = load_sessions()
    pkey = "participant_id" if "participant_id" in sess[0] else next(k for k in sess[0] if "participant" in k)
    skey = next(k for k in sess[0] if k in ("session_dir", "session_path", "output_session_dir", "relative_session_dir")) \
        if any(k in sess[0] for k in ("session_dir", "session_path", "output_session_dir", "relative_session_dir")) else None
    parts = sorted({r[pkey] for r in sess})
    perm = rng.permutation(len(parts))
    fit_p = {parts[i] for i in perm[: len(parts) // 2]}

    def state_path(r):
        if r.get("state_csv"):
            sp = Path(r["state_csv"])
            return sp if sp.is_absolute() else ROOT / sp
        if skey:
            p = Path(r[skey])
            p = p if p.is_absolute() else ROOT / p
            return p / "state/state.csv" if p.is_dir() else p
        return ROOT / "sessions" / r["subset"] / r["session_id"] / "state/state.csv"

    fit_rows = [r for r in sess if r[pkey] in fit_p]
    src_rows = [r for r in sess if r[pkey] not in fit_p]
    if a.max_fit_sessions:
        fit_rows = [fit_rows[i] for i in sorted(rng.choice(len(fit_rows), a.max_fit_sessions, replace=False))]
    ht, ft, q = [], [], []
    for r in fit_rows:
        sp = state_path(r)
        if not sp.is_file():
            continue
        df = read_state(sp)
        df = df[df["pairing_status"].astype(str).str.lower().isin(["paired", "ok", "complete", "completed"])] \
            if df["pairing_status"].astype(str).str.lower().isin(["paired", "ok", "complete", "completed"]).any() else df
        n = len(df)
        if n < 2:
            continue
        ht.append(df["hold_time_s"].to_numpy(float) * 1000)
        ft.append(df["press_interval_s"].to_numpy(float) * 1000)
        q.append(np.minimum((np.arange(n) * 4) // n, 3))
    HT, FT, Q = np.concatenate(ht), np.concatenate(ft), np.concatenate(q)
    ok = np.isfinite(HT) & np.isfinite(FT) & (HT > 0)
    HT, FT, Q = HT[ok], FT[ok], Q[ok]
    raw = dict(n=int(len(HT)), ht_mean_sd=[float(HT.mean()), float(HT.std())], dd_mean_sd=[float(FT.mean()), float(FT.std())],
               dd_negative_share=float(np.mean(FT < 0)))
    hlo, hhi = np.percentile(HT, [1, 99])
    flo, fhi = np.percentile(FT, [1, 99])
    HT, HQ = HT[(HT >= hlo) & (HT <= hhi)], Q[(HT >= hlo) & (HT <= hhi)]
    FT, FQ = FT[(FT >= flo) & (FT <= fhi)], Q[(FT >= flo) & (FT <= fhi)]
    fit = dict(untrimmed=raw, n_keystrokes=int(len(HT)), n_sessions=len(ht), ht_p1_p99=[float(hlo), float(hhi)],
               ft_p1_p99=[float(flo), float(fhi)],
               ht_mean_sd=[float(HT.mean()), float(HT.std())], ft_mean_sd=[float(FT.mean()), float(FT.std())],
               ht_median=float(np.median(HT)), ft_median=float(np.median(FT)), ft_negative_share=float(np.mean(FT < 0)),
               ft_definition="press_interval (press->press, DD)", trim="[p1, p99] per variable")
    # key-sequence sources
    src_sessions = []
    for r in src_rows:
        sp = state_path(r)
        if sp.is_file():
            src_sessions.append(sp)
    recs, private = [], []
    for g in GENS:
        k = 0
        while k < a.per_gen:
            sp = src_sessions[int(rng.integers(len(src_sessions)))]
            df = read_state(sp)
            vk = df["vkey"].to_numpy(int)
            if len(vk) < KEYS:
                continue
            st = int(rng.integers(0, len(vk) - KEYS + 1))
            vks = vk[st: st + KEYS]
            if g == "uniform":
                hts = rng.uniform(*fit["ht_p1_p99"], KEYS)
                fts = rng.uniform(*fit["ft_p1_p99"], KEYS)
            elif g == "gaussian":
                hts = tnorm(rng, *fit["ht_mean_sd"], *fit["ht_p1_p99"], KEYS)
                fts = tnorm(rng, *fit["ft_mean_sd"], *fit["ft_p1_p99"], KEYS)
            elif g == "histogram":
                hts = HT[rng.integers(0, len(HT), KEYS)]
                fts = FT[rng.integers(0, len(FT), KEYS)]
            else:
                pos = np.minimum((np.arange(KEYS) * 4) // KEYS, 3)
                hts = np.array([HT[HQ == b][rng.integers(0, int((HQ == b).sum()))] for b in pos])
                fts = np.array([FT[FQ == b][rng.integers(0, int((FQ == b).sum()))] for b in pos])
            strokes, rep = timeline(vks, hts, fts)
            sid = f"x2_{g}_{k:03d}"
            recs.append(write_session(out, sid, strokes, scenario=f"x2_{g}", input_source="conf_x2_quack_sbu",
                                      metadata=dict(set="X2", generator=g, seed=a.seed, keys=KEYS, repairs=rep)))
            private.append(dict(session_id=sid, source_state=str(sp), start=st))
            k += 1
    with (out / "X2_MANIFEST.jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    pp = out / "X2_PRIVATE_SOURCES.jsonl"
    pp.write_text("".join(json.dumps(x) + "\n" for x in private))
    os.chmod(pp, 0o600)
    summ = dict(set="X2", seed=a.seed, confirmatory=a.confirmatory, sessions=len(recs),
                windows=sum(r["window_count"] for r in recs), fit=fit, fit_participants=len(fit_p),
                source_participants=len(parts) - len(fit_p), script_sha256=R.sha(Path(__file__)))
    (out / "X2_SUMMARY.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summ.items() if k != "fit"}), json.dumps(fit))


if __name__ == "__main__":
    main()
