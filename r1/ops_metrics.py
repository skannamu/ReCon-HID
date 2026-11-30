#!/usr/bin/env python3
"""R1 operational metrics for ReCon-HID detectors (JISA v2, step R1).

Frozen definitions: jisa_v2_code/protocols/R0_DESIGN_V1.json -> "r1_definitions".
Operationalisations of under-specified points: R1_OPS/DEVIATIONS.md (written first).

Library part (reusable; no paths): window tables built from per-window
(session, order, start_k, end_k) arrays plus per-session state timestamps,
k-of-n alarm rules, alarm events with a 50-keystroke refractory, normal-side
metrics (window FPR, false alarms per hour) and attack-side metrics (session
detection share, keystrokes / seconds to detect), and the ENR enrolment split.

Driver part: all splits x banks x targets of a B_MAIN-like score root
(<root>/<split>/private/window_index.npz, <root>/<split>/<bank>/<target>/seed<seed>/scores.npz),
the A_final attack sessions of each split, and one confirmatory-set score root
(D3_CONF-like: <conf_root>/<split>/private/index.npz + per-bank score npz) whose window
order is reconstructed from its manifest exactly as d3/score_conf.py builds it.
New banks are discovered from the score root; a new evaluation set (A_conf2) is a
different --conf-root/--conf-manifest/--conf-sets. Nothing is printed per session.

Run (CPU):  source jisa_v2_code/run_env.sh; $JV2_PY ops_metrics.py --out <dir> [--workers 45]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CODE_ROOT = Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code")
V2_OUT = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
NORMAL_ROOT = Path("/data/reconhid_js/paper_final/01_dataset/normal_n10_clean")

REFRACTORY = 50                       # keystrokes (= one window length)
RULES = {"any": (1, 1), "k2of3": (2, 3), "k3of5": (3, 5)}
TFPRS = (0.01, 0.03, 0.05)
ENR_SESSION_MIN = 6                   # >= 6 sessions: first third of sessions enrol
ENR_KEY_FRACTION = 0.30               # 4 sessions: first 30% of keystrokes of each session enrol
ENR_GAP = 50                          # test windows start >= 50 keystrokes after the boundary
ARM = {"rq2__random_iterative": "RR", "ablation__guided_window_random_parent": "GR",
       "ablation__random_window_guided_parent": "RG", "rq2__recon_hid": "GG", "rq2__static_mixed": "SMIX",
       "stage2__cge": "STAT2448", "spec__STAT960": "STAT960", "spec__H_GG": "H_GG", "spec__H_RR": "H_RR",
       "spec__H_RG": "H_RG", "spec__H_GR": "H_GR", "spec__H_SMIX": "H_SMIX"}


class R1Error(RuntimeError):
    pass


def need(cond, msg):
    if not cond:
        raise R1Error("R1_GATE_FAIL: " + str(msg))


# ---------------------------------------------------------------------------
# state.csv timestamps
# ---------------------------------------------------------------------------
_STATE_CACHE: dict = {}


def load_state(path) -> dict:
    """Keystroke timestamps of one session (only index/press/release columns are read)."""
    path = str(path)
    if path in _STATE_CACHE:
        return _STATE_CACHE[path]
    import pandas as pd
    df = pd.read_csv(path, usecols=["keystroke_index", "press_timestamp_ns", "release_timestamp_ns"])
    k = df["keystroke_index"].to_numpy()
    need(len(k) > 0 and np.issubdtype(k.dtype, np.integer), "state index invalid")
    need(np.array_equal(k, np.arange(k[0], k[0] + len(k))), "state keystroke_index not consecutive")
    press = df["press_timestamp_ns"].to_numpy()
    rel = df["release_timestamp_ns"].to_numpy()
    need(np.issubdtype(press.dtype, np.integer) and np.issubdtype(rel.dtype, np.integer), "state timestamps not integer")
    need(bool((np.diff(press) >= 0).all()), "press timestamps not monotone")
    st = dict(k0=int(k[0]), n_keys=int(len(k)), press=press.astype(np.int64),
              press_min=int(press.min()), release_max=int(rel.max()))
    _STATE_CACHE[path] = st
    return st


# ---------------------------------------------------------------------------
# window tables
# ---------------------------------------------------------------------------
@dataclass
class WindowTable:
    order: np.ndarray    # sorted position -> index into the original score array
    group: np.ndarray    # session group id of each sorted window (contiguous blocks)
    gstart: np.ndarray   # offset of each group in the sorted arrays
    end_k: np.ndarray
    start_k: np.ndarray
    t_end: np.ndarray    # seconds from press(k0) to press(end_k)
    k0: np.ndarray       # per group: first keystroke index of the session
    hours: np.ndarray    # per group: typing hours of the covered span
    session: np.ndarray  # per group: session id (private, never printed)
    n_keys: np.ndarray = None    # per group: keystrokes in the session's state.csv
    dur_sec: np.ndarray = None   # per group: last press - first press (seconds)

    @property
    def n_groups(self):
        return len(self.gstart)


def build_table(session, window_id, start_k, end_k, state_path_of, idx=None) -> WindowTable:
    """session/window_id/start_k/end_k: per-window arrays aligned with a score array.
    state_path_of(session_id) -> path of that session's state/state.csv.
    idx: optional subset (indices into the score array) to keep.
    Hours per group: max release - press_min if the subset contains the session's first
    window (start_k == k0 + 1), else max release - press(first kept start_k)."""
    idx = np.arange(len(session)) if idx is None else np.asarray(idx)
    s = np.asarray(session)[idx]
    uniq, inv = np.unique(s, return_inverse=True)
    o = np.lexsort((np.asarray(window_id)[idx], inv))
    order = idx[o]
    group = inv[o]
    gstart = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    need(len(gstart) == len(uniq), "sessions not contiguous after sort")
    ek = np.asarray(end_k)[order].astype(np.int64)
    sk = np.asarray(start_k)[order].astype(np.int64)
    need(bool((np.diff(sk)[np.diff(group) == 0] >= 1).all()), "window order not increasing in start_k")
    t_end = np.empty(len(order))
    k0 = np.empty(len(uniq), np.int64)
    hours = np.empty(len(uniq))
    nk = np.empty(len(uniq), np.int64)
    dur = np.empty(len(uniq))
    sess = uniq[group[gstart]]
    bounds = np.r_[gstart, len(order)]
    for g in range(len(uniq)):
        st = load_state(state_path_of(sess[g]))
        a, b = bounds[g], bounds[g + 1]
        need(ek[a:b].max() - st["k0"] < st["n_keys"] and sk[a:b].min() > st["k0"] - 1, "window outside state")
        t_end[a:b] = (st["press"][ek[a:b] - st["k0"]] - st["press"][0]) / 1e9
        k0[g] = st["k0"]
        first_sk = int(sk[a:b].min())
        start_ns = st["press_min"] if first_sk <= st["k0"] + 1 else int(st["press"][first_sk - st["k0"]])
        hours[g] = (st["release_max"] - start_ns) / 3.6e12
        nk[g] = st["n_keys"]
        dur[g] = (st["press"][-1] - st["press"][0]) / 1e9
    return WindowTable(order=order, group=group, gstart=gstart, end_k=ek, start_k=sk, t_end=t_end, k0=k0,
                       hours=hours, session=sess, n_keys=nk, dur_sec=dur)


# ---------------------------------------------------------------------------
# alarm rules, events, metrics
# ---------------------------------------------------------------------------
def rule_alarm(flags: np.ndarray, wt: WindowTable, k: int, n: int) -> np.ndarray:
    """Window j alarms if >= k of the last n windows (same session, j included) are over threshold."""
    if n == 1:
        return flags.copy()
    cs = np.concatenate(([0], np.cumsum(flags.astype(np.int64))))
    j = np.arange(len(flags))
    lo = np.maximum(j - n + 1, wt.gstart[wt.group])
    return (cs[j + 1] - cs[lo]) >= k


def alarm_events(alarm: np.ndarray, wt: WindowTable, refractory: int = REFRACTORY):
    """Per group: number of alarm events and the sorted index of the first alarming window (-1 if none).
    A rule-true window starts a new event iff it is the first in its session or the rule was false on
    >= refractory consecutive keystrokes before it (end_k gap - 1 >= refractory)."""
    G = wt.n_groups
    t = np.flatnonzero(alarm)
    first = np.full(G, -1, np.int64)
    if len(t) == 0:
        return np.zeros(G, np.int64), first
    g = wt.group[t]
    same = g[1:] == g[:-1]
    new = np.ones(len(t), bool)
    new[1:] = ~same | ((wt.end_k[t[1:]] - wt.end_k[t[:-1]] - 1) >= refractory)
    ev = np.bincount(g[new], minlength=G).astype(np.int64)
    fpos = np.flatnonzero(np.r_[True, ~same])
    first[g[fpos]] = t[fpos]
    return ev, first


def normal_metrics(scores_sorted, wt: WindowTable, thr: float, k: int, n: int) -> dict:
    flags = scores_sorted > thr
    al = rule_alarm(flags, wt, k, n)
    ev, _ = alarm_events(al, wt)
    hrs = float(wt.hours.sum())
    return dict(windows=int(len(flags)), sessions=int(wt.n_groups), hours=hrs, window_fpr=float(flags.mean()),
                rule_window_rate=float(al.mean()), events=int(ev.sum()), fa_per_hour=float(ev.sum() / hrs),
                session_alarm_share=float((ev > 0).mean()))


def attack_metrics(scores_sorted, wt: WindowTable, thr: float, k: int, n: int) -> dict:
    flags = scores_sorted > thr
    al = rule_alarm(flags, wt, k, n)
    ev, first = alarm_events(al, wt)
    det = first >= 0
    return dict(sessions=int(wt.n_groups), detected=int(det.sum()), session_det=float(det.mean()),
                window_tpr=float(flags.mean()), rule_window_rate=float(al.mean()),
                events_per_session=float(ev.mean()),
                delay_keys=(wt.end_k[first[det]] - wt.k0[det]).astype(np.float64),
                delay_sec=wt.t_end[first[det]])


def wquantile(values, weights, q):
    """Weighted quantile, inverted-CDF (smallest value whose cumulative weight share >= q)."""
    if len(values) == 0:
        return float("nan")
    o = np.argsort(values, kind="mergesort")
    v, w = np.asarray(values)[o], np.asarray(weights)[o]
    c = np.cumsum(w) / w.sum()
    return float(v[np.searchsorted(c, q - 1e-12)])


def delay_summary(d: np.ndarray) -> dict:
    if len(d) == 0:
        return dict(median=float("nan"), p90=float("nan"))
    return dict(median=float(np.median(d)), p90=float(np.percentile(d, 90)))


# ---------------------------------------------------------------------------
# ENR enrolment split
# ---------------------------------------------------------------------------
def enrollment_split(session, start_k, end_k, chrono_key, n_keys_of, k0_of):
    """Frozen rule (R0_DESIGN_V1 r1_definitions.enrollment; DEVIATIONS.md B6).
    Returns (enrol_mask, test_mask, info). chrono_key(sid) orders sessions chronologically."""
    session = np.asarray(session)
    start_k, end_k = np.asarray(start_k), np.asarray(end_k)
    uniq = sorted(np.unique(session).tolist(), key=chrono_key)
    n = len(uniq)
    enrol = np.zeros(len(session), bool)
    test = np.zeros(len(session), bool)
    if n >= ENR_SESSION_MIN:
        ne = int(math.floor(n / 3 + 0.5))
        es = uniq[:ne]
        enrol = np.isin(session, es)
        test = ~enrol
        info = dict(mode="sessions", n_sessions=n, n_enrol_sessions=ne, enrol_sessions=es, test_sessions=uniq[ne:])
    else:
        need(n == 4, f"enrolment rule undefined for {n} sessions")
        bnd = {}
        for s in uniq:
            N, k0 = n_keys_of(s), k0_of(s)
            B = int(math.floor(ENR_KEY_FRACTION * N + 0.5))
            m = session == s
            enrol |= m & (end_k <= k0 + B - 1)
            test |= m & (start_k >= k0 + B + ENR_GAP)
            bnd[s] = B
        info = dict(mode="keystrokes", n_sessions=n, boundaries=bnd, enrol_sessions=uniq, test_sessions=uniq)
    need(not (enrol & test).any() and enrol.any() and test.any(), "enrolment split empty/overlapping")
    return enrol, test, info


def enr_threshold(enrol_scores, f):
    return float(np.quantile(np.asarray(enrol_scores, np.float64), 1.0 - f, method="higher"))


# ---------------------------------------------------------------------------
# selftest of the event / delay logic on synthetic sessions
# ---------------------------------------------------------------------------
def _selftest_strict():
    # explicit expectations
    for sid, nk in (("S_a", 400), ("S_b", 120)):
        press = np.arange(nk, dtype=np.int64) * 100_000_000
        _STATE_CACHE["/selftest/" + sid] = dict(k0=0, n_keys=nk, press=press, press_min=0,
                                                 release_max=int(press[-1] + 50_000_000))
    rows = [(sid, s0 - 1, s0, s0 + 49) for sid, nk in (("S_a", 400), ("S_b", 120)) for s0 in range(1, nk - 49)]
    ses, wid, sk, ek = (np.array(c) for c in zip(*rows))
    perm = np.random.default_rng(0).permutation(len(ses))
    wt = build_table(ses[perm], wid[perm], sk[perm], ek[perm], lambda s: "/selftest/" + s)
    hot = {("S_a", e) for e in (60, 61, 100, 200, 251)} | {("S_b", 70), ("S_b", 72)}
    sc = np.array([1.0 if (s, e) in hot else 0.0 for s, e in zip(ses, ek)])[perm][wt.order]
    ga = list(wt.session).index("S_a")
    gb = 1 - ga
    ev, first = alarm_events(rule_alarm(sc > 0.5, wt, 1, 1), wt)
    # a: 60 starts, 61 cont (gap 0), 100 (gap 38 <50) cont, 200 (gap 99) new, 251 (gap 50) new -> 3
    # b: 70 starts, 72 (gap 1) cont -> 1
    need(ev[ga] == 3 and ev[gb] == 1, f"any events {ev.tolist()}")
    need(wt.end_k[first[ga]] == 60 and wt.end_k[first[gb]] == 70, "first alarm")
    ev2, first2 = alarm_events(rule_alarm(sc > 0.5, wt, 2, 3), wt)
    # 2-of-3: a true at 61, 62 (60,61 in last 3) ; b true at 72 only (70,72 in 70..72)
    need(ev2[ga] == 1 and ev2[gb] == 1 and wt.end_k[first2[gb]] == 72 and wt.end_k[first2[ga]] == 61, "2of3")
    ev3, first3 = alarm_events(rule_alarm(sc > 0.5, wt, 3, 5), wt)
    need(ev3.sum() == 0 and (first3 == -1).all(), "3of5")
    m = attack_metrics(sc, wt, 0.5, 1, 1)
    need(m["detected"] == 2 and sorted(m["delay_keys"].tolist()) == [60, 70], "delay keys")
    need(np.allclose(sorted(m["delay_sec"].tolist()), [6.0, 7.0]), "delay sec")
    nm = normal_metrics(sc, wt, 0.5, 1, 1)
    need(abs(nm["hours"] - ((39.9 + 0.05) + (11.9 + 0.05)) / 3600) < 1e-12, "hours")
    need(abs(nm["fa_per_hour"] - 4 / nm["hours"]) < 1e-9, "fa/h")
    # session-start partial window: rule k2of3 cannot fire on the first window alone
    one = np.zeros(len(sc)); one[wt.gstart[gb]] = 1; one[wt.gstart[gb] + 1] = 1
    al = rule_alarm(one > 0.5, wt, 2, 3)
    need(not al[wt.gstart[gb]] and al[wt.gstart[gb] + 1], "partial start")
    for s in list(_STATE_CACHE):
        if s.startswith("/selftest/"):
            del _STATE_CACHE[s]
    return True


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def git_head():
    try:
        return subprocess.run(["git", "-C", str(CODE_ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def normal_session_info(participant, sid):
    d = NORMAL_ROOT / participant / sid
    summ = json.loads((d / "session_summary.json").read_text())
    return dict(state=d / "state" / "state.csv", wall=int(summ["started_wall_time_ns"]), task=summ["scenario"])


def build_conf_tables(manifest, sets):
    """Reconstruct the window order of each confirmatory set exactly as d3/score_conf.py does."""
    from src.data_v2 import FeatureV2WindowDataset
    man = json.loads(Path(manifest).read_text())
    out = {}
    for name in sets:
        ents = [w for w in man["windows"] if w["set"] == name]
        need(ents, f"set {name} empty in manifest")
        sid2state = {}
        for w in ents:
            sp = Path(w["window_path"]).parent.parent / "state" / "state.csv"
            need(sp.is_file(), f"{name}: state missing")
            need(w["session_id"] not in sid2state, f"{name}: duplicate session id")
            sid2state[w["session_id"]] = sp
        ds, _ = FeatureV2WindowDataset.from_paths([w["window_path"] for w in ents])
        ses = np.array([s.session_id for s in ds])
        wid = np.array([s.window_id for s in ds], np.int64)
        sk = np.array([s.start_keystroke_index for s in ds], np.int64)
        ek = np.array([s.end_keystroke_index for s in ds], np.int64)
        need(set(ses.tolist()) == set(sid2state), f"{name}: session ids differ from manifest")
        need(len(ses) == sum(int(w["window_count"]) for w in ents), f"{name}: window count")
        wt = build_table(ses, wid, sk, ek, lambda s, m=sid2state: m[s])
        out[name] = dict(session=ses, table=wt, scen=np.array([s.scenario for s in ds]))
    return out


_G: dict = {}  # globals for forked workers


def m1_table(m1_root, split):
    p = Path(m1_root) / split / "ROWS.csv" if m1_root else None
    out = {}
    if p is None or not p.is_file():
        return out
    for r in csv.DictReader(open(p)):
        if r["method"] == "M1_oof8":
            out[(r["bank_id"].replace(":", "__"), r["detector"], round(float(r["target_fpr"]), 4))] = float(r["threshold"])
    return out


def discover_banks(split_dir, seed):
    return sorted({p.parent.parent.parent.name for p in split_dir.glob(f"*/*/seed{seed}/scores.npz")
                   if not p.parent.parent.parent.name.startswith("private")})


def run_split(split):
    import pandas as pd
    a = _G["args"]
    root = Path(a.bmain)
    sdir = root / split
    test_p, cal_p = split.removeprefix("test_").split("__cal_")
    idx = np.load(sdir / "private/window_index.npz")
    # ---- Test-normal sessions ----
    tses = idx["test_session"]
    need(set(np.unique(idx["test_participant"]).tolist()) == {test_p}, "test participant")
    ninfo = {s: normal_session_info(test_p, s) for s in np.unique(tses).tolist()}
    spath = lambda s: ninfo[s]["state"]  # noqa: E731
    wt_full = build_table(tses, idx["test_window_id"], idx["test_start_k"], idx["test_end_k"], spath)
    enrol, etest, einfo = enrollment_split(
        tses, idx["test_start_k"], idx["test_end_k"], chrono_key=lambda s: ninfo[s]["wall"],
        n_keys_of=lambda s: load_state(spath(s))["n_keys"], k0_of=lambda s: load_state(spath(s))["k0"])
    wt_enr = build_table(tses, idx["test_window_id"], idx["test_start_k"], idx["test_end_k"], spath,
                         idx=np.flatnonzero(etest))
    enrol_ix = np.flatnonzero(enrol)
    # ---- A_final ----
    sys.path.insert(0, str(CODE_ROOT))
    from transfer import runner as R
    info = R.split_inputs(split)
    a_state = {e["session_id"]: Path(e["state_path"]) for e in info["a_entries"]}
    need(set(np.unique(idx["afinal_session"]).tolist()) <= set(a_state), "A_final sessions vs manifest")
    wt_af = build_table(idx["afinal_session"], idx["afinal_window_id"], idx["afinal_start_k"], idx["afinal_end_k"],
                        lambda s: a_state[s])
    # ---- confirmatory sets ----
    conf = _G.get("conf") or {}
    cidx = None
    if conf:
        cidx = np.load(Path(a.conf_root) / split / a.conf_index)
        for name, c in conf.items():
            need(np.array_equal(cidx[name + "_session"], c["session"]), f"{name}: index order differs from manifest rebuild")
    m1 = m1_table(a.m1_root, split)
    banks = a.banks or discover_banks(sdir, a.seed)
    enr_rec = dict(split=split, test=test_p, mode=einfo["mode"], n_sessions=einfo["n_sessions"],
                   n_enrol_sessions=einfo.get("n_enrol_sessions"), enrol_windows=int(enrol.sum()),
                   test_windows=int(etest.sum()), unused_windows=int((~enrol & ~etest).sum()),
                   enr_test_hours=float(wt_enr.hours.sum()), all_test_hours=float(wt_full.hours.sum()),
                   enrol_tasks=sorted(ninfo[s]["task"] for s in einfo["enrol_sessions"]),
                   test_tasks=sorted(ninfo[s]["task"] for s in einfo["test_sessions"]),
                   _afinal_len={str(s): (int(a_), float(b_)) for s, a_, b_ in zip(wt_af.session, wt_af.n_keys, wt_af.dur_sec)})
    rows = []
    for bank in banks:
        arm = ARM.get(bank, bank.removeprefix("spec__"))
        for tgt in a.targets:
            fdir = sdir / bank / tgt / f"seed{a.seed}"
            if not (fdir / "scores.npz").is_file():
                continue
            z = np.load(fdir / "scores.npz")
            test = z["test"]
            need(len(test) == len(tses) and len(z["afinal"]) == len(idx["afinal_session"]), "score/index length")
            s_full = test[wt_full.order]
            s_enr = test[wt_enr.order]
            s_af = z["afinal"][wt_af.order]
            s_conf = {}
            if conf:
                cp = Path(a.conf_root) / a.conf_scores.format(split=split, bank=bank, target=tgt)
                if cp.is_file():
                    zc = np.load(cp)
                    for name, c in conf.items():
                        v = zc[name]
                        need(len(v) == len(c["session"]), f"{name} score length")
                        s_conf[name] = v[c["table"].order]
            thr_list = []
            m0 = dict(zip([round(float(x), 4) for x in z["target_fprs"]], z["thresholds"].tolist()))
            for f in TFPRS:
                thr_list.append(("M0", f, float(m0[f])))
            for f in TFPRS:
                t1 = m1.get((bank, tgt, f))
                if t1 is not None:
                    thr_list.append(("M1", f, t1))
            for f in TFPRS:
                thr_list.append(("ENR", f, enr_threshold(test[enrol_ix], f)))
            for meth, f, thr in thr_list:
                for rule, (k, n) in RULES.items():
                    r = dict(split=split, test=test_p, cal=cal_p, bank=bank, arm=arm, target=tgt, thr_method=meth,
                             target_fpr=f, rule=rule, threshold=thr,
                             normal_scope="enr_test" if meth == "ENR" else "all_test_sessions")
                    nm = normal_metrics(s_enr if meth == "ENR" else s_full, wt_enr if meth == "ENR" else wt_full,
                                        thr, k, n)
                    ne = normal_metrics(s_enr, wt_enr, thr, k, n)
                    for kk in ("windows", "sessions", "hours", "window_fpr", "rule_window_rate", "events",
                               "fa_per_hour", "session_alarm_share"):
                        r["normal_" + kk] = nm[kk]
                    for kk in ("windows", "hours", "window_fpr", "rule_window_rate", "events", "fa_per_hour"):
                        r["normal_" + kk + "_enrscope"] = ne[kk]
                    sets = {"afinal": (s_af, wt_af)}
                    for name, c in conf.items():
                        if name in s_conf:
                            sets[name] = (s_conf[name], c["table"])
                    am = {}
                    for name, (sv, wt) in sets.items():
                        m = attack_metrics(sv, wt, thr, k, n)
                        am[name] = m
                        dk, ds = delay_summary(m["delay_keys"]), delay_summary(m["delay_sec"])
                        r.update({f"{name}_sessions": m["sessions"], f"{name}_detected": m["detected"],
                                  f"{name}_session_det": m["session_det"], f"{name}_window_tpr": m["window_tpr"],
                                  f"{name}_rule_window_rate": m["rule_window_rate"],
                                  f"{name}_events_per_session": m["events_per_session"],
                                  f"{name}_delay_keys_median": dk["median"], f"{name}_delay_keys_p90": dk["p90"],
                                  f"{name}_delay_sec_median": ds["median"], f"{name}_delay_sec_p90": ds["p90"]})
                    for uname, members in _G["unions"].items():
                        if not all(mm in am for mm in members):
                            continue
                        U = len(members)
                        r[f"{uname}_sessions"] = sum(am[mm]["sessions"] for mm in members)
                        r[f"{uname}_detected"] = sum(am[mm]["detected"] for mm in members)
                        for kk in ("session_det", "window_tpr", "rule_window_rate", "events_per_session"):
                            r[f"{uname}_{kk}"] = float(np.mean([am[mm][kk] for mm in members]))
                        w = np.concatenate([np.full(am[mm]["detected"], 1.0 / (U * am[mm]["detected"]))
                                            for mm in members if am[mm]["detected"] > 0] or [np.zeros(0)])
                        for kk in ("delay_keys", "delay_sec"):
                            v = np.concatenate([am[mm][kk] for mm in members if am[mm]["detected"] > 0] or [np.zeros(0)])
                            r[f"{uname}_{kk}_median"] = wquantile(v, w, 0.5)
                            r[f"{uname}_{kk}_p90"] = wquantile(v, w, 0.9)
                    rows.append(r)
    return pd.DataFrame(rows), enr_rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bmain", default=str(V2_OUT / "B_MAIN"))
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--m1-root", default=str(V2_OUT / "B8_OOF"), help="B8-layout root; '' to skip M1")
    ap.add_argument("--banks", nargs="*", default=None, help="bank dirs (default: discovered per split)")
    ap.add_argument("--targets", nargs="+", default=["random_forest", "xgboost", "mlp"])
    ap.add_argument("--conf-root", default=str(V2_OUT / "D3_CONF"), help="'' to skip confirmatory sets")
    ap.add_argument("--conf-manifest", default=str(V2_OUT / "D1_CONF/A_CONF_MANIFEST.json"))
    ap.add_argument("--conf-sets", nargs="+", default=["X1", "X2", "N", "R"])
    ap.add_argument("--conf-index", default="private/index.npz")
    ap.add_argument("--conf-scores", default="{split}/{bank}/{target}/scores_conf.npz")
    ap.add_argument("--union", nargs="*", default=["P=X1,X2,N"], help="set-equal unions NAME=A,B,...")
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=45)
    ap.add_argument("--selftest-only", action="store_true")
    a = ap.parse_args()
    _selftest_strict()
    print("SELFTEST_PASS", flush=True)
    if a.selftest_only:
        return
    out = Path(a.out).resolve()
    need(out.is_relative_to(V2_OUT.resolve()), "out must be inside the V2 output root")
    import shutil
    need(shutil.disk_usage(out.parent).free / 1e9 >= 21, "free space < 21 GB")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    root = Path(a.bmain)
    splits = a.splits or sorted(p.parent.parent.name for p in root.glob("test_*/private/window_index.npz"))
    _G["args"] = a
    _G["unions"] = {u.split("=")[0]: u.split("=")[1].split(",") for u in a.union} if a.conf_root else {}
    if a.conf_root:
        _G["conf"] = build_conf_tables(a.conf_manifest, a.conf_sets)
        print("CONF_TABLES", {k: (v["table"].n_groups, len(v["session"])) for k, v in _G["conf"].items()}, flush=True)
    import multiprocessing as mp
    import pandas as pd
    ctx = mp.get_context("fork")
    with ctx.Pool(min(a.workers, len(splits))) as pool:
        res = pool.map(run_split, splits, chunksize=1)
    df = pd.concat([r[0] for r in res], ignore_index=True)
    enr = [r[1] for r in res]

    def lsum(pairs):
        kk = np.array([p[0] for p in pairs], float)
        ss = np.array([p[1] for p in pairs], float)
        return dict(sessions=len(pairs), keys_median=float(np.median(kk)), keys_min=float(kk.min()),
                    keys_max=float(kk.max()), sec_median=float(np.median(ss)), sec_min=float(ss.min()),
                    sec_max=float(ss.max()))
    lengths = {"afinal_unique_sessions_all_splits": lsum(list({k: v for e in enr for k, v in e["_afinal_len"].items()}.values()))}
    for name, c in (_G.get("conf") or {}).items():
        wt = c["table"]
        lengths[name] = lsum(list(zip(wt.n_keys.tolist(), wt.dur_sec.tolist())))
    for e in enr:
        e.pop("_afinal_len")
    df.to_csv(out / "R1_ROWS.csv", index=False, float_format="%.17g")  # exact float64 round trip
    with open(out / "_ENR_SPLIT.json", "w") as f:
        json.dump(enr, f, indent=1)
    meta = dict(splits=len(splits), rows=len(df), seconds=round(time.monotonic() - t0, 1),
                git_head=git_head(), script_sha256=sha256(__file__),
                deviations_sha256=sha256(out / "DEVIATIONS.md") if (out / "DEVIATIONS.md").is_file() else None,
                attack_session_lengths=lengths, args=vars(a))
    (out / "_RUN_META.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("R1_ROWS", len(df), "splits", len(splits), "sec", meta["seconds"], flush=True)


if __name__ == "__main__":
    main()
