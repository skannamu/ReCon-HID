#!/usr/bin/env python3
"""R3: Aalto 136M keystrokes (streamed from the zip, never unpacked) -> role registry
(protocols/R0_DESIGN_V1.json roles.aalto), ATTACK_SPACE timing cache for loop v2 and
EVAL_NORMAL windows (built here, scored only once in the D0-v2 confirmatory run).

Role rule: h = int(sha256('reconhid-aalto-role-v1|' + member_basename), 16); even -> ATTACK_SPACE,
odd -> EVAL_NORMAL; keep the 3000 members with the smallest h per role.
ATTACK_SPACE cache (0600): per user, within-sentence HT and press->press DD (ms) with
0 < HT <= 1000, 0 < DD <= 3000, and the within-sentence position quartile of each key.
EVAL_NORMAL: per sentence with >= 50 keystrokes -> N10 pipeline (FeatureExtractorV2,
WindowBuilder, 50 keys stride 1) -> keep positions % 5 == 0 -> per user cap 100 with
default_rng([20261130, ordinal]); anonymous ids aalto_0001...; no member names are printed.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

ZIP = Path("/home/js/external_keystroke_datasets/aalto/Keystrokes.zip")
SALT = "reconhid-aalto-role-v1|"
PER_ROLE = 3000
MS = 1_000_000


def role_registry(names):
    hs = []
    for n in names:
        base = n.rsplit("/", 1)[-1]
        h = int(hashlib.sha256((SALT + base).encode()).hexdigest(), 16)
        hs.append((h, n))
    att = sorted((h, n) for h, n in hs if h % 2 == 0)[:PER_ROLE]
    ev = sorted((h, n) for h, n in hs if h % 2 == 1)[:PER_ROLE]
    return [n for _, n in att], [n for _, n in ev]


def parse_member(raw: bytes):
    """-> list of sentences, each a list of (keycode, press_ms, release_ms) in keystroke order."""
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        txt = raw.decode("latin-1")
    lines = txt.splitlines()
    h = lines[0].split("\t")
    ix = {k: h.index(k) for k in ("TEST_SECTION_ID", "KEYSTROKE_ID", "PRESS_TIME", "RELEASE_TIME", "KEYCODE")}
    sent = {}
    for ln in lines[1:]:
        f = ln.split("\t")
        if len(f) != len(h):
            continue
        try:
            row = (int(f[ix["KEYSTROKE_ID"]]), int(f[ix["KEYCODE"]]), float(f[ix["PRESS_TIME"]]), float(f[ix["RELEASE_TIME"]]))
        except ValueError:
            continue
        sent.setdefault(f[ix["TEST_SECTION_ID"]], []).append(row)
    out = []
    for k in sorted(sent):
        rows = sorted(sent[k])
        out.append([(kc, p, r) for _, kc, p, r in rows])
    return out


def _attack_user(job):
    zpath, member = job
    with zipfile.ZipFile(zpath) as z:
        sents = parse_member(z.read(member))
    H, D, Q = [], [], []
    for s in sents:
        s = [x for x in s if x[0] > 0]
        n = len(s)
        for i in range(1, n):
            ht = s[i][2] - s[i][1]
            dd = s[i][1] - s[i - 1][1]
            if 0 < ht <= 1000 and 0 < dd <= 3000:
                H.append(ht)
                D.append(dd)
                Q.append(min((i * 4) // n, 3))
    return np.array(H, np.float32), np.array(D, np.float32), np.array(Q, np.int8)


def _eval_user(job):
    from d1.common import timeline_to_events
    from d2.ext_normal import build_windows
    from src.features.window_builder import write_windows_csv
    zpath, member, anon, ordinal, out = job
    with zipfile.ZipFile(zpath) as z:
        sents = parse_member(z.read(member))
    pool, n_sent, n_fail = [], 0, 0
    for si, s in enumerate(sents):
        s = [x for x in s if x[0] > 0 and x[2] > x[1]]
        if len(s) < 50:
            continue
        n_sent += 1
        t0 = s[0][1]
        strokes = [(kc, int(round((p - t0) * MS)) + 1_000 * MS, int(round((r - t0) * MS)) + 1_000 * MS) for kc, p, r in s]
        try:
            win = build_windows(timeline_to_events(f"{anon}_s{si:02d}", strokes), anon, "aalto_sentence",
                                "external_aalto_browser_js", "normal")
        except Exception:
            n_fail += 1
            continue
        pool.extend(w for i, w in enumerate(win) if i % 5 == 0)
    rec = dict(participant=anon, sentences_ge50=n_sent, failed=n_fail, windows_stride=len(pool))
    if not pool:
        rec.update(selected=0, excluded=True)
        return rec
    if len(pool) > 100:
        keep = np.sort(np.random.default_rng([20261130, ordinal]).choice(len(pool), 100, replace=False))
        pool = [pool[i] for i in keep]
    path = Path(out) / "eval" / anon / "window.csv"
    write_windows_csv(pool, path)
    rec.update(selected=len(pool), excluded=False, window_path=str(path), window_sha256=R.sha(path))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(R.V2_OUT_ROOT / "R3_AALTO"))
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    priv = out / "private"
    priv.mkdir(mode=0o700, parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".txt"))
    att, ev = role_registry(names)
    R.need(not (set(att) & set(ev)), "role overlap")
    if a.limit:
        att, ev = att[: a.limit], ev[: a.limit]
    reg = priv / "AALTO_ROLE_REGISTRY.json"
    reg.write_text(json.dumps(dict(attack_space=att, eval_normal=ev)) + "\n")
    os.chmod(reg, 0o600)
    with ProcessPoolExecutor(a.workers) as ex:
        users = list(ex.map(_attack_user, [(str(ZIP), m) for m in att], chunksize=8))
    lens = np.array([len(u[0]) for u in users])
    off = np.r_[0, np.cumsum(lens)]
    cache = priv / "aalto_attack_space.npz"
    np.savez_compressed(cache, offsets=off, ht=np.concatenate([u[0] for u in users]),
                        dd=np.concatenate([u[1] for u in users]), q=np.concatenate([u[2] for u in users]))
    os.chmod(cache, 0o600)
    jobs = [(str(ZIP), m, f"aalto_{i + 1:04d}", i, str(out)) for i, m in enumerate(ev)]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(_eval_user, jobs, chunksize=8))
    with (out / "EVAL_NORMAL_MANIFEST.jsonl").open("w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    sel = [r["selected"] for r in recs]
    summ = dict(zip_sha256_expected="5fb217e0e1273017a6789c5c7ebcc00eed624f2f6426c284da2077a88e270420",
                members=len(names), attack_space_users=len(att), attack_space_keys=int(off[-1]),
                attack_space_keys_per_user_min_median=[int(lens.min()), float(np.median(lens))],
                eval_users=len(recs), eval_excluded=sum(r["excluded"] for r in recs), eval_windows=int(sum(sel)),
                eval_failed_sentences=sum(r["failed"] for r in recs), cache_sha256=R.sha(cache),
                script_sha256=R.sha(Path(__file__)), note="EVAL_NORMAL is not scored before the D0-v2 freeze")
    R.atomic_json(out / "R3_SUMMARY.json", summ)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
