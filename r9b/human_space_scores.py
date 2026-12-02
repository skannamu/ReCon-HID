#!/usr/bin/env python3
"""R9b copy of e/human_space.py that additionally saves fresh-session window scores per method x target (identical attack).
Phase E2: adaptive attacker in an external human-timing space (no N10 home advantage).

The attacker only has public human typing (SBU FIT half, the same split as D1 X2, seed
2600000101 for E2) and query access to a frozen B_MAIN detector (M0 1% threshold).
Policy = (generator in {histogram, nshist}, one SBU FIT user whose timing is imitated,
hold scale, press-interval scale). A session = an 84-key segment of a SOURCE user's real
key sequence with HT / press->press intervals bootstrapped from the imitated user
(nshist: from the same within-session position quartile), multiplied by the scales.
Search mirrors recon_adaptive: 5 rounds x 24 sessions (Q = 120), 8 parents ranked by
(higher session bypass, lower mean score, lower min score), 3 children per parent with
scale mutation exp(N(0, 0.18)), user switch p = 0.25, generator flip p = 0.10; then 24
fresh sessions from the final parents (new seed, no mutation). Control: same budget with
random parents (defender-blind), run once per split and scored by every detector.
--prepare builds the per-user timing cache once (private, 0600).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code")
sys.path.insert(0, str(CODE_ROOT))
from d1.common import write_session  # noqa: E402
from d1.x2_quack_sbu import KEYS, ROOT as SBU_ROOT, timeline  # noqa: E402
from transfer import runner as R  # noqa: E402

OUT_ROOT = R.V2_OUT_ROOT
B_MAIN = OUT_ROOT / "B_MAIN"
CACHE = OUT_ROOT / "E2_PREP/private/sbu_timing_cache.npz"
SPLIT_SEED = 2_600_000_101
ARM = {"rq2__random_iterative": "RR", "ablation__guided_window_random_parent": "GR",
       "ablation__random_window_guided_parent": "RG", "rq2__recon_hid": "GG", "rq2__static_mixed": "SMIX",
       "stage2__cge": "STAT2448", "spec__STAT960": "STAT960", "spec__H_GG": "H_GG", "spec__H_RR": "H_RR",
       "spec__H_RG": "H_RG", "spec__H_GR": "H_GR", "spec__H_SMIX": "H_SMIX"}
TARGETS = ["random_forest", "xgboost", "mlp"]
SEED = 20261107
ROUNDS, CANDS, PARENTS, MUT = 5, 24, 8, 0.18


def prepare():
    import pandas as pd
    rows = list(csv.DictReader(open(SBU_ROOT / "manifests/session_manifest.csv", encoding="utf-8-sig")))
    parts = sorted({r["participant_id"] for r in rows})
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(parts))
    fit = {parts[i] for i in perm[: len(parts) // 2]}
    ht_all, dd_all = [], []
    users = {}
    src = []
    for r in rows:
        sp = Path(r["state_csv"])
        sp = sp if sp.is_absolute() else SBU_ROOT / sp
        df = pd.read_csv(sp, usecols=["vkey", "hold_time_s", "press_interval_s"])
        if r["participant_id"] in fit:
            ht = df["hold_time_s"].to_numpy(float) * 1000
            dd = df["press_interval_s"].to_numpy(float) * 1000
            n = len(df)
            q = np.minimum((np.arange(n) * 4) // max(n, 1), 3)
            ok = np.isfinite(ht) & np.isfinite(dd) & (ht > 0)
            u = users.setdefault(r["participant_id"], dict(ht=[], dd=[], q=[]))
            u["ht"].append(ht[ok]); u["dd"].append(dd[ok]); u["q"].append(q[ok])
            ht_all.append(ht[ok]); dd_all.append(dd[ok])
        elif len(df) >= KEYS:
            src.append(df["vkey"].to_numpy(np.int32))
    H, D = np.concatenate(ht_all), np.concatenate(dd_all)
    hb, db_ = np.percentile(H, [1, 99]), np.percentile(D, [1, 99])
    payload, uid = {}, 0
    for pid in sorted(users):
        u = users[pid]
        ht, dd, q = np.concatenate(u["ht"]), np.concatenate(u["dd"]), np.concatenate(u["q"])
        m = (ht >= hb[0]) & (ht <= hb[1]) & (dd >= db_[0]) & (dd <= db_[1])
        if m.sum() < 200:
            continue
        payload[f"u{uid}_ht"], payload[f"u{uid}_dd"], payload[f"u{uid}_q"] = ht[m], dd[m], q[m].astype(np.int8)
        uid += 1
    lens = np.array([len(s) for s in src])
    payload["src_concat"], payload["src_offsets"] = np.concatenate(src), np.r_[0, np.cumsum(lens)]
    payload["n_users"] = np.array([uid])
    CACHE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **payload)
    os.chmod(CACHE, 0o600)
    print(json.dumps(dict(fit_users=uid, source_sessions=len(src), ht_bounds=hb.tolist(), dd_bounds=db_.tolist())))


class Space:
    def __init__(self):
        z = np.load(CACHE)
        self.n = int(z["n_users"][0])
        self.u = [(z[f"u{i}_ht"], z[f"u{i}_dd"], z[f"u{i}_q"]) for i in range(self.n)]
        self.src, self.off = z["src_concat"], z["src_offsets"]

    def random_policy(self, rng):
        return dict(gen=str(rng.choice(["histogram", "nshist"])), user=int(rng.integers(self.n)),
                    ht_scale=float(np.exp(rng.normal(0, MUT))), dd_scale=float(np.exp(rng.normal(0, MUT))))

    def mutate(self, p, rng):
        c = dict(p)
        c["ht_scale"] = float(np.clip(p["ht_scale"] * np.exp(rng.normal(0, MUT)), 0.25, 4.0))
        c["dd_scale"] = float(np.clip(p["dd_scale"] * np.exp(rng.normal(0, MUT)), 0.25, 4.0))
        if rng.random() < 0.25:
            c["user"] = int(rng.integers(self.n))
        if rng.random() < 0.10:
            c["gen"] = "nshist" if p["gen"] == "histogram" else "histogram"
        return c

    def session(self, p, rng):
        s = int(rng.integers(len(self.off) - 1))
        seq = self.src[self.off[s]: self.off[s + 1]]
        st = int(rng.integers(0, len(seq) - KEYS + 1))
        vks = seq[st: st + KEYS]
        ht, dd, q = self.u[p["user"]]
        if p["gen"] == "histogram":
            hts, dds = ht[rng.integers(0, len(ht), KEYS)], dd[rng.integers(0, len(dd), KEYS)]
        else:
            pos = np.minimum((np.arange(KEYS) * 4) // KEYS, 3)
            hts = np.empty(KEYS); dds = np.empty(KEYS)
            for b in range(4):
                m = pos == b
                hb_, db2 = ht[q == b], dd[q == b]
                hb_ = hb_ if len(hb_) else ht
                db2 = db2 if len(db2) else dd
                hts[m] = hb_[rng.integers(0, len(hb_), m.sum())]
                dds[m] = db2[rng.integers(0, len(db2), m.sum())]
        return timeline(vks, hts * p["ht_scale"], dds * p["dd_scale"])


def rank(policies, sess_scores, thr):
    keys = []
    for i, sc in enumerate(sess_scores):
        det = sc > thr
        keys.append((-float(np.all(~det)), float(sc.mean()), float(sc.min()), i))
    return [k[3] for k in sorted(keys)]


def main():
    import joblib
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.data_v2 import FeatureV2WindowDataset
    from src.journal_extension import detector_baselines as db
    from transfer.normal_rules import apply_rule

    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--split")
    ap.add_argument("--out")
    ap.add_argument("--banks", nargs="+", default=list(ARM))
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    a = ap.parse_args()
    if a.prepare:
        prepare()
        return
    t0 = time.monotonic()
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, OUT_ROOT), "out outside V2 root")
    R.need(not (out / "DONE").exists(), "split already done")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp"
    sp = Space()
    info = R.split_inputs(a.split)
    train_raw, cal, test = _load_frozen_normal_splits(
        dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"], parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    norm = db._fit_normalizer(train)
    split_seed = int.from_bytes(a.split.encode(), "little") % (2 ** 31)

    def make(policies, rng, tag):
        d = tmp / tag
        recs = []
        for i, p in enumerate(policies):
            strokes, _ = sp.session(p, rng)
            recs.append(write_session(d, f"e2_{tag}_{i:03d}", strokes, scenario=f"e2_{p['gen']}",
                                      input_source="e2_human_space", metadata=dict(policy=p)))
        ds, _ = FeatureV2WindowDataset.from_paths([r["window_path"] for r in recs])
        sid = np.array([s.session_id for s in ds])
        x = db._full_features(ds, norm)
        rates = []
        for r in recs:
            with open(r["raw_path"]) as f:
                t = np.sort([int(z["timestamp_ns"]) for z in csv.DictReader(f) if z["action"] == "down"])
            rates.append((len(t) - 1) / ((t[-1] - t[0]) / 1e9))
        shutil.rmtree(d)
        return [r["session_id"] for r in recs], sid, x, np.array(rates)

    def search(model, ai, thr, guided, seed):
        rng = np.random.default_rng(seed)
        pol = [sp.random_policy(rng) for _ in range(CANDS)]
        first, q = None, 0
        for rnd in range(ROUNDS):
            ids, sid, x, _ = make(pol, rng, f"r{rnd}_{'g' if guided else 'r'}")
            sc = model.predict_proba(x)[:, ai] if guided else None
            per = [sc[sid == i] for i in ids] if guided else None
            if guided:
                for s in per:
                    q += 1
                    if first is None and not (s > thr).any():
                        first = q
                order = rank(pol, per, thr)[:PARENTS]
            else:
                order = list(rng.permutation(CANDS)[:PARENTS])
            parents = [pol[i] for i in order]
            if rnd < ROUNDS - 1:
                pol = [sp.mutate(parents[j // 3], rng) for j in range(CANDS)]
        return parents, first, pol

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

    def fresh(parents, seed):
        rng = np.random.default_rng(seed)
        pol = [parents[j // 3] for j in range(CANDS)]
        return make(pol, rng, f"fresh_{seed % 100000}")

    def metrics(ids, sid, sc, thr, rates):
        per = [sc[sid == i] for i in ids]
        ev = np.array([not (s > thr).any() for s in per])
        maj = np.array([(s > thr).mean() <= 0.5 for s in per])
        return dict(window_tpr=float((sc > thr).mean()), session_full_evasion=float(ev.mean()),
                    session_majority_evasion=float(maj.mean()), mean_score=float(sc.mean()),
                    keys_per_s_median=float(np.median(rates)),
                    keys_per_s_max_evading=float(rates[ev].max()) if ev.any() else float("nan"))

    rows = []
    # defender-blind control once per split
    rp, _, _ = search(None, None, None, False, split_seed + 1)
    ids, sid, x, rates = fresh(rp, split_seed + 2)
    for (b, t), (m, ai, thr) in models.items():
        sc = m.predict_proba(x)[:, ai]
        np.savez_compressed(out / f"fresh_scores__random_parent_search__{b}__{t}.npz", session=sid, score=sc)
        rows.append(dict(split=a.split, method="random_parent_search", bank=b, arm=ARM[b], target=t, threshold=thr,
                         first_evasion_query=None, **metrics(ids, sid, sc, thr, rates)))
    for (b, t), (m, ai, thr) in models.items():
        parents, first, _ = search(m, ai, thr, True, split_seed + 1)
        ids, sid, x, rates = fresh(parents, split_seed + 2)
        sc = m.predict_proba(x)[:, ai]
        np.savez_compressed(out / f"fresh_scores__human_space_adaptive__{b}__{t}.npz", session=sid, score=sc)
        rows.append(dict(split=a.split, method="human_space_adaptive", bank=b, arm=ARM[b], target=t, threshold=thr,
                         first_evasion_query=first, final_parents=json.dumps(parents),
                         **metrics(ids, sid, sc, thr, rates)))
    if tmp.exists():
        shutil.rmtree(tmp)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("split", "method", "arm", "target"), k))
    with open(out / "E2_ROWS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    R.atomic_json(out / "RECEIPT.json", dict(split=a.split, rows=len(rows), script_sha256=R.sha(Path(__file__)),
                                             cache_sha256=R.sha(CACHE), seconds=round(time.monotonic() - t0, 1),
                                             finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, len(rows), round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
