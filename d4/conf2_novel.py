#!/usr/bin/env python3
"""Phase R A_conf2 generators (frozen in R0 BEFORE loop v2 exists; generation only after D0-v2).

Primary "novel" stratum = temporally dependent human-like timing. Loop v2 only ever generates
i.i.d. per-keystroke timing (ReCon parametric families, N10-Train GMM / empirical, Aalto
histograms), so no novel family shares a sampling mechanism or a donor corpus with the loop.
Donor corpus for every timing family here: SBU prosody FIT half (seeded participant split);
key sequences: real 84-key segments of the SOURCE half (as D1 X2).
  NB sbu_block    block bootstrap of contiguous (HT, DD) runs of one FIT user, L in {5,10,25}
  NH hmm_ar       per-FIT-user 2-state (typing/pause, DD >= 500 ms) Markov chain; AR(1) on
                  log DD within typing, log-normal pause durations, AR(1) on log HT
  NG gru_learned  autoregressive GRU over (DD bin, HT bin) trained on FIT sessions (CPU,
                  deterministic), sampled at temperature 1 (a learned attacker, cf. QUACK! GAN)
Separate "tool" stratum (key secondary; fixed-delay mechanism resembles constant_fast):
  NT tool_timing  DuckyScript 3.0 STRINGDELAY + optional JITTER_MAX and Flipper BadUSB
                  STRING_DELAY emulation on payload-like command strings with Shift chords.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from d1.common import write_session  # noqa: E402
from d4 import sbu_common as S  # noqa: E402
from transfer import runner as R  # noqa: E402

FAMILIES = ("sbu_block", "hmm_ar", "gru_learned", "tool_timing")
BLOCKS = (5, 10, 25)
PAUSE_MS = 500.0


def _fit_users(fit_rows, min_keys=200):
    by = {}
    for r in fit_rows:
        by.setdefault(r["participant_id"], []).append(r)
    users = []
    for p in sorted(by):
        seqs = [S.session_timing(r) for r in by[p]]
        seqs = [(h, d) for h, d in seqs if len(h) >= 30]
        if sum(len(h) for h, _ in seqs) >= min_keys:
            users.append(seqs)
    return users


def gen_block(user_seqs, rng, L):
    ht, dd = [], []
    while len(ht) < S.KEYS:
        h, d = user_seqs[int(rng.integers(len(user_seqs)))]
        if len(h) < L:
            continue
        st = int(rng.integers(0, len(h) - L + 1))
        bh, bd = h[st:st + L], d[st:st + L]
        if np.any(bd > S.DD_MAX_MS) or np.any(bh > S.HT_MAX_MS):
            continue
        ht += list(bh)
        dd += list(bd)
    return np.array(ht[:S.KEYS]), np.array(dd[:S.KEYS])


def _ar1(x):
    x = np.asarray(x, float)
    if len(x) < 5:
        return float(np.mean(x)), 0.0, float(np.std(x) + 1e-3)
    mu = float(np.mean(x))
    a, b = x[:-1] - mu, x[1:] - mu
    phi = float(np.clip(np.dot(a, b) / (np.dot(a, a) + 1e-9), -0.95, 0.95))
    sd = float(np.std(b - phi * a) + 1e-3)
    return mu, phi, sd


def fit_hmm(user_seqs):
    h = np.concatenate([s[0] for s in user_seqs])
    d = np.concatenate([s[1] for s in user_seqs])
    keep = (d <= S.DD_MAX_MS) & (h <= S.HT_MAX_MS)
    h, d = h[keep], d[keep]
    paused = d >= PAUSE_MS
    t2p = float(np.mean(paused[1:][~paused[:-1]])) if np.any(~paused[:-1]) else 0.05
    p2p = float(np.mean(paused[1:][paused[:-1]])) if np.any(paused[:-1]) else 0.0
    typ = np.log(d[~paused])
    pau = np.log(d[paused]) if paused.sum() >= 3 else np.log(np.array([700.0, 900.0, 1200.0]))
    return dict(t2p=t2p, p2p=p2p, typ=_ar1(typ), pause=(float(pau.mean()), float(pau.std() + 1e-3)),
                hold=_ar1(np.log(h)))


def gen_hmm(m, rng):
    ht, dd = [], []
    paused = False
    xt = m["typ"][0]
    xh = m["hold"][0]
    for _ in range(S.KEYS):
        paused = rng.random() < (m["p2p"] if paused else m["t2p"])
        if paused:
            d = float(np.exp(rng.normal(*m["pause"])))
            d = min(max(d, PAUSE_MS), S.DD_MAX_MS)
        else:
            mu, phi, sd = m["typ"]
            xt = mu + phi * (xt - mu) + rng.normal(0, sd)
            d = float(min(np.exp(xt), PAUSE_MS - 1))
        mu, phi, sd = m["hold"]
        xh = mu + phi * (xh - mu) + rng.normal(0, sd)
        ht.append(float(min(max(np.exp(xh), 5.0), S.HT_MAX_MS)))
        dd.append(max(d, 5.0))
    return np.array(ht), np.array(dd)


# ---------------- learned GRU attacker ----------------
NBINS = 48


def train_gru(user_seqs_all, seed, steps=2500, chunk=128, batch=128, threads=8):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    hs, ds = [], []
    for seqs in user_seqs_all:
        for h, d in seqs:
            keep = (d <= S.DD_MAX_MS) & (h <= S.HT_MAX_MS)
            if keep.sum() >= chunk + 1:
                hs.append(np.log(h[keep]))
                ds.append(np.log(d[keep]))
    allh, alld = np.concatenate(hs), np.concatenate(ds)
    eh = np.quantile(allh, np.linspace(0, 1, NBINS + 1))
    ed = np.quantile(alld, np.linspace(0, 1, NBINS + 1))
    eh[0], ed[0] = eh[0] - 1e-6, ed[0] - 1e-6

    def binz(x, e):
        return np.clip(np.searchsorted(e, x, side="right") - 1, 0, NBINS - 1)
    bh = [binz(x, eh) for x in hs]
    bd = [binz(x, ed) for x in ds]

    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.ed = torch.nn.Embedding(NBINS + 1, 16)
            s.eh = torch.nn.Embedding(NBINS + 1, 16)
            s.gru = torch.nn.GRU(32, 96, batch_first=True)
            s.od = torch.nn.Linear(96, NBINS)
            s.oh = torch.nn.Linear(96 + 16, NBINS)

        def forward(s, pd, ph, cd):
            z, _ = s.gru(torch.cat([s.ed(pd), s.eh(ph)], -1))
            return s.od(z), s.oh(torch.cat([z, s.ed(cd)], -1))

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    g = np.random.default_rng(seed)
    lossf = torch.nn.CrossEntropyLoss()
    for _ in range(steps):
        PD, PH, CD, CH = [], [], [], []
        for _b in range(batch):
            i = int(g.integers(len(bd)))
            st = int(g.integers(0, len(bd[i]) - chunk))
            d, h = bd[i][st:st + chunk + 1], bh[i][st:st + chunk + 1]
            PD.append(np.r_[NBINS, d[:-1]][:chunk])
            PH.append(np.r_[NBINS, h[:-1]][:chunk])
            CD.append(d[:chunk])
            CH.append(h[:chunk])
        PD, PH, CD, CH = (torch.as_tensor(np.array(x), dtype=torch.long) for x in (PD, PH, CD, CH))
        ld, lh = net(PD, PH, CD)
        loss = lossf(ld.reshape(-1, NBINS), CD.reshape(-1)) + lossf(lh.reshape(-1, NBINS), CH.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    return net, eh, ed, float(loss.item())


def gen_gru(model, rng):
    import torch
    net, eh, ed = model
    pd = torch.tensor([[NBINS]])
    ph = torch.tensor([[NBINS]])
    h = None
    out_h, out_d = [], []
    with torch.no_grad():
        for _ in range(S.KEYS):
            z, h = net.gru(torch.cat([net.ed(pd), net.eh(ph)], -1), h)
            p = torch.softmax(net.od(z[:, -1]), -1).numpy()[0].astype(float)
            db = int(rng.choice(NBINS, p=p / p.sum()))
            p2 = torch.softmax(net.oh(torch.cat([z[:, -1], net.ed(torch.tensor([db]))], -1)), -1).numpy()[0].astype(float)
            hb = int(rng.choice(NBINS, p=p2 / p2.sum()))
            out_d.append(float(np.exp(rng.uniform(ed[db], ed[db + 1]))))
            out_h.append(float(np.exp(rng.uniform(eh[hb], eh[hb + 1]))))
            pd, ph = torch.tensor([[db]]), torch.tensor([[hb]])
    return np.array(out_h), np.array(out_d)


# ---------------- tool timing ----------------
DUCKY_DELAYS = (0, 10, 20, 50, 100, 150, 200)
DUCKY_JITTER = (0, 20, 50, 100)
BASE_PERIOD_MS = (4.0, 12.0)   # assumed per-character HID report spacing at STRINGDELAY 0
HOLD_MS = (3.0, 12.0)          # assumed key-down duration of an injector (immediate release)


def gen_tool(rng):
    tool = "ducky" if rng.random() < 0.5 else "flipper"
    delay = float(DUCKY_DELAYS[int(rng.integers(len(DUCKY_DELAYS)))])
    jit = float(DUCKY_JITTER[int(rng.integers(len(DUCKY_JITTER)))]) if tool == "ducky" else 0.0
    base = float(rng.uniform(*BASE_PERIOD_MS))
    hold = float(rng.uniform(*HOLD_MS))
    chars = S.payload_chars(rng)
    strokes, t = [], 1_000 * S.MS
    for vk, sh in chars:
        step = base + delay + (float(rng.uniform(0, jit)) if jit > 0 else 0.0)
        t += int(round(step * S.MS))
        if sh:
            strokes.append((0xA0, t - S.MS, t + int(round(hold * S.MS)) + S.MS))  # LShift chord
        strokes.append((vk, t, t + int(round(hold * S.MS))))
    return strokes, dict(tool=tool, string_delay_ms=delay, jitter_max_ms=jit, base_period_ms=round(base, 3),
                         hold_ms=round(hold, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=FAMILIES, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sessions", type=int, default=48)
    ap.add_argument("--max-fit-users", type=int, default=0, help="0 = all FIT users (dev smoke may cap)")
    ap.add_argument("--gru-steps", type=int, default=2500)
    ap.add_argument("--confirmatory", action="store_true")
    a = ap.parse_args()
    R.need(a.confirmatory or 2_500_000_000 <= a.seed < 2_600_000_000, "dev runs must use the dev seed band")
    R.need(not a.confirmatory or a.seed >= 3_000_000_000, "confirmatory seeds must be >= 3e9")
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    tag = {"sbu_block": "NB", "hmm_ar": "NH", "gru_learned": "NG", "tool_timing": "NT"}[a.family]
    recs, private, info = [], [], {}
    if a.family != "tool_timing":
        rows = S.load_manifest()
        fit_rows, src_rows, n_fit = S.split_fit_source(rows, rng)
        users = _fit_users(fit_rows)
        if a.max_fit_users:
            users = [users[i] for i in sorted(rng.choice(len(users), min(a.max_fit_users, len(users)), replace=False))]
        info.update(fit_participants=n_fit, fit_users_used=len(users))
        model = None
        if a.family == "gru_learned":
            net, eh, ed, loss = train_gru(users, a.seed % (2 ** 31), steps=a.gru_steps)
            model = (net, eh, ed)
            import torch
            import hashlib
            info.update(gru_final_loss=loss, gru_steps=a.gru_steps, gru_state_sha256=hashlib.sha256(
                b"".join(v.numpy().tobytes() for v in net.state_dict().values())).hexdigest())
        hmm_cache = {}
        k = 0
        while k < a.sessions:
            r_src = src_rows[int(rng.integers(len(src_rows)))]
            vks, st = S.key_segment(r_src, rng)
            if vks is None:
                continue
            ui = int(rng.integers(len(users)))
            meta = {}
            if a.family == "sbu_block":
                L = BLOCKS[k % len(BLOCKS)]
                hts, dds = gen_block(users[ui], rng, L)
                meta["block_len"] = L
            elif a.family == "hmm_ar":
                if ui not in hmm_cache:
                    hmm_cache[ui] = fit_hmm(users[ui])
                hts, dds = gen_hmm(hmm_cache[ui], rng)
            else:
                hts, dds = gen_gru(model, rng)
            strokes, rep = S.timeline(vks, hts, dds)
            sid = f"{tag.lower()}_{a.family}_{k:03d}"
            recs.append(write_session(out, sid, strokes, scenario=a.family, input_source=f"conf2_{a.family}",
                                      metadata=dict(set=tag, family=a.family, seed=a.seed, keys=S.KEYS,
                                                    repairs=rep, **meta)))
            private.append(dict(session_id=sid, key_source_state=str(S.state_path(r_src)), start=st, fit_user_index=ui))
            k += 1
    else:
        for k in range(a.sessions):
            strokes, meta = gen_tool(rng)
            sid = f"nt_tool_timing_{k:03d}"
            recs.append(write_session(out, sid, strokes, scenario=f"tool_{meta['tool']}", input_source="conf2_tool_timing",
                                      metadata=dict(set=tag, family=a.family, seed=a.seed, keys=S.KEYS, **meta)))
    with (out / f"{tag}_MANIFEST.jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    if private:
        pp = out / f"{tag}_PRIVATE_SOURCES.jsonl"
        pp.write_text("".join(json.dumps(x) + "\n" for x in private))
        os.chmod(pp, 0o600)
    summ = dict(set=tag, family=a.family, seed=a.seed, confirmatory=a.confirmatory, sessions=len(recs),
                windows=sum(int(r["window_count"]) for r in recs), script_sha256=R.sha(Path(__file__)),
                common_sha256=R.sha(CODE_ROOT / "d4/sbu_common.py"), **info)
    (out / f"{tag}_SUMMARY.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
