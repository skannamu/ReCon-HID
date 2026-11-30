"""Loop v2 extended policy space: human-timing families (protocols/R0_DESIGN_V1.json loop_v2.spaces).

All human families draw per-keystroke timing i.i.d. (never contiguous replay):
  n10_gmm        STAT 'gaussian' sampler of one Train participant x scenario stratum of the split
  n10_empirical  STAT 'empirical' sampler (aligned (interval, hold, flags) transitions, Train only)
  aalto_hist     HT and DD drawn independently from one Aalto ATTACK_SPACE user
  aalto_nshist   as aalto_hist but from the same within-sentence position quartile
Evolvable: donor index, dd_scale, ht_scale, pause_weight; Aalto families also carry correction /
shortcut / repeat / overlap probabilities (N10 families take these flags from the donor sample).
Raw events are built exactly like the STAT generator (_choose_vkey, Ctrl chords, repeats).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

HUMAN_FAMILIES = ("n10_gmm", "n10_empirical", "aalto_hist", "aalto_nshist")
PAUSE_MS = 500.0


@dataclass(frozen=True)
class HumanPolicy:
    family: str
    donor: int
    dd_scale: float = 1.0
    ht_scale: float = 1.0
    pause_weight: float = 1.0
    correction_probability: float = 0.03
    shortcut_probability: float = 0.01
    repeat_probability: float = 0.0
    overlap_probability: float = 0.05

    def to_dict(self):
        d = asdict(self)
        d["kind"] = "human"
        return d


def base_policy(family: str, n_donors: int, rng) -> HumanPolicy:
    return HumanPolicy(family=family, donor=int(rng.integers(n_donors)))


def mutate(p: HumanPolicy, *, rng, strength: float, n_donors: int) -> HumanPolicy:
    def mult(v, lo, hi):
        return float(np.clip(v * np.exp(rng.normal(0.0, strength)), lo, hi))

    def prob(v, local=0.22):
        return float(np.clip(v + rng.normal(0.0, strength * local), 0.0, 0.30))
    donor = int(rng.integers(n_donors)) if rng.random() < 0.25 else p.donor
    return replace(p, donor=donor, dd_scale=mult(p.dd_scale, 0.4, 2.5), ht_scale=mult(p.ht_scale, 0.4, 2.5),
                   pause_weight=float(np.clip(p.pause_weight + rng.normal(0.0, strength * 0.5), 0.0, 2.0)),
                   correction_probability=prob(p.correction_probability),
                   shortcut_probability=prob(p.shortcut_probability),
                   repeat_probability=prob(p.repeat_probability, 0.12),
                   overlap_probability=prob(p.overlap_probability, 0.25))


class Donors:
    """Split-specific N10 Train profile (STAT files) + Aalto ATTACK_SPACE cache."""

    def __init__(self, profile_path, aalto_cache):
        import json
        from pathlib import Path
        from src.journal_extension import baseline_attack_generator as B
        self.B = B
        self.profile_path = Path(profile_path)
        self.profile = json.loads(self.profile_path.read_text())
        self.strata = sorted(self.profile["gaussian_by_stratum"])
        pool = B._resolve_empirical_pool(self.profile_path, self.profile)
        self.emp_arrays, self.emp_idx = B._load_empirical(profile=self.profile, pool_path=pool)
        z = np.load(aalto_cache)
        self.a_off, self.a_ht, self.a_dd, self.a_q = z["offsets"], z["ht"], z["dd"], z["q"]
        self.n_aalto = len(self.a_off) - 1

    def n_donors(self, family):
        return self.n_aalto if family.startswith("aalto") else len(self.strata)

    def sample(self, p: HumanPolicy, rng, pos_q: int):
        """-> TransitionSample before scaling."""
        B = self.B
        if p.family == "n10_gmm":
            return B._gaussian_sample(profile=self.profile, stratum=self.strata[p.donor % len(self.strata)], rng=rng)
        if p.family == "n10_empirical":
            st = self.strata[p.donor % len(self.strata)]
            return B._empirical_sample(arrays=self.emp_arrays, indices=self.emp_idx[st], rng=rng)
        u = p.donor % self.n_aalto
        lo, hi = int(self.a_off[u]), int(self.a_off[u + 1])
        if p.family == "aalto_nshist":
            idx = np.flatnonzero(self.a_q[lo:hi] == pos_q) + lo
            idx = idx if len(idx) else np.arange(lo, hi)
            i_d, i_h = int(rng.choice(idx)), int(rng.choice(idx))
        else:
            i_d, i_h = int(rng.integers(lo, hi)), int(rng.integers(lo, hi))
        corr = int(rng.random() < p.correction_probability)
        sc = int(not corr and rng.random() < p.shortcut_probability)
        rep = int(not sc and rng.random() < p.repeat_probability)
        ov = int(not sc and rng.random() < p.overlap_probability)
        return B.TransitionSample(interval_ms=float(self.a_dd[i_d]), hold_ms=float(self.a_ht[i_h]),
                                  correction=corr, shortcut=sc, repeat=rep, overlap=ov)


def generate_events(session_id: str, p: HumanPolicy, donors: Donors, keys: int, seed: int):
    """Raw events, built like baseline_attack_generator._generate_events with a policy-driven sampler."""
    B = donors.B
    rng = np.random.default_rng(seed)
    events, active, recent = [], {}, []
    cursor = 1_000_000_000
    for i in range(keys):
        q = min((i * 4) // keys, 3)
        s = donors.sample(p, rng, q)
        # pause weight: < 1 drops pauses (redraw once), > 1 inserts extra pauses from the donor
        if s.interval_ms >= PAUSE_MS and rng.random() > min(1.0, p.pause_weight):
            s2 = donors.sample(p, rng, q)
            s = s2 if s2.interval_ms < PAUSE_MS else replace(s, interval_ms=PAUSE_MS - 1.0)
        elif s.interval_ms < PAUSE_MS and p.pause_weight > 1.0 and rng.random() < 0.08 * (p.pause_weight - 1.0):
            s = replace(s, interval_ms=float(PAUSE_MS + rng.exponential(400.0)))
        interval = max(4.0, s.interval_ms * p.dd_scale)
        hold = max(2.0, s.hold_ms * p.ht_scale)
        if s.shortcut:
            hold = min(hold, max(2.0, interval - 2.0))
        elif s.overlap:
            hold = max(hold, interval * 1.05)
        elif hold >= interval and p.family != "n10_empirical":
            hold = max(2.0, interval * 0.95)
        active = {k: r for k, r in active.items() if r > cursor}
        vkey = B._choose_vkey(rng=rng, correction=bool(s.correction), active_until_ns=active, cursor_ns=cursor,
                              recent_keys=recent)
        press = int(cursor)
        hold_ns = max(2_000_000, int(hold * 1_000_000))
        up = press + hold_ns
        if s.shortcut and vkey not in {8, 13, 32}:
            ctrl = 162
            mdown, mup = max(0, press - 1_000_000), up + 1_000_000
            events += [B._make_event(session_id=session_id, timestamp_ns=mdown, vkey=ctrl, action="down"),
                       B._make_event(session_id=session_id, timestamp_ns=press, vkey=vkey, action="down"),
                       B._make_event(session_id=session_id, timestamp_ns=up, vkey=vkey, action="up"),
                       B._make_event(session_id=session_id, timestamp_ns=mup, vkey=ctrl, action="up")]
            active[vkey], active[ctrl] = up, mup
        else:
            events.append(B._make_event(session_id=session_id, timestamp_ns=press, vkey=vkey, action="down"))
            if s.repeat:
                rt = press + max(1_000_000, hold_ns // 2)
                if rt < up:
                    events.append(B._make_event(session_id=session_id, timestamp_ns=rt, vkey=vkey, action="down"))
            events.append(B._make_event(session_id=session_id, timestamp_ns=up, vkey=vkey, action="up"))
            active[vkey] = up
        recent.append(vkey)
        cursor += int(interval * 1_000_000)
    ordered = sorted(events, key=lambda e: (e.timestamp_ns, 0 if e.action == "up" else 1, e.vkey))
    return tuple(replace(e, raw_event_index=k) for k, e in enumerate(ordered))
