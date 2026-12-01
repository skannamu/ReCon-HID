"""X6 (2026-12-02, post hoc, exploratory; pre-registered in working/LOG.md): injector-tool policy family.

One family, 'tool_cmd', whose policy is the four timing controls of a commodity injector, exactly the space
of the E4 outside optimiser (r10/tool_cem.py): u in [0,1]^4 -> per-character delay 0-400 ms, uniform jitter
maximum 0-200 ms, key hold 3-150 ms, uniform hold jitter 0-60 ms; report spacing 4-12 ms per session;
command-like payloads with Shift chords (d4.sbu_common.payload_chars). Base policy: u uniform in the unit
cube. Mutation: Gaussian step in the unit cube with sd = mutation strength, clipped to [0,1]."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from d4 import sbu_common as S

FAMILY = "tool_cmd"
LO = np.array([0.0, 0.0, 3.0, 0.0])
HI = np.array([400.0, 200.0, 150.0, 60.0])


@dataclass(frozen=True)
class ToolPolicy:
    u: tuple
    family: str = FAMILY

    def to_dict(self):
        return dict(family=self.family, kind="tool", u=[float(x) for x in self.u],
                    **{k: float(v) for k, v in zip(("delay_ms", "jitter_ms", "hold_ms", "hold_jitter_ms"), self.params())})

    def params(self):
        return LO + (HI - LO) * np.clip(np.asarray(self.u, dtype=float), 0.0, 1.0)


def base_policy(rng) -> ToolPolicy:
    return ToolPolicy(u=tuple(float(x) for x in rng.uniform(0.0, 1.0, 4)))


def mutate(p: ToolPolicy, *, rng, strength: float) -> ToolPolicy:
    u = np.clip(np.asarray(p.u, dtype=float) + rng.normal(0.0, strength, 4), 0.0, 1.0)
    return ToolPolicy(u=tuple(float(x) for x in u))


def strokes(p: ToolPolicy, keys: int, seed: int):
    """Same construction as r10/tool_cem.strokes_for, with `keys` logical characters."""
    rng = np.random.default_rng(seed)
    d, j, h, hj = p.params()
    base = float(rng.uniform(4.0, 12.0))
    st, t = [], 1_000 * S.MS
    for vk, sh in S.payload_chars(rng, keys=keys):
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
