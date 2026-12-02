#!/usr/bin/env python3
"""R9b rerun of E2-v2 with score saving (imports drafts/r9b/human_space_scores.py instead of e.human_space).
R8 E2-v2: the E2 external human-timing attacker (e/human_space.py, unchanged search, budget and
ranking) with the policy space extended by contiguous block bootstrap of the imitated SBU user's
own (HT, DD) sequence, block length L in {5, 10, 25} (gens block5/block10/block25), next to the
i.i.d. histogram/nshist generators. Run through drafts/r8/run_e_v2.py-style redirection:
  human_space_v2.py --models-root <dir> <human_space args...>"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code")
sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/drafts/r9b")
import human_space_scores as H  # noqa: E402

GENS = ["histogram", "nshist", "block5", "block10", "block25"]
V2_ARM = {"spec__V2_rf_ext_G": "V2_G", "spec__V2_rf_ext_R": "V2_R", "spec__V2_smix_ext": "SMIX_V2",
          "spec__H_V2": "H_V2", "spec__V2_gru_old_G": "GRUOLD_G", "spec__V2_gru_old_R": "GRUOLD_R"}


class SpaceV2(H.Space):
    def random_policy(self, rng):
        return dict(gen=str(rng.choice(GENS)), user=int(rng.integers(self.n)),
                    ht_scale=float(np.exp(rng.normal(0, H.MUT))), dd_scale=float(np.exp(rng.normal(0, H.MUT))))

    def mutate(self, p, rng):
        c = dict(p)
        c["ht_scale"] = float(np.clip(p["ht_scale"] * np.exp(rng.normal(0, H.MUT)), 0.25, 4.0))
        c["dd_scale"] = float(np.clip(p["dd_scale"] * np.exp(rng.normal(0, H.MUT)), 0.25, 4.0))
        if rng.random() < 0.25:
            c["user"] = int(rng.integers(self.n))
        if rng.random() < 0.10:
            c["gen"] = str(rng.choice([g for g in GENS if g != p["gen"]]))
        return c

    def session(self, p, rng):
        if not p["gen"].startswith("block"):
            return super().session(p, rng)
        L = int(p["gen"][5:])
        s = int(rng.integers(len(self.off) - 1))
        seq = self.src[self.off[s]: self.off[s + 1]]
        st = int(rng.integers(0, len(seq) - H.KEYS + 1))
        vks = seq[st: st + H.KEYS]
        ht, dd, _ = self.u[p["user"]]
        hts, dds = [], []
        while len(hts) < H.KEYS:
            b = int(rng.integers(0, len(ht) - L + 1))
            hts += list(ht[b:b + L])
            dds += list(dd[b:b + L])
        hts, dds = np.array(hts[:H.KEYS]), np.array(dds[:H.KEYS])
        return H.timeline(vks, hts * p["ht_scale"], dds * p["dd_scale"])


def main():
    args = sys.argv[1:]
    i = args.index("--models-root")
    H.B_MAIN = Path(args[i + 1])
    del args[i:i + 2]
    H.ARM.update(V2_ARM)
    H.Space = SpaceV2
    sys.argv = ["e/human_space.py"] + args
    H.main()


if __name__ == "__main__":
    main()
