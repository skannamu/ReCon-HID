#!/usr/bin/env python3
"""R12: build feature windows for the physical sessions and their twins (design R12 v2 §4).

Three sets of one session per valid R12 session, all written with the same session writer as every
generated attack (d1.common.write_session: vkey, press ns, release ns -> raw events -> states -> windows):
  phys    host Raw Input times of the captured session (R12_KEYS.csv host_down_ns / host_up_ns)
  twin    the commanded schedule itself (cmd_down_us / cmd_up_us)
  twin4   descriptive: commanded times rounded up to the 4 ms host grid with the session phase phi from the
          plan, t' = phi + 4 ms * ceil((t - phi) / 4 ms); a hold that rounds to zero becomes one 4 ms tick
All sets start at 1 s; features use only differences. Output: <out>/{phys,twin,twin4}/<session>/... and
WINDOW_MANIFEST.jsonl (set, session_code, session_id, window_path, window_sha256)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from d1.common import write_session  # noqa: E402
from transfer import runner as R  # noqa: E402

KIT = Path("/home/js/ReCon-HID/workspace/working/r12/kit_v1")
T0 = 1_000_000_000
TICK = 4.0


def up4(t_ms, phi):
    return phi + TICK * math.ceil((t_ms - phi) / TICK - 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intake", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    R.need(not (out / "DONE").exists(), "windows already built")
    intake = Path(a.intake).resolve()
    R.need((intake / "DONE").exists(), "intake not done")
    plan = {r["session_code"]: r for r in csv.DictReader(open(KIT / "SESSION_PLAN.csv", encoding="utf-8-sig"))}
    keys = {}
    for r in csv.DictReader(open(intake / "R12_KEYS.csv", encoding="utf-8")):
        keys.setdefault(r["session_code"], []).append(r)
    man, problems = [], []
    for code in sorted(keys, key=lambda c: int(plan[c]["record_order"])):
        ks = sorted(keys[code], key=lambda r: int(r["idx"]))
        R.need(len(ks) == 200, f"{code}: {len(ks)} keys")
        phi = float(plan[code]["quant_phase_ms"])
        sets = {
            "phys": [(int(k["vk"]), T0 + int(k["host_down_ns"]), T0 + int(k["host_up_ns"])) for k in ks],
            "twin": [(int(k["vk"]), T0 + 1000 * int(k["cmd_down_us"]), T0 + 1000 * int(k["cmd_up_us"])) for k in ks],
        }
        t4 = []
        for k in ks:
            d = up4(int(k["cmd_down_us"]) / 1000, phi)
            u = up4(int(k["cmd_up_us"]) / 1000, phi)
            if u <= d:
                u = d + TICK
            t4.append((int(k["vk"]), T0 + int(round(d * 1e6)), T0 + int(round(u * 1e6))))
        sets["twin4"] = t4
        for name, st in sets.items():
            sid = f"r12_{name}_{code}"
            try:
                rec = write_session(out / name, sid, st, scenario=f"r12_{name}", input_source="r12_timing_replay",
                                    metadata=dict(session_code=code, arm=plan[code]["arm"], set=name))
            except ValueError as e:
                problems.append(dict(set=name, session_code=code, error=str(e)[:300]))
                continue
            wp = Path(rec["window_path"])
            man.append(dict(set=name, session_code=code, arm=plan[code]["arm"], session_id=sid,
                            window_path=str(wp), window_sha256=R.sha(wp)))
    with open(out / "WINDOW_MANIFEST.jsonl", "w", encoding="utf-8") as f:
        for m in man:
            f.write(json.dumps(m) + "\n")
    R.atomic_json(out / "BUILD_RECEIPT.json", dict(intake=str(intake), sessions=len(keys), windows_files=len(man),
                                                  problems=problems, builder_sha256=R.sha(Path(__file__)),
                                                  finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("BUILD_DONE files", len(man), "problems", len(problems))
    for p in problems:
        print("problem", p)


if __name__ == "__main__":
    main()
