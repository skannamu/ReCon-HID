#!/usr/bin/env python3
"""R12 step 2 (2026-12-10; design r12/R12_DESIGN_V2_FROZEN_KO.md): build the physical-replay kit.

Inputs: E4_RECOVERED.json of the ten designated splits (r12/e4_recover.py; every check must have passed).
Outputs (--out, must not exist): SESSION_PLAN.csv, SCHEDULES.csv, firmware profile R12_TIMING_REPLAY
(profile.c, replay_timing.h, CMAKE_LINE.txt) and E4_RECOVERED_SUMMARY.csv. Deterministic: same inputs, same bytes.
Every schedule is checked with a Python copy of the firmware's validate_plan (shared/rh_runtime.c)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from d4.sbu_common import PAYLOADS  # noqa: E402

N_KEYS = 200
MAX_US = 300_000_000
SEED_BASE = 2_612_100_000          # numpy session RNG: default_rng([SEED_BASE, session_number])
ORDER_SEED = 2_612_199_999         # recording order
FW_SEED_BASE = 1_200_000           # firmware RUN seed = FW_SEED_BASE + session_number
T_DELAYS = (0, 10, 20, 50, 100, 150, 200)
T_JITTERS = (0, 50)
LO = np.array([0.0, 0.0, 3.0, 0.0])
HI = np.array([400.0, 200.0, 150.0, 60.0])
PROFILE = "R12_TIMING_REPLAY"
SPLITS = ("test_p001__cal_p003", "test_p003__cal_p004", "test_p004__cal_p005", "test_p005__cal_p006",
          "test_p006__cal_p011", "test_p011__cal_p012", "test_p012__cal_p013", "test_p013__cal_p014",
          "test_p014__cal_p015", "test_p015__cal_p001")


def letters(rng):
    order = rng.permutation(len(PAYLOADS))
    out, i = [], 0
    while len(out) < N_KEYS:
        for c in PAYLOADS[order[i % len(order)]]:
            if c.isascii() and c.isalpha():
                out.append(c.lower())
                if len(out) == N_KEYS:
                    break
        i += 1
    return out


def schedule(chars, steps_ms, holds_ms):
    """chars, per-key step (ms, before the key) and hold (ms) -> list of [letter, down_us, up_us], first down = 0."""
    t, st = 0.0, []
    for k, (c, s, h) in enumerate(zip(chars, steps_ms, holds_ms)):
        t += 0.0 if k == 0 else s
        d = int(round(t * 1000))
        st.append([c, d, d + int(round(h * 1000))])
    for i in range(len(st)):  # a key cannot be pressed again while it is down: release 1 ms before (as E4)
        for k in range(i + 1, len(st)):
            if st[k][1] >= st[i][2]:
                break
            if st[k][0] == st[i][0]:
                st[i][2] = max(st[k][1] - 1000, st[i][1] + 1000)
                break
    return st


def gen_t(rng, delay, jit):
    base = float(rng.uniform(4.0, 12.0))
    hold = float(rng.uniform(3.0, 12.0))
    chars = letters(rng)
    steps = [base + delay + (float(rng.uniform(0, jit)) if jit > 0 else 0.0) for _ in chars]
    return schedule(chars, steps, [hold] * N_KEYS), dict(base_ms=base, delay_ms=delay, jitter_ms=jit, hold_ms=hold,
                                                          hold_jitter_ms=0.0)


def gen_e(rng, u):
    d, j, h, hj = LO + (HI - LO) * np.clip(np.asarray(u), 0, 1)
    base = float(rng.uniform(4.0, 12.0))
    chars = letters(rng)
    steps, holds = [], []
    for _ in chars:  # same draw order as r10/tool_cem.strokes_for
        steps.append(base + d + (float(rng.uniform(0, j)) if j > 0 else 0.0))
        holds.append(h + (float(rng.uniform(0, hj)) if hj > 0 else 0.0))
    return schedule(chars, steps, holds), dict(base_ms=base, delay_ms=float(d), jitter_ms=float(j), hold_ms=float(h),
                                               hold_jitter_ms=float(hj))


def hid(c):
    return 4 + ord(c) - ord("a")


def validate_plan(st):
    """Python copy of validate_plan in shared/rh_runtime.c; returns (ok, max concurrent others at a press)."""
    prev, mc = 0, 0
    for i, (c, d, u) in enumerate(st):
        if not 1 <= hid(c) <= 101 or d >= u or u > MAX_US or (i > 0 and d <= prev):
            return False, mc
        prev = d
        conc = 0
        for j in range(i):
            if st[j][2] > d:
                conc += 1
                if st[j][0] == c:
                    return False, mc
        mc = max(mc, conc)
        if conc >= 6:
            return False, mc
    return True, mc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recovered", required=True, help="R12/E4_RECOVER directory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if out.exists():
        sys.exit(f"exists: {out}")
    rec = {}
    for s in SPLITS:
        r = json.load(open(Path(a.recovered) / s / "E4_RECOVERED.json"))
        if not r["reproduced"]:
            sys.exit(f"E4 not reproduced on {s}")
        rec[s] = r

    sessions = []  # creation order defines session_number
    for rep in (1, 2):
        for d in T_DELAYS:
            for j in T_JITTERS:
                sessions.append(dict(arm="T", code=f"R12_T_d{d:03d}_j{j:02d}_r{rep}", spec=("T", d, j)))
    for arm, tag in (("E_GG", "GG"), ("E_TG", "T_G")):
        for s in SPLITS:
            for si in (0, 1):
                p = s.split("__")[0].replace("test_", "")
                sessions.append(dict(arm=arm, code=f"R12_{arm.replace('_', '')}_{p}_s{si}", spec=("E", s, tag, si)))
    plan, sched_rows, summary = [], [], []
    for n, ss in enumerate(sessions, start=1):
        if ss["spec"][0] == "T":
            rng = np.random.default_rng([SEED_BASE, n])
            st, par = gen_t(rng, *ss["spec"][1:])
            extra = dict(split="", target="", attacker_seed="", fresh_index="", fresh_u="",
                         original_session_max="", original_evades_m0="", threshold_m0="")
            ok, mc = validate_plan(st)
        else:
            _, s, tag, si = ss["spec"]
            T = rec[s]["targets"][tag]
            S = T["seeds"][str(si)]
            for k, u in enumerate(S["fresh_u"]):
                rng = np.random.default_rng([SEED_BASE, n])
                st, par = gen_e(rng, u)
                ok, mc = validate_plan(st)
                if ok:
                    break
            extra = dict(split=s, target=f"{tag}/random_forest", attacker_seed=S["attacker_seed"], fresh_index=k,
                         fresh_u=" ".join(f"{x:.10f}" for x in u), original_session_max=S["fresh_session_max"][k],
                         original_evades_m0=int(S["fresh_evades_m0"][k]), threshold_m0=T["threshold_m0"])
        if not ok:
            sys.exit(f"no valid schedule for {ss['code']}")
        phase = float(np.random.default_rng([SEED_BASE, n, 4]).uniform(0, 4.0))
        h = hashlib.sha256("\n".join(f"{c},{d},{u}" for c, d, u in st).encode()).hexdigest()
        holds = np.array([u - d for _, d, u in st]) / 1000
        plan.append(dict(session_number=n, session_code=ss["code"], arm=ss["arm"], fw_seed=FW_SEED_BASE + n,
                         numpy_seed=f"{SEED_BASE}/{n}", **{k: round(v, 6) for k, v in par.items()}, **extra,
                         quant_phase_ms=round(phase, 6), duration_s=round(st[-1][2] / 1e6, 3),
                         hold_ms_min=round(float(holds.min()), 3), hold_ms_max=round(float(holds.max()), 3),
                         max_concurrent_at_press=mc, schedule_sha256=h))
        for i, (c, d, u) in enumerate(st):
            sched_rows.append(dict(session_code=ss["code"], idx=i, letter=c, hid_usage=hid(c), vk=0x41 + ord(c) - 97,
                                   down_us=d, up_us=u))
    order = np.random.default_rng(ORDER_SEED).permutation(len(plan))
    for pos, i in enumerate(order, start=1):
        plan[i]["record_order"] = pos
    plan.sort(key=lambda r: r["record_order"])
    for s in SPLITS:
        for tag in ("GG", "T_G"):
            for si in ("0", "1"):
                S = rec[s]["targets"][tag]["seeds"][si]
                summary.append(dict(split=s, target=tag, attacker_seed=S["attacker_seed"],
                                    **{f"mu_{k}": round(v, 6) for k, v in S["mu_params"].items()},
                                    **{f"sigma_u_{k}": round(v, 6) for k, v in
                                       zip(("delay", "jitter", "hold", "hold_jitter"), S["sigma_u"])},
                                    fresh_full_evasion_m0=float(np.mean(S["fresh_evades_m0"])),
                                    stored_full_evasion_m0=S["stored_full_evasion_m0"],
                                    check_mu_equal=S["check_mu_equal"],
                                    check_session_max_equal=S["check_session_max_equal"]))

    out.mkdir(parents=True)
    (out / "firmware/r12_timing_replay").mkdir(parents=True)

    def wcsv(p, rows):
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    cols = ["record_order"] + [k for k in plan[0] if k != "record_order"]
    wcsv(out / "SESSION_PLAN.csv", [{k: r[k] for k in cols} for r in plan])
    wcsv(out / "SCHEDULES.csv", sched_rows)
    wcsv(out / "E4_RECOVERED_SUMMARY.csv", summary)

    by = {}
    for r in sched_rows:
        by.setdefault(r["session_code"], []).append(r)
    lines = ["/* R12 physical timing replay kit v1 (design r12/R12_DESIGN_V2_FROZEN_KO.md). Generated by",
             "   jisa_v2_code/r12/make_kit.py; do not edit. Letters a-z only; no participant data. */",
             "#ifndef RH_R12_TIMING_H", "#define RH_R12_TIMING_H",
             f"#define RH_REPLAY_TRACE_COUNT {len(plan)}u",
             "typedef struct { uint32_t seed; rh_key keys[RH_KEY_COUNT]; } rh_replay_trace;",
             "static const rh_replay_trace rh_replays[RH_REPLAY_TRACE_COUNT] = {"]
    for r in sorted(plan, key=lambda r: r["session_number"]):
        lines.append(f"    {{{r['fw_seed']}u, {{ /* {r['session_code']} */")
        for k in by[r["session_code"]]:
            lines.append(f"        {{{k['hid_usage']}u,{k['down_us']}u,{k['up_us']}u}},")
        lines.append("    }},")
    lines += ["};", "#endif", ""]
    th = "\n".join(lines)
    (out / "firmware/r12_timing_replay/replay_timing.h").write_text(th)
    status = "R12_KIT_V1_" + hashlib.sha256(th.encode()).hexdigest()[:12].upper()
    (out / "firmware/r12_timing_replay/profile.c").write_text(
        '#include "rh_profile.h"\n#include <string.h>\n#include "replay_timing.h"\n'
        f'const char *rh_profile_name(void) {{ return "{PROFILE}"; }}\n'
        f'const char *rh_profile_data_status(void) {{ return "{status}"; }}\n'
        "bool rh_generate(rh_key out[RH_KEY_COUNT], uint32_t seed) {\n"
        "    for (unsigned i=0; i<RH_REPLAY_TRACE_COUNT; ++i) {\n"
        "        if (rh_replays[i].seed == seed) {\n"
        "            memcpy(out, rh_replays[i].keys, sizeof(rh_replays[i].keys));\n"
        "            return true;\n        }\n    }\n    return false;\n}\n")
    (out / "firmware/CMAKE_LINE.txt").write_text(
        "# append to projects/reconhid_hid_lab/phase3_profiles/CMakeLists.txt\n"
        "reconhid_add_profile(reconhid_r12_timing_replay r12_timing_replay)\n")
    (out / "DATA_STATUS.txt").write_text(status + "\n")
    print(json.dumps(dict(sessions=len(plan), status=status,
                          arms={a_: sum(r["arm"] == a_ for r in plan) for a_ in ("T", "E_GG", "E_TG")},
                          fallback=[r["session_code"] for r in plan if r["fresh_index"] not in ("", 0)],
                          max_duration_s=max(r["duration_s"] for r in plan),
                          total_minutes=round(sum(r["duration_s"] for r in plan) / 60, 1),
                          max_concurrent=max(r["max_concurrent_at_press"] for r in plan)), indent=1))


if __name__ == "__main__":
    main()
