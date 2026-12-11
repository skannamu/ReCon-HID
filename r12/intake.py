#!/usr/bin/env python3
"""R12 intake (design R12 v2 §9 step 4; addenda 1-2). Read-only on the upload; writes only under --out.

Checks the lab upload bundle against the frozen kit and writes, for every PASS session, the commanded
schedule, the device log and the host Raw Input keystrokes in one table:
  bundle      sha256 == the .sha256 file; safe extraction (no absolute or '..' members)
  build       BUILD_INFO.json: 68 schedules verified, UF2 sha256 == UF2_SHA256.txt; runner and converter hashes
  run log     every row's package exists with the logged sha256; exactly one PASS per planned session
  package     RUN_DESCRIPTOR (session code, profile, seed, kit status, collector / runner / UF2 hashes, PASS)
              device CDC: BEGIN with the planned seed, DONE ...,200,...,DROPPED=0, 400 unique events whose usage
              and due time equal the schedule (us, relative to the first key)
              host raw: 200 down + 200 up, key order (vkey) == schedule, every key released after its press
Design §7: a session whose host key order or usage differs from the command is reported invalid (kept out)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter, deque
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

KIT = Path("/home/js/ReCon-HID/workspace/working/r12/kit_v1")
PROFILE, KIT_STATUS = "R12_TIMING_REPLAY", "R12_KIT_V1_1D7B1878B206"
COLLECTOR_SHA256 = "b93cd2137f69e24284918014924e3ed0e0be85d5c210e88465f6bb243989c419"
RUNNER_SHA256 = "e5d62ca92b0af98f44805c994307541c7d8fadec9eb77233c1e23fc3bce90d80"
CONVERTER_SHA256 = "ebdceb186deb55ec98c47b2f4690ef34fc82b890025aec047226c78a1c96e817"
EVENT_RE = re.compile(r"^EVENT,\d+,(\d+),(DOWN|UP),(\d+),(\d+),(\d+)$")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def need(c, msg):
    if not c:
        raise SystemExit("INTAKE_FAIL: " + msg)


def rcsv(b: bytes):
    return list(csv.DictReader(io.TextIOWrapper(io.BytesIO(b), encoding="utf-8-sig", newline="")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    up = Path(a.upload).resolve()
    out = Path(a.out).resolve()
    need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    need(not (out / "DONE").exists(), "intake already done")
    out.mkdir(parents=True, exist_ok=True)

    # ---- bundle
    raw_zip = up.read_bytes()
    h = sha_bytes(raw_zip)
    side = up.with_name(up.name + ".sha256")
    need(side.exists() and side.read_text().split()[0].lower() == h, "bundle sha256 differs from its .sha256 file")
    z = zipfile.ZipFile(io.BytesIO(raw_zip))
    names = z.namelist()
    need(all(not n.startswith(("/", "\\")) and ".." not in Path(n).parts and ":" not in n for n in names),
         "unsafe member path")
    top = {n for n in names if "/" not in n}
    for f in ("R12_RUN_LOG.csv", "UF2_SHA256.txt", "BUILD_INFO.json", "r12_auto_v1_2.py", "elf2uf2_rp2350.py"):
        need(f in top, f"missing {f}")
    need(sha_bytes(z.read("r12_auto_v1_2.py")) == RUNNER_SHA256, "runner hash")
    need(sha_bytes(z.read("elf2uf2_rp2350.py")) == CONVERTER_SHA256, "converter hash")
    build = json.loads(z.read("BUILD_INFO.json"))
    uf2_sha = z.read("UF2_SHA256.txt").decode().strip()
    need(build.get("schedules_verified") == 68 and build.get("uf2_sha256") == uf2_sha, "BUILD_INFO")

    # ---- kit
    plan = {r["session_code"]: r for r in csv.DictReader(open(KIT / "SESSION_PLAN.csv", encoding="utf-8-sig"))}
    sched = {}
    for r in csv.DictReader(open(KIT / "SCHEDULES.csv", encoding="utf-8-sig")):
        sched.setdefault(r["session_code"], []).append(r)
    need(len(plan) == 68 and set(sched) == set(plan), "kit plan/schedule")
    for k in sched:
        sched[k].sort(key=lambda r: int(r["idx"]))
        need([int(r["idx"]) for r in sched[k]] == list(range(200)), f"schedule idx {k}")

    # ---- run log and packages
    log = rcsv(z.read("R12_RUN_LOG.csv"))
    attempts = Counter(r["session_code"] for r in log)
    passes = [r for r in log if r["status"] == "PASS"]
    need(len(passes) == len({r["session_code"] for r in passes}), "more than one PASS for a session")
    need({r["session_code"] for r in passes} <= set(plan), "unknown session code")
    fails = []
    for r in log:
        p = f"packages/{r['package']}"
        if r["package"]:
            need(p in names and sha_bytes(z.read(p)) == r["package_sha256"], f"package hash {r['package']}")
        if r["status"] != "PASS":
            fails.append(dict(session_code=r["session_code"], attempt=r["attempt"], status=r["status"],
                              reason=r["reason"]))

    rows, sess_rows, invalid = [], [], []
    for r in sorted(passes, key=lambda r: int(r["record_order"])):
        code = r["session_code"]
        pl, sc = plan[code], sched[code]
        pk = zipfile.ZipFile(io.BytesIO(z.read(f"packages/{r['package']}")))
        pn = pk.namelist()
        d = json.loads(pk.read("RUN_DESCRIPTOR.json"))
        need(d["session_code"] == code and d["profile"] == PROFILE and int(d["fw_seed"]) == int(pl["fw_seed"])
             and d["kit_status"] == KIT_STATUS and d["collector_sha256"] == COLLECTOR_SHA256
             and d["runner_sha256"] == RUNNER_SHA256 and d["uf2_sha256"] == uf2_sha and d["status"] == "PASS",
             f"descriptor {code}")
        cdc = rcsv(pk.read("device_cdc.csv"))
        msgs = [x["device_message"] for x in cdc]
        begin = [m for m in msgs if m.startswith("BEGIN,")]
        done = [m for m in msgs if m.startswith("DONE,")]
        need(len(begin) == 1 and f",{PROFILE},SEED={pl['fw_seed']}," in begin[0], f"BEGIN {code}")
        need(len(done) == 1 and re.match(r"^DONE,\d+,200,\d+,DROPPED=0$", done[0]), f"DONE {code}")
        at = int(begin[0].rsplit("AT=", 1)[1])
        ev = {}
        for m in msgs:
            mm = EVENT_RE.match(m)
            if mm:
                k = (int(mm.group(1)), mm.group(2))
                need(k not in ev and 0 <= k[0] < 200, f"duplicate event {code} {k}")
                ev[k] = (int(mm.group(3)), int(mm.group(4)), int(mm.group(5)))
        need(len(ev) == 400, f"{code}: {len(ev)} events")
        for i, s in enumerate(sc):
            need(ev[(i, "DOWN")][1:] == (int(s["hid_usage"]), int(s["down_us"])), f"{code} key {i} DOWN")
            need(ev[(i, "UP")][1:] == (int(s["hid_usage"]), int(s["up_us"])), f"{code} key {i} UP")
        # host raw: pair presses and releases per vkey in order
        rawp = [n for n in pn if n.endswith("raw/raw.csv")]
        need(len(rawp) == 1, f"{code}: raw.csv")
        raw = rcsv(pk.read(rawp[0]))
        n_down = sum(x["action"] == "down" for x in raw)
        n_up = sum(x["action"] == "up" for x in raw)
        open_, keys = {}, []
        ok = n_down == 200 and n_up == 200
        for x in raw:
            vk, t = int(x["vkey"]), int(x["timestamp_ns"])
            if x["action"] == "down":
                open_.setdefault(vk, deque()).append(len(keys))
                keys.append([vk, t, None])
            elif open_.get(vk):
                keys[open_[vk].popleft()][2] = t
            else:
                ok = False
        why = ""
        if not ok or len(keys) != 200 or any(k[2] is None or k[2] < k[1] for k in keys):
            why = "host down/up pairing"
        elif [k[0] for k in keys] != [int(s["vk"]) for s in sc]:
            why = "host key order differs from the schedule"
        if why:
            invalid.append(dict(session_code=code, reason=why))
            continue
        t0 = keys[0][1]
        for i, (s, k) in enumerate(zip(sc, keys)):
            rows.append(dict(session_code=code, idx=i, vk=int(s["vk"]), cmd_down_us=int(s["down_us"]),
                             cmd_up_us=int(s["up_us"]), dev_down_us=ev[(i, "DOWN")][0] - at,
                             dev_up_us=ev[(i, "UP")][0] - at, host_down_ns=k[1] - t0, host_up_ns=k[2] - t0))
        sess_rows.append(dict(record_order=int(r["record_order"]), session_code=code, arm=pl["arm"],
                              attempts=attempts[code], package_sha256=r["package_sha256"],
                              cdc_sha256=r["cdc_sha256"], sink_text_match=r["sink_text_match"]))
    missing = sorted(set(plan) - {s["session_code"] for s in sess_rows} - {i["session_code"] for i in invalid})

    def wcsv(p, rs):
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    wcsv(out / "R12_KEYS.csv", rows)
    wcsv(out / "R12_SESSIONS.csv", sess_rows)
    summary = dict(upload=up.name, upload_sha256=h, uf2_sha256=uf2_sha, uf2_made_by=build.get("uf2_made_by"),
                   elf_sha256=build.get("elf_sha256"), runner_sha256=RUNNER_SHA256,
                   converter_sha256=CONVERTER_SHA256, attempts_total=len(log), sessions_valid=len(sess_rows),
                   sessions_invalid=invalid, sessions_missing=missing, failed_attempts=fails,
                   keys_csv_sha256=R.sha(out / "R12_KEYS.csv"), intake_sha256=R.sha(Path(__file__)),
                   finished=R.now_iso())
    R.atomic_json(out / "INTAKE_SUMMARY.json", summary)
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("failed_attempts",)}, indent=1))
    print("failed attempts:", json.dumps(fails, ensure_ascii=False))


if __name__ == "__main__":
    main()
