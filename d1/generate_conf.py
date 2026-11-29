#!/usr/bin/env python3
"""D1 confirmatory A_conf generation (run once, after the D0 freeze).

Checks: clean repository, tag D0_FROZEN_V1 present, the frozen protocol's generator
script hashes equal the current files, and sha256(str(master_seed)) equals the
protocol's commitment. Set seeds are derived from the master seed as
X1 = m + 1, X2 = m + 2, N = m + 3, R = m + 4. Writes A_CONF_MANIFEST.json listing every
window file (set, scenario, session, sha256) and A_CONF_RECEIPT.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

PROTOCOL = CODE_ROOT / "protocols/CONFIRMATORY_PROTOCOL_V1.json"
TAG = "D0_FROZEN_V1"
SETS = {
    "X1": ("d1/x1_gonzalez.py", 1, []),
    "X2": ("d1/x2_quack_sbu.py", 2, []),
    "N": ("d1/parametric.py", 3, ["--set", "N"]),
    "R": ("d1/parametric.py", 4, ["--set", "R"]),
}


def git(*args):
    return subprocess.run(["git", "-C", str(CODE_ROOT), *args], check=True, capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master-seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R.need(not git("status", "--porcelain").strip(), "repository dirty")
    R.need(TAG in git("tag", "--list", TAG).split(), f"tag {TAG} missing")
    frozen = git("show", f"{TAG}:protocols/CONFIRMATORY_PROTOCOL_V1.json")
    R.need(hashlib.sha256(frozen.encode()).hexdigest() == R.sha(PROTOCOL), "protocol differs from frozen tag")
    proto = json.loads(frozen)
    R.need(proto["status"] == "frozen", "protocol not frozen")
    R.need(hashlib.sha256(str(a.master_seed).encode()).hexdigest() == proto["a_conf"]["master_seed_sha256"],
           "master seed does not match the commitment")
    R.need(a.master_seed >= 3_000_000_000, "master seed band")
    for rel, sh in proto["a_conf"]["generator_sha256"].items():
        R.need(R.sha(CODE_ROOT / rel) == sh, f"generator changed since freeze: {rel}")
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    R.need(not out.exists(), "A_conf output exists: generation runs once")
    out.mkdir(parents=True)
    per = proto["a_conf"]["sessions_args"]
    summaries, windows = {}, []
    for name, (script, off, extra) in SETS.items():
        seed = a.master_seed + off
        cmd = [sys.executable, str(CODE_ROOT / script), "--seed", str(seed), "--out", str(out / name),
               "--confirmatory", *extra, *per.get(name, [])]
        res = subprocess.run(cmd, capture_output=True, text=True)
        (out / f"{name}.log").write_text(res.stdout + res.stderr)
        R.need(res.returncode == 0, f"{name} generation failed (see {name}.log)")
        summ = json.loads((out / name / f"{name}_SUMMARY.json").read_text())
        summaries[name] = summ
        man = out / name / f"{name}_MANIFEST.jsonl"
        for line in man.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            windows.append(dict(set=name, session_id=r["session_id"], scenario=r.get("scenario", r.get("family")),
                                window_path=r["window_path"], window_sha256=r["window_sha256"],
                                window_count=int(r["window_count"])))
    for w in windows:
        R.need(R.sha(Path(w["window_path"])) == w["window_sha256"], "window hash mismatch")
    manifest = dict(protocol_sha256=R.sha(PROTOCOL), master_seed=a.master_seed,
                    set_seeds={k: a.master_seed + v[1] for k, v in SETS.items()}, windows=windows)
    R.atomic_json(out / "A_CONF_MANIFEST.json", manifest)
    receipt = dict(protocol_sha256=R.sha(PROTOCOL), git_head=git("rev-parse", "HEAD").strip(),
                   manifest_sha256=R.sha(out / "A_CONF_MANIFEST.json"),
                   sets={k: dict(sessions=v["sessions"], windows=v["windows"]) for k, v in summaries.items()},
                   summaries=summaries, created=R.now_iso())
    R.atomic_json(out / "A_CONF_RECEIPT.json", receipt)
    print(json.dumps(receipt["sets"]))


if __name__ == "__main__":
    main()
