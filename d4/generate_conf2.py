#!/usr/bin/env python3
"""Phase R confirmatory A_conf2 generation (run once, only after the D0-v2 freeze).

Checks: clean repository; tags R0_DESIGN_FROZEN and D0V2_FROZEN present; the D0-v2 protocol equals
its tagged version and is frozen; every generator file hash equals the hash frozen in R0_DESIGN_V1
(generators were frozen before loop v2 was written); sha256(str(master_seed)) equals the commitment
made in R0. Set seeds: NB = m+1, NH = m+2, NG = m+3, NT = m+4, KX1 = m+5, KX2 = m+6.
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

R0 = CODE_ROOT / "protocols/R0_DESIGN_V1.json"
D0V2 = CODE_ROOT / "protocols/CONFIRMATORY_PROTOCOL_V2.json"
SETS = {
    "NB": ("d4/conf2_novel.py", 1, ["--family", "sbu_block", "--sessions", "48"]),
    "NH": ("d4/conf2_novel.py", 2, ["--family", "hmm_ar", "--sessions", "48"]),
    "NG": ("d4/conf2_novel.py", 3, ["--family", "gru_learned", "--sessions", "48"]),
    "NT": ("d4/conf2_novel.py", 4, ["--family", "tool_timing", "--sessions", "48"]),
    "KX1": ("d4/conf2_known.py", 5, ["--per-cell", "1"]),
    "KX2": ("d1/x2_quack_sbu.py", 6, ["--per-gen", "12"]),
}


def git(*args):
    return subprocess.run(["git", "-C", str(CODE_ROOT), *args], check=True, capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master-seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R.need(not git("status", "--porcelain").strip(), "repository dirty")
    for tag, path in (("R0_DESIGN_FROZEN", R0), ("D0V2_FROZEN", D0V2)):
        R.need(tag in git("tag", "--list", tag).split(), f"tag {tag} missing")
        frozen = git("show", f"{tag}:protocols/{path.name}")
        R.need(hashlib.sha256(frozen.encode()).hexdigest() == R.sha(path), f"{path.name} differs from tag {tag}")
    r0 = json.loads(R0.read_text())
    d0 = json.loads(D0V2.read_text())
    R.need(d0["status"] == "frozen", "D0-v2 not frozen")
    R.need(hashlib.sha256(str(a.master_seed).encode()).hexdigest() == r0["a_conf2"]["master_seed_sha256"],
           "master seed does not match the R0 commitment")
    R.need(a.master_seed >= 3_000_000_000, "master seed band")
    for rel, sh in r0["a_conf2"]["generator_sha256"].items():
        R.need(R.sha(CODE_ROOT / rel) == sh, f"generator changed since R0 freeze: {rel}")
    out = Path(a.out).resolve()
    R.need(R.within(out, R.V2_OUT_ROOT), "out outside V2 root")
    R.need(not out.exists(), "A_conf2 output exists: generation runs once")
    out.mkdir(parents=True)
    summaries, windows = {}, []
    for name, (script, off, extra) in SETS.items():
        seed = a.master_seed + off
        cmd = [sys.executable, str(CODE_ROOT / script), "--seed", str(seed), "--out", str(out / name),
               "--confirmatory", *extra]
        res = subprocess.run(cmd, capture_output=True, text=True)
        (out / f"{name}.log").write_text(res.stdout + res.stderr)
        R.need(res.returncode == 0, f"{name} generation failed (see {name}.log)")
        tag = "X2" if name == "KX2" else name
        summ = json.loads((out / name / f"{tag}_SUMMARY.json").read_text())
        summaries[name] = summ
        for line in (out / name / f"{tag}_MANIFEST.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                windows.append(dict(set=name, session_id=r["session_id"], scenario=r.get("scenario", r.get("family")),
                                    window_path=r["window_path"], window_sha256=r["window_sha256"],
                                    window_count=int(r["window_count"])))
    for w in windows:
        R.need(R.sha(Path(w["window_path"])) == w["window_sha256"], "window hash mismatch")
    manifest = dict(protocol_sha256=R.sha(D0V2), r0_sha256=R.sha(R0), master_seed=a.master_seed,
                    set_seeds={k: a.master_seed + v[1] for k, v in SETS.items()}, windows=windows)
    R.atomic_json(out / "A_CONF2_MANIFEST.json", manifest)
    receipt = dict(protocol_sha256=R.sha(D0V2), r0_sha256=R.sha(R0), git_head=git("rev-parse", "HEAD").strip(),
                   manifest_sha256=R.sha(out / "A_CONF2_MANIFEST.json"),
                   sets={k: dict(sessions=v["sessions"], windows=v["windows"]) for k, v in summaries.items()},
                   summaries=summaries, created=R.now_iso())
    R.atomic_json(out / "A_CONF2_RECEIPT.json", receipt)
    print(json.dumps(receipt["sets"]))


if __name__ == "__main__":
    main()
