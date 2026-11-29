"""Freeze the Phase E protocol (E1, E1_decision, E1_Q600, E2) with script hashes."""
import hashlib
import json
from pathlib import Path

CODE = Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


d = json.loads((CODE / "protocols/E_PROTOCOL_DRAFT.json").read_text())
d["runs"]["designated_splits_file"] = "protocols/E_DESIGNATED_SPLITS.txt"
d["runs"]["designated_splits_sha256"] = sha(CODE / "protocols/E_DESIGNATED_SPLITS.txt")
d["runs"]["E2"] = {
    "space": "external human timing (SBU FIT half; attacker uses public data only, no N10): policy = (histogram|nshist, "
             "imitated SBU user, hold scale, press-interval scale); key sequence from SBU SOURCE users",
    "search": "5 rounds x 24 sessions (Q = 120), 8 parents by the recon_adaptive priority, 3 children per parent, "
              "scale mutation exp(N(0, 0.18)) clipped to [0.25, 4], user switch p = 0.25, generator flip p = 0.10; "
              "24 fresh sessions from the final parents (new seed, no mutation)",
    "control": "same budget, random parents (defender-blind), once per split",
    "oracle": "score", "splits": "all 90",
    "note": "designed in this phase (not pre-specified in 2026-11); reported as a secondary adaptive experiment",
}
d["scripts_sha256"] = {f: sha(CODE / f) for f in ("e/adaptive_search.py", "e/human_space.py", "run_splits.sh")}
d["vendored_search_sha256"] = sha(CODE / "vendor/n10_03_code/src/journal_extension/adaptive_attack_search.py")
d["ext_protocol_sha256"] = sha("/data/reconhid_js/paper_final/04_configs/journal_extension_protocol_v1_n10.json")
d["e2_cache_sha256"] = sha("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130/E2_PREP/private/sbu_timing_cache.npz")
d["smoke_note"] = "engineering smokes (1 split x 1 model, E_SMOKE / E2_SMOKE) were run before freezing; not used for decisions"
(CODE / "protocols/E_PROTOCOL_V1.json").write_text(json.dumps(d, indent=2) + "\n")
print(sha(CODE / "protocols/E_PROTOCOL_V1.json"))
