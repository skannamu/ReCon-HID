#!/usr/bin/env python3
"""Build jisa_v2_code/protocols/CONFIRMATORY_PROTOCOL_V1.json (D0 freeze) from the draft
decisions (drafts/D0_PROTOCOL_DRAFT_KO.md + protocols/D1_DESIGN_DRAFT_KO.md), filling every
hash from the files on disk. Writes the master seed to a 0600 private file and only its
sha256 commitment into the protocol."""
import hashlib
import json
import os
import secrets
import shutil
import sys
from pathlib import Path

W = Path("/home/js/reconhid_claude_workspace/working")
CODE = W / "jisa_v2_code"
OUT = W / "outputs/JISA_V2_20261130"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


priv = OUT / "D0_PRIVATE"
priv.mkdir(mode=0o700, exist_ok=True)
seed_file = priv / "MASTER_SEED.txt"
if seed_file.exists():
    sys.exit("master seed already drawn; refusing to redraw")
master = 3_000_000_000 + secrets.randbelow(1_000_000_000)
seed_file.write_text(f"{master}\n")
os.chmod(seed_file, 0o600)

shutil.copy(W / "drafts/D0_MODEL_SHA256.json", CODE / "protocols/D0_MODEL_SHA256.json")
inputs = json.loads((W / "drafts/D0_INPUT_SHA256.json").read_text())
power = json.loads((OUT / "B_MAIN/D0_POWER_m4_alpha0025.json").read_text())
gens = ["d1/common.py", "d1/x1_gonzalez.py", "d1/x2_quack_sbu.py", "d1/parametric.py", "d1/generate_conf.py"]
evals = ["d3/score_conf.py", "d3/analyze_conf.py", "d3/run_score.sh", "d3/score_lstm.py", "d3/run_lstm.sh",
         "analysis/stats.py", "transfer/runner.py", "transfer/normal_rules.py", "d2/ext_normal.py"]

proto = {
    "protocol_id": "RECONHID_JISA_V2_CONFIRMATORY_V1",
    "status": "frozen",
    "frozen_by": "Claude (Opus) under the user's standing delegation of 2026-11-30 (STATE_LEDGER section 3); "
                 "registration = git tag D0_FROZEN_V1 + protocol sha256 recorded in working/LOG.md (no OSF account)",
    "frozen_before": ["any generation of A_conf with a confirmatory seed",
                      "any scoring of A_conf, D2 SBU external-normal windows or N10 q1ms windows by any detector"],
    "disclosure": [
        "The detectors evaluated here (B_MAIN, 3,240 models) were built and inspected on A_final (exploratory). "
        "A_final results (B10: parent effect absent in threshold-free metrics for RF/XGB; Phase B: hybrid > STAT960, "
        "MLP parent effect +11.4 pp) were seen before this protocol.",
        "The plan of 2026-11-29 specified H1 and H2 (Holm m=2) with H2b and H3 gatekept behind H2. After the "
        "exploratory results (H2 +0.20 pp, H2b +2.63 pp, MLP parent +11.4 pp) the user changed the primary family "
        "to {H1, H1-MLP, H2, H2b} (Holm m=4) with H3 in fixed order after H2b (2026-11-30).",
        "The primary metric (standardised pAUC, FPR<=5%) was fixed on 2026-11-29 before B10 was known and kept "
        "after B10 (user decision).",
        "A_conf generator code was developed with dev seeds (2.5e9 band) and checked for format/validity only; "
        "no detector ever scored a dev A_conf session or any external window before this freeze.",
    ],
    "models": {
        "root": "working/outputs/JISA_V2_20261130/B_MAIN",
        "banks": ["RR", "GR", "RG", "GG", "SMIX", "STAT2448", "STAT960", "H_GG", "H_RR", "H_RG", "H_GR", "H_SMIX"],
        "targets": ["random_forest", "xgboost", "mlp"], "model_seed": 20261107,
        "normal_rule": "R1_equal_passwarn (B0 decision, protocols/B0_PROTOCOL.json)", "retraining": "none",
        "source_lstm_key_secondary": "frozen D5_fixed defenders of RR, GR, RG, GG, SMIX per split (d3/score_lstm.py, CUDA, "
                                     "integrity = exact reproduction of the saved D5_fixed Test predictions); own 1% "
                                     "calibration rule; Phase-1 prospective contrasts GG-GR and GG-RG reported as secondary",
    },
    "thresholds": {
        "M0": "per split, Calibration-participant normal quantile for target FPR 1/3/5% (saved with the models)",
        "M1": "B8 out-of-fold pooled participant-weighted threshold (outputs/B8_OOF ROWS.csv, method M1_oof8), "
              "RF/XGB only; key secondary",
    },
    "a_conf": {
        "design_document": "protocols/D1_DESIGN_DRAFT_KO.md",
        "design_document_sha256": sha(CODE / "protocols/D1_DESIGN_DRAFT_KO.md"),
        "sets": {
            "X1": "González et al. third-party synthesizers (5 synthesizers x 5 variants x 5 corpora x 2 sessions = "
                  "250 sessions), FT = press->press, 84 keys",
            "X2": "QUACK!-style uniform/gaussian/histogram/nshist fitted to SBU humans (HT + press->press, [p1,p99]), "
                  "30 sessions each = 120",
            "N": "two pre-declared new families (metronome_slow, staccato_burst) x 12 sessions, N10 generator",
            "R": "the three A_final held-out families with a new seed, 24 sessions (secondary)",
        },
        "primary_sets": ["X1", "X2", "N"], "secondary_sets": ["R"],
        "floor": "analytic (own-timing replay: TPR = Test FPR, standardised pAUC = 0.5); empirical counterpart = Phase F",
        "generator_sha256": {g: sha(CODE / g) for g in gens},
        "sessions_args": {"X1": ["--per-group", "2"], "X2": ["--per-gen", "30"], "N": ["--per-family", "12"],
                          "R": ["--r-candidates", "24"]},
        "seed_derivation": "X1 = m+1, X2 = m+2, N = m+3, R = m+4 (m = master seed >= 3e9)",
        "master_seed_sha256": hashlib.sha256(str(master).encode()).hexdigest(),
        "master_seed_reveal": "after generation, in A_CONF_MANIFEST.json and LOG.md",
        "external_inputs_sha256": {k: v for k, v in inputs.items() if "external_keystroke_datasets" in k},
    },
    "d2": {
        "script": "d2/ext_normal.py",
        "rule": "SBU participant unit; 50-key windows, stride 5 within session, <=100 per participant "
                "(default_rng([20261130, ordinal])); N10 q1ms = raw timestamps floored to 1 ms, same pipeline",
        "inputs_sha256": {k: v for k, v in inputs.items() if "D2_EXT_NORMAL" in k},
        "units": "1,056 SBU participants with >=1 window (105,497 windows); 2 excluded (no window)",
    },
    "evaluation": {
        "script_sha256": {e: sha(CODE / e) for e in evals},
        "model_list": "protocols/D0_MODEL_SHA256.json",
        "model_list_sha256": sha(CODE / "protocols/D0_MODEL_SHA256.json"),
        "run_once": "d3/score_conf.py refuses a split that already has DONE; d3/analyze_conf.py refuses an existing "
                    "D3_RESULTS.json; both require the frozen tag, a clean repository and the protocol sha",
        "integrity": "each model re-scores the Test-normal windows and must reproduce the saved B_MAIN scores bit "
                     "for bit; model file sha256 must match the frozen list",
        "engineering_failure_rule": "if scoring raises an error before d3/analyze_conf.py has run, the code may be "
                                    "fixed and the failed splits rerun; the fix is committed as protocol amendment "
                                    "V1.x with the reason in LOG.md, and no outcome is inspected before the rerun",
    },
    "primary": {
        "metric": "McClish-standardised pAUC (FPR<=5%) against the Test participant's normal windows; attack windows "
                  "of P = X1 u X2 u N weighted so that each set has equal total weight",
        "aggregation": "per Test participant: mean over its 9 splits; H1/H2/H2b: mean of RF and XGB; H1-MLP: MLP",
        "test": "exact one-sided sign-flip, n = 10 Test participants",
        "family": ["H1", "H1_MLP", "H2", "H2b"], "multiplicity": "Holm, family-wise alpha 0.025 one-sided",
        "holm_levels": [0.00625, 0.008333, 0.0125, 0.025],
        "hypotheses": {
            "H1": "parent-guided mean (RG, GG) > random-parent mean (RR, GR); RF+XGB",
            "H1_MLP": "same contrast, MLP target (hypothesis generated by the A_final exploration)",
            "H2": "H_GG (STAT480+GG480) > H_RR (STAT480+RR480); RF+XGB",
            "H2b": "H_GG > STAT960; RF+XGB",
        },
        "H3": {
            "order": "tested only if H2b is rejected",
            "statement": "external-user (SBU) FPR of H_GG at the calibrated 1% threshold (M0) is non-inferior to "
                         "STAT960: one-sided test of mean per-user log(FPR_H_GG / FPR_STAT960) < log(1.25), FPR per "
                         "user = mean over 90 splits and RF/XGB, floor 1e-4, one-sample t (n > 20), alpha 0.025",
        },
    },
    "key_secondary": [
        "calibrated TPR at 1/3/5% (M0) with paired Test FPR; TPR at M1 (RF/XGB)",
        "pAUC<=1%, AUROC, oracle TPR at Test-FPR 1% on P",
        "per set (X1, X2, N, R) and per scenario/family TPR and pAUC",
        "all arms x targets table; Phase-B contrast families on A_conf (Holm within family, descriptive)",
        "source LSTM D5 (5 arms): pAUC, TPR at its own 1% threshold, SBU FPR; Phase-1 replication GG-GR, GG-RG",
        "SBU external-user FPR per arm/target (M0 1%/5%, M1 1%)",
        "N10 Test FPR with 1 ms-quantised timestamps versus original (resolution control)",
        "proximity of each A_conf set to each arm bank (classifier two-sample AUC; descriptive, no detector)",
        "X1 with the alternative FT convention (release->press) as sensitivity, if run, reported as such",
        "N10 normal FPR is exploratory (already-seen users)",
    ],
    "power_from_A_final": power,
    "interpretation_rules": {
        "H1 rejected": "defender-guided parent selection improves RF/XGB discrimination on new attacks",
        "H1 not rejected, H1_MLP rejected": "the discrimination gain of parent guidance is confirmed for the "
                                            "non-saturated learner (MLP) but not for tree ensembles (target-dependent "
                                            "modular gain)",
        "H2 rejected": "the guidance effect persists inside a hybrid with the statistical baseline",
        "H2b rejected": "the evolved bank complements the normal-fit statistical baseline; H3 states the external "
                        "FPR cost (if H3 is not rejected, the FPR cost is stated explicitly)",
        "none rejected": "no confirmed gain; report the exploratory results and limits and the failed confirmation",
        "always": "report every key secondary, B8 and B10, and null results as such",
    },
}
dst = CODE / "protocols/CONFIRMATORY_PROTOCOL_V1.json"
dst.write_text(json.dumps(proto, indent=2, ensure_ascii=False) + "\n")
print("protocol", sha(dst))
print("master_seed_sha256", proto["a_conf"]["master_seed_sha256"])
