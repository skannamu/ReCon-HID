#!/usr/bin/env python3
"""Build protocols/CONFIRMATORY_PROTOCOL_V2.json and protocols/D0V2_MODEL_SHA256.json (D0-v2 freeze).
Run once after R6 and the dev power analysis, before A_conf2 is generated. The primary family is the
R0 skeleton {P1..P4} minus the hypotheses demoted by the R0 power rule (passed in --primary)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

CODE_ROOT = Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code")
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

O = R.V2_OUT_ROOT
V1 = ["rq2__random_iterative", "ablation__guided_window_random_parent", "ablation__random_window_guided_parent",
      "rq2__recon_hid", "rq2__static_mixed", "stage2__cge", "spec__STAT960", "spec__H_GG", "spec__H_RR",
      "spec__H_RG", "spec__H_GR", "spec__H_SMIX"]
V1_ARM = dict(zip(V1, ["RR", "GR", "RG", "GG", "SMIX", "STAT2448", "STAT960", "H_GG", "H_RR", "H_RG", "H_GR", "H_SMIX"]))
V2 = {"spec__V2_rf_ext_G": "V2_G", "spec__V2_rf_ext_R": "V2_R", "spec__V2_smix_ext": "SMIX_V2", "spec__H_V2": "H_V2",
      "spec__V2_gru_old_G": "GRUOLD_G", "spec__V2_gru_old_R": "GRUOLD_R"}
SKELETON = {"P1": {"V2_G": 1, "V2_R": -1}, "P2": {"V2_G": 1, "SMIX_V2": -1}, "P3": {"V2_G": 1, "STAT960": -1},
            "P4": {"V2_G": 1, "GG": -1}}
TARGETS = ["random_forest", "xgboost", "mlp"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", nargs="+", required=True, help="surviving skeleton hypotheses, e.g. P3 P4")
    ap.add_argument("--power-json", required=True)
    ap.add_argument("--selftest-out", default="", help="write an untagged selftest protocol instead (A_conf as pseudo A_conf2)")
    a = ap.parse_args()
    splits = sorted(p.name for p in (O / "B_MAIN").glob("test_*__cal_*"))
    R.need(len(splits) == 90, "splits")
    models = {}
    for sp in ([] if a.selftest_out else splits):
        for root, banks in (("B_MAIN", V1), ("R6_MAIN/runner", list(V2))):
            for b in banks:
                for t in TARGETS:
                    mp = O / root / sp / b / t / "seed20261107/model.joblib"
                    R.need(mp.is_file(), "missing model " + str(mp))
                    models[str(mp.relative_to(O))] = R.sha(mp)
    ml = CODE_ROOT / "protocols/D0V2_MODEL_SHA256.json"
    if not a.selftest_out:
        ml.write_text(json.dumps(models, indent=0, sort_keys=True) + "\n")
    r0 = json.loads((CODE_ROOT / "protocols/R0_DESIGN_V1.json").read_text())
    arms = {V1_ARM[b]: ["B_MAIN", b] for b in V1}
    arms.update({v: ["R6_MAIN/runner", b] for b, v in V2.items()})
    demoted = [h for h in SKELETON if h not in a.primary]
    sec_contrasts = {h: SKELETON[h] for h in demoted}
    sec_contrasts.update({"GRUOLD_G_vs_R": {"GRUOLD_G": 1, "GRUOLD_R": -1}, "H_V2_vs_H_GG": {"H_V2": 1, "H_GG": -1},
                          "H_V2_vs_STAT960": {"H_V2": 1, "STAT960": -1}, "V2_G_vs_H_GG": {"V2_G": 1, "H_GG": -1}})
    proto = {
        "id": "CONFIRMATORY_PROTOCOL_V2", "status": "frozen", "created": R.now_iso(),
        "r0_design_sha256": R.sha(CODE_ROOT / "protocols/R0_DESIGN_V1.json"),
        "history": "Study 1 (D0 V1, A_conf) is reported unchanged. v2 was designed after seeing A_conf (disclosed). "
                   "A_conf2 generators and the master-seed commitment were frozen in R0 before loop v2 existed.",
        "a_conf2": {"manifest": "R7_ACONF2/A_CONF2_MANIFEST.json", "sets": ["NB", "NH", "NG", "NT", "KX1", "KX2"],
                    "generator_sha256": r0["a_conf2"]["generator_sha256"]},
        "strata": {"primary_novel": ["NB", "NH", "NG"], "tool": ["NT"], "known_type": ["KX1", "KX2"],
                   "all_attacks": ["NB", "NH", "NG", "NT", "KX1", "KX2"]},
        "primary": {"hypotheses": {h: SKELETON[h] for h in a.primary}, "endpoint_metric": "primary_novel_pauc5",
                    "targets": TARGETS, "alpha": 0.025, "test": "exact one-sided sign-flip over 10 Test participants, Holm",
                    "demoted_by_power_rule": demoted, "power_input_sha256": R.sha(Path(a.power_json))},
        "safety": {"arm": "V2_G", "reference": "STAT960", "populations": ["AALTO", "SBU"], "targets": ["random_forest", "xgboost"],
                   "threshold": "M1 OOF pooled 1%", "margin_pp": 1.0,
                   "rule": "user-level FPR averaged over 90 splits and targets; non-inferior if bootstrap 97.5% upper bound of mean(V2_G - STAT960) < margin"},
        "key_secondary_families": {
            "demoted_and_new_contrasts": {"contrasts": sec_contrasts, "targets": ["mean3", "random_forest", "xgboost", "mlp"],
                                          "metrics": ["primary_novel_pauc5", "tool_pauc5", "known_type_pauc5", "all_attacks_pauc5"]},
            "v1_replication": {"contrasts": {"H1_MLP_parent_main": {"RG": .5, "GG": .5, "RR": -.5, "GR": -.5},
                                             "H1_parent_main": {"RG": .5, "GG": .5, "RR": -.5, "GR": -.5},
                                             "H2_H_GG_vs_H_RR": {"H_GG": 1, "H_RR": -1},
                                             "H2b_H_GG_vs_STAT960": {"H_GG": 1, "STAT960": -1}},
                               "targets": ["mlp", "rf+xgb"], "metrics": ["primary_novel_pauc5", "all_attacks_pauc5"]}},
        "operational_secondary": "R1 definitions of R0_DESIGN_V1 (drafts/r1 code, committed as r1/) on A_conf2 and Aalto/SBU; "
                                 "R2 prior-work detectors (r2/) on A_conf2",
        "evaluation": {"score_root": "R7_CONF2", "banks": {"B_MAIN": V1, "R6_MAIN/runner": list(V2)}, "arms": arms,
                       "m1_roots": ["B8_OOF", "R6_MAIN/oof"], "model_list": "protocols/D0V2_MODEL_SHA256.json",
                       "model_list_sha256": None if a.selftest_out else R.sha(ml),
                       "script_sha256": {"r7/score_conf2.py": R.sha(CODE_ROOT / "r7/score_conf2.py"),
                                         "r7/analyze_conf2.py": R.sha(CODE_ROOT / "r7/analyze_conf2.py"),
                                         "d4/generate_conf2.py": R.sha(CODE_ROOT / "d4/generate_conf2.py")}},
    }
    if a.selftest_out:
        st = Path(a.selftest_out)
        st.mkdir(parents=True, exist_ok=True)
        ac = json.loads((O / "D1_CONF/A_CONF_MANIFEST.json").read_text())
        mp = {"NB": "X1", "NH": "X2", "NG": "N", "NT": "R", "KX1": "X1", "KX2": "X2"}
        wins = [dict(w, set=k) for k, src in mp.items() for w in ac["windows"] if w["set"] == src]
        (st / "PSEUDO_MANIFEST.json").write_text(json.dumps(dict(protocol_sha256="selftest", windows=wins)) + "\n")
        proto.update(status="selftest")
        proto["a_conf2"]["manifest"] = str((st / "PSEUDO_MANIFEST.json").relative_to(O))
        proto["evaluation"]["score_root"] = str((st / "scores").relative_to(O))
        (st / "SELFTEST_PROTOCOL.json").write_text(json.dumps(proto, indent=1) + "\n")
        print("selftest protocol", st / "SELFTEST_PROTOCOL.json")
        return
    p = CODE_ROOT / "protocols/CONFIRMATORY_PROTOCOL_V2.json"
    p.write_text(json.dumps(proto, indent=1) + "\n")
    print(R.sha(p), len(models))


if __name__ == "__main__":
    main()
