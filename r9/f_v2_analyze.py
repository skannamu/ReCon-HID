#!/usr/bin/env python3
"""Run the unchanged f/analyze.py on the R8 physical re-scoring of v2 arms (labels and within-v2 contrasts added)."""
import sys
sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code")
from f import analyze as A
A.ARM.update({"spec__V2_rf_ext_G": "V2_G", "spec__V2_rf_ext_R": "V2_R", "spec__V2_smix_ext": "SMIX_V2", "spec__H_V2": "H_V2",
              "spec__V2_gru_old_G": "GRUOLD_G", "spec__V2_gru_old_R": "GRUOLD_R"})
A.CONTRASTS.clear()
A.CONTRASTS.update({"V2_G_vs_V2_R": {"V2_G": 1, "V2_R": -1}, "H_V2_vs_V2_G": {"H_V2": 1, "V2_G": -1},
                    "GRUOLD_G_vs_R": {"GRUOLD_G": 1, "GRUOLD_R": -1}, "V2_G_vs_SMIX_V2": {"V2_G": 1, "SMIX_V2": -1}})
sys.argv = ["f/analyze.py"] + sys.argv[1:]
A.main()
