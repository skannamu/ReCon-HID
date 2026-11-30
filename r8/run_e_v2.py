#!/usr/bin/env python3
"""R8: run the unchanged Phase E attackers (e/adaptive_search.py E1, e/adaptive_search_q.py Q600,
e/human_space.py E2) against R6 v2 models. Only two module globals are redirected: the model root
(B_MAIN -> --models-root) and the bank->arm label map (v2 bank dirs added). Usage:
  run_e_v2.py <module: adaptive_search|adaptive_search_q|human_space> --models-root <dir> <module args...>"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code")
V2_ARM = {"spec__V2_rf_ext_G": "V2_G", "spec__V2_rf_ext_R": "V2_R", "spec__V2_smix_ext": "SMIX_V2",
          "spec__H_V2": "H_V2", "spec__V2_gru_old_G": "GRUOLD_G", "spec__V2_gru_old_R": "GRUOLD_R"}


def main():
    mod = sys.argv[1]
    assert mod in ("adaptive_search", "adaptive_search_q", "human_space")
    args = sys.argv[2:]
    i = args.index("--models-root")
    root = Path(args[i + 1])
    del args[i:i + 2]
    E = importlib.import_module(f"e.{mod}")
    E.B_MAIN = root
    E.ARM.update(V2_ARM)
    if hasattr(E, "E") and hasattr(E.E, "B_MAIN"):  # adaptive_search_q imports adaptive_search as E
        E.E.B_MAIN = root
        E.E.ARM.update(V2_ARM)
    sys.argv = [f"e/{mod}.py"] + args
    E.main()


if __name__ == "__main__":
    main()
