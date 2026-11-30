#!/usr/bin/env python3
"""R8 physical re-scoring (exploratory: the 49 physical sessions were already seen with legacy models):
the unchanged f/physical.py with the model root redirected to the R6 runner and BANKS = v2 bank dirs.
Usage: run_f_v2.py --models-root <R6 runner> <f/physical.py args...>"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "/home/js/reconhid_claude_workspace/working/jisa_v2_code")
from f import physical as F  # noqa: E402

V2_BANKS = ["spec__V2_rf_ext_G", "spec__V2_rf_ext_R", "spec__V2_smix_ext", "spec__H_V2", "spec__V2_gru_old_G",
            "spec__V2_gru_old_R"]


def main():
    args = sys.argv[1:]
    i = args.index("--models-root")
    F.B_MAIN = Path(args[i + 1])
    del args[i:i + 2]
    F.BANKS[:] = V2_BANKS
    sys.argv = ["f/physical.py"] + args
    F.main()


if __name__ == "__main__":
    main()
