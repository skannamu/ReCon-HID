#!/usr/bin/env python3
"""X5 (2026-12-01, pre-submission, exploratory): R1b/R1c operating curves with longer persistence rules.

Adds k-of-n rules over the last n windows of a session to the validated R1 rule table and then runs
the unchanged R1b (Calibration-threshold grid) or R1c (enrolment-threshold) curve code on the same
stored scores. Usage: persist_curves.py {cal|enr} <curves.py / enr_curves.py arguments>."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRA = {"k8of10": (8, 10), "k10of10": (10, 10), "k16of20": (16, 20), "k20of20": (20, 20)}
mode = sys.argv.pop(1)
if mode == "cal":
    sys.path.insert(0, str(ROOT / "r1b"))
    import curves as M  # noqa: E402
elif mode == "enr":
    sys.path.insert(0, str(ROOT / "r1c"))
    import enr_curves as M  # noqa: E402
else:
    raise SystemExit("mode must be cal or enr")
M.OM.RULES.update(EXTRA)
if __name__ == "__main__":
    M.main()
