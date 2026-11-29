"""Attack-centric final evaluation for ReCon-HID.

This package is intentionally separate from the frozen original-v9
and frozen Journal Extension v1 implementations.
"""

from .evaluator import run_attack_centric_final_evaluation

__all__ = [
    "run_attack_centric_final_evaluation",
]
