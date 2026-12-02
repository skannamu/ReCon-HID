# r9b — R9b reruns and analyses (2026-11-30)

These seven files are byte-identical copies of the scripts that were run from `working/drafts/r9b/`
on 2026-11-30 and produced `R9B_E3`, `R9B_E2V2_V1`, `R9B_E2V2_V2`, `R9B_MATCHED`, `R9B_CORPUS_NULL`
and `R9B_TOOL_SESSIONS` (published under `results/`; `R9B_MATCHED/MATCHED_ARMS.csv` feeds the
attackers figure). They were added to the repository on 2026-12-02 without modification, so the
absolute paths inside them still point to `working/drafts/r9b` and the original workspace layout.

- `run_r9b.sh`: launcher for E3 and E2-v2 reruns with score saving (same seeds as R8).
- `surrogate_attack_scores.py`, `human_space_scores.py`, `human_space_v2_scores.py`: the R8 attackers
  with per-session score saving.
- `matched_fpr.py`: full evasion at a common Test FPR (differs from `analysis/matched_fpr.py`).
- `corpus_null.py`: corpus-null pAUC control.
- `tool_dose_sessions.py`: per-delay tool-stratum session detection (Fig. 5).
