# R2 — prior-work detector baselines (R-required)

Frozen definitions: `jisa_v2_code/protocols/R0_DESIGN_V1.json` -> `r2_baselines` (+ `r1_definitions.enrollment`),
git f5604bc. Operationalisations and the analysis plan were written to `DEVIATIONS.md` before any
score was computed (no infeasible item, no deviation). Computed 2026-11-30, CPU only, 90 splits,
10 workers x 4 threads, ~9,500 CPU-s of scoring. No model saved. Original data and the git repo untouched.

## Detectors
| detector | training data | score |
|---|---|---|
| duckhunt_speed | none | raw window press rate (keys/s) |
| isolation_forest | balanced Train-normal, 612-d normalised | `-score_samples`, IsolationForest(300 trees, seed 20261107) |
| mahalanobis | balanced Train-normal, 612-d normalised | squared Mahalanobis distance, Ledoit-Wolf |
| scaled_manhattan_user | Test participant's enrolment windows (R1 split) | sum_j \|x_j-mean_j\|/(MAD_j+1e-6), 12 raw context + 12 per-feature sequence means |

Thresholds: M0 = Calibration-normal 1/3/5% quantile (method "higher"), alarm iff score > thr.
Scope `full` = all Test-normal windows (identical windows/order to B_MAIN `scores.npz['test']`, gated).
Scope `enr` = ENR-test windows only (R1 split); `scaled_manhattan_user` exists only in scope `enr`,
where an ENR threshold (enrolment-score quantile) is also reported for every detector.

## Files
| file | content | units |
|---|---|---|
| `R2_ROWS.csv` | 630 rows = 90 splits x (3 global detectors x {full, enr} + scaled_manhattan_user x enr) | fractions |
| `R2_ARMS.csv` | participant macro (mean of 9 splits, then of 10 Test participants) by detector x scope x set x metric, with SD/min/max and per-participant values | fractions |
| `R2_VS_BMAIN.csv` | prior detectors next to all 12 existing banks (RF, XGB, RF+XGB, MLP, LSTM-D5) on the same metrics; bank numbers READ from `D3_CONF/ANALYSIS/D3_ARMS.csv` (x100) and `B_MAIN/REPORT_B_ARMS.csv`; plus the enr-scope bank diagnostic rows | percent |
| `R2_BANKS_ENRSCOPE.csv` | GG / STAT960 / H_GG (RF, XGB, RF+XGB) re-evaluated from their SAVED scores on the ENR-test windows (matched scope for scaled_manhattan_user; diagnostic) | fractions |
| `R2_CONTRASTS.csv` | 120 descriptive contrasts: prior detector minus bank (RF+XGB), exact two-sided sign-flip, Holm over the 4 detectors per (metric, comparator) | pp |
| `R2_SUMMARY.json` | config, enrolment counts, gates, code checks, headline values | |
| `SCORES/<split>/scores.npz` | all detector x set scores (float64) + enrolment masks; `private/index.npz` holds integer session/user codes only | |

Metric names: `AF_*` = A_final, `X1/X2/N/R_*` = A_conf sets, `P_*` = X1 u X2 u N set-equal,
`test_fpr_M0_1` = Test-normal FPR at Calibration 1%, `*_tpr_M0_1` = TPR at Calibration 1%,
`*_pauc5` = McClish-standardised pAUC (FPR <= 5%; 50 = chance, 48.7 = floor when no attack scores above
the top 5% of normals), `sbu_fpr_*` = SBU user-macro FPR (1,056 external users).

## Headline (participant macro, %; banks RF target, RF+XGB in R2_VS_BMAIN.csv)
| detector | AF pAUC5 | Test FPR@1 | AF TPR@1 | P pAUC5 | P TPR@1 | X1 pAUC5 | X2 pAUC5 | N pAUC5 | R pAUC5 | SBU FPR@1 |
|---|---|---|---|---|---|---|---|---|---|---|
| GG (RF) | 97.6 | 7.5 | 92.8 | 68.8 | 34.2 | 63.0 | 53.0 | 90.2 | 97.7 | 10.9 |
| STAT960 (RF) | 97.1 | 2.5 | 92.1 | 71.3 | 39.9 | 69.5 | 69.8 | 74.6 | 98.0 | 9.0 |
| H_GG (RF) | 99.1 | 4.1 | 97.4 | 71.5 | 37.2 | 66.9 | 61.1 | 86.5 | 99.1 | 10.5 |
| duckhunt_speed | 52.6 | 9.7 | 5.7 | 52.1 | 5.6 | 50.0 | 48.8 | 57.5 | 50.5 | 5.4 |
| isolation_forest | 62.1 | 1.7 | 9.4 | 53.5 | 6.0 | 58.2 | 53.6 | 48.7 | 68.6 | 0.6 |
| mahalanobis | 48.7 | 1.4 | 0.0 | 50.8 | 1.2 | 54.6 | 48.9 | 48.7 | 48.8 | 4.9 |
| scaled_manhattan_user (enr, M0) | 94.5 | 1.9 | 84.8 | 63.3 | 20.5 | 56.1 | 56.2 | 77.7 | 97.2 | 5.3 |

scaled_manhattan_user with its own ENR 1% threshold: Test FPR 12.6% (participant range 0.2-84.2%;
p004 84.2%, p006 22.4% — session-level enrolment, task/session drift), AF TPR 93.9%, P TPR 37.7%,
SBU FPR 17.5%. Banks on the same ENR-test windows (RF+XGB): AF pAUC5 GG 97.0, STAT960 96.6, H_GG 99.3;
P pAUC5 68.6 / 70.5 / 71.7.

Reading: the three population-level unsupervised detectors are at or near chance in the low-FPR
region on every attack set (IF/Mahalanobis AF AUROC 91/86% but pAUC5 62/49%; P AUROC < 50% for
duckhunt and IF, i.e. A_conf windows look more "normal" than normal). The per-user scaled-Manhattan
template is the only strong prior baseline: close to the banks on A_final (H_GG RF+XGB minus SM,
AF pAUC5 +4.8 pp, 9/10 participants, p = 0.0098) and on R (no difference), but below them
on P (pAUC5 -5.2 pp vs GG, 7/10, p = 0.066; -7.2 vs STAT960 and -8.4 vs H_GG, 9/10, Holm p <= 0.01)
and at Calibration-1% TPR (P TPR -13.8 to -18.6 pp), with a
lower SBU FPR at M0 (5.3% vs 7.9-9.4%) because its M0 threshold comes from a foreign (Calibration)
user. All contrasts are descriptive (R0 fixes no R2 hypothesis); min. two-sided p with n = 10 is 0.002.

## Integrity
* Gates (all 90 splits): Test/Calibration/A_final windows equal B_MAIN `window_index.npz` (session,
  window_id, start_k) and `scores.npz` lengths; A_conf sets and SBU equal `D3_CONF/<split>/private/index.npz`.
* Code check: the same metric code applied to the SAVED bank scores reproduces the read D3/B_MAIN
  values exactly (per-participant max abs diff 0.0; arm tables <= 3e-14 pp); saved bank thresholds are
  reproduced by `quantile_threshold`.
* Enrolment split identical in rule to `R1_OPS/DEVIATIONS.md` B6 (counts in `R2_SUMMARY.json`).

## Re-run / new attack sets
```
bash drafts/r2/run_r2.sh                                   # this result (default A_conf manifest, --compare)
bash drafts/r2/run_r2.sh <NEW_OUT> <NEW_MANIFEST> --primary <sets>   # new attack sets, no code change
```
`drafts/r2/prior_detectors.py score|analyze` (see its docstring). The manifest may be JSON
`{"windows": [{"set", "window_path", "window_sha256"}]}` or JSONL rows of the same keys.
