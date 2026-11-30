# R1C_ENR_CURVES: operating curves with the per-user enrolment threshold (JISA v2, step R1c)

Definition: step brief (R1b grid f in 0.1/0.2/0.5/1/2/3/5 % x rules any / k2of3 / k3of5,
threshold = quantile 1 - f, method 'higher', of the Test participant's ENROLMENT-window
scores, R1 ENR split). Operationalisations: `DEVIATIONS.md` (written before computing).
Code: `working/drafts/r1c/` (`enr_curves.py`, `verify_r1c.py`, `run_enr_curves.sh`);
metric primitives imported unchanged from `drafts/r1/ops_metrics.py` (sha256 299d063c...)
and selection / macro helpers from `drafts/r1b/curves.py`. Only saved scores were read
(B_MAIN, D3_CONF); jisa_v2_code unchanged (git head 4eb9188).

Status: A_final exploratory; A_conf (X1, X2, N, R, P) descriptive re-analysis. The
enrolment-portion FA/h is in-sample for the threshold. Normal-side Test numbers are on the
**ENR-test portion** only (not the same normal data as R1B_CURVES, which uses all Test
sessions); R1 gives M0 on the same portion (`*_enrscope` in R1_ROWS) for f = 1/3/5 %.

## Files
| file | content |
|---|---|
| `CURVE_ROWS.csv` | split x bank x target x f x rule (68,040; `%.17g`); `enr_*` = enrolment portion, `test_*` = ENR-test portion; `deploy_L1` / `deploy_L2` (+ `_fallback`) mark the deployable choice |
| `CURVE_PARTICIPANT.csv` | per Test participant (mean over its 9 splits) x bank x target x f x rule |
| `CURVE_ARMS.csv` | participant macro x bank x target x f x rule (756) with participant min / max |
| `SUMMARY_DEPLOYABLE.csv` | deployable summary for L = 1 and 2: participant rows and macro rows, chosen f / rule counts, fallback counts |
| `HEADLINE.csv` | RR, GG, SMIX, STAT960, H_GG x RF / XGB / MLP, both L |
| `_ENR_PORTIONS.csv` | per split: enrolment mode, enrolment / ENR-test windows and hours, all-test hours |
| `CURVE_CROSSCHECK.csv`, `_VERIFY.json`, `_RUN_META.json` | checks and provenance |

## Definitions (short)
* Enrolment split (R1 B6): >= 6 sessions (p003, p004, p005, p006) -> first third of the
  sessions (chronological) enrol; 4 sessions (p001, p011-p015) -> first 30 % of the
  keystrokes of each session enrol, ENR-test windows start 50 keystrokes later.
* Enrolment-portion hours: whole enrolment sessions (R1 B5), or for 4-session participants
  first press to last release of the enrolment keystrokes of each session (DEVIATIONS E2).
  Enrolment hours per participant: 0.18-1.20 h (4-session participants 0.18-0.21 h, so one
  event is about 5 FA/h; L = 1 and L = 2 then select the same point). ENR-test hours
  0.42-1.99 h.
* Deployable: per split x bank x target the first (f, rule) in the order largest f, then
  any > k2of3 > k3of5, whose enrolment FA/h <= L; none -> f = 0.1 %, k3of5 (fallback).
  Participant macro (9 splits -> participant -> 10 participants) at the choice.

## Verification
* For f in {1, 3, 5} % all 29,160 / 29,160 R1 ENR rows matched; threshold, all ENR-test
  normal columns (windows, sessions, hours, window FPR, rule rate, events, FA/h,
  session-alarm share) and sessions / detected / session detection of A_final, X1, X2, N,
  R, P are exactly equal (max abs diff 0).
* Enrolment / ENR-test window counts, ENR-test hours and all-test hours equal R1
  `_ENR_SPLIT.json` (90 / 90 each); for >= 6-session participants enrolment + ENR-test hours
  = all-test hours (36 / 36, max diff 4.4e-16).
* `verify_r1c.py` (own enrolment split, own order-statistic threshold, own release-based
  enrolment hours, loop event machine): 56 sampled rows over all 7 f values and both
  enrolment modes, 840 / 840 comparisons agree; deployable choice 6480 / 6480;
  deployable macro 360 / 360.

## Headline (participant macro at the deployable choice; detection in %)
### FA limit L = 1 per hour (enrolment portion)
| arm | det. | Enrol FA/h | ENR-test FA/h [participant range] | ENR-test window FPR % | fallback splits /90 | A_final % | P % | X2 % |
|---|---|---|---|---|---|---|---|---|
| RR | RF | 0.88 | 5.70 [0.00-16.30] | 0.97 | 29 | 95.4 | 30.8 | 4.9 |
| RR | XGB | 0.92 | 5.03 [0.14-9.99] | 0.71 | 31 | 95.6 | 28.8 | 2.9 |
| RR | MLP | 0.82 | 4.06 [0.00-15.92] | 0.39 | 23 | 75.6 | 21.2 | 1.2 |
| GG | RF | 0.88 | 4.64 [0.00-13.67] | 0.77 | 29 | 94.5 | 33.0 | 2.2 |
| GG | XGB | 1.27 | 5.54 [1.44-8.41] | 0.68 | 37 | 94.7 | 33.9 | 2.1 |
| GG | MLP | 1.03 | 3.84 [0.72-11.57] | 0.34 | 33 | 94.3 | 30.4 | 2.8 |
| SMIX | RF | 0.72 | 5.38 [0.00-17.61] | 0.85 | 22 | 87.4 | 26.1 | 3.4 |
| SMIX | XGB | 1.11 | 4.38 [0.00-11.65] | 0.51 | 34 | 86.7 | 24.5 | 1.8 |
| SMIX | MLP | 0.64 | 4.18 [0.00-16.16] | 0.38 | 20 | 61.2 | 18.4 | 0.7 |
| STAT960 | RF | 0.82 | 4.97 [0.00-14.94] | 0.65 | 26 | 93.9 | 41.1 | 39.6 |
| STAT960 | XGB | 0.70 | 3.65 [0.11-6.31] | 0.37 | 23 | 94.8 | 40.2 | 40.3 |
| STAT960 | MLP | 0.19 | 6.23 [0.33-11.20] | 1.06 | 4 | 88.5 | 33.7 | 29.2 |
| H_GG | RF | 0.92 | 4.24 [0.00-11.83] | 0.71 | 24 | 97.7 | 37.8 | 16.3 |
| H_GG | XGB | 0.83 | 4.39 [0.49-11.30] | 0.56 | 22 | 99.7 | 44.1 | 31.9 |
| H_GG | MLP | 0.32 | 4.02 [0.00-12.88] | 0.80 | 8 | 99.2 | 37.3 | 13.1 |

### FA limit L = 2 per hour (enrolment portion)
| arm | det. | Enrol FA/h | ENR-test FA/h [participant range] | ENR-test window FPR % | fallback splits /90 | A_final % | P % | X2 % |
|---|---|---|---|---|---|---|---|---|
| RR | RF | 0.90 | 5.94 [0.00-16.30] | 1.02 | 17 | 95.5 | 31.4 | 5.2 |
| RR | XGB | 0.92 | 5.39 [0.14-9.99] | 0.78 | 17 | 95.8 | 29.3 | 3.2 |
| RR | MLP | 0.86 | 4.37 [0.00-15.92] | 0.40 | 15 | 76.1 | 21.4 | 1.3 |
| GG | RF | 0.89 | 4.85 [0.00-13.67] | 0.80 | 15 | 94.5 | 33.5 | 2.3 |
| GG | XGB | 1.29 | 5.71 [1.44-8.41] | 0.71 | 26 | 94.7 | 34.2 | 2.2 |
| GG | MLP | 1.04 | 4.00 [0.72-11.57] | 0.35 | 22 | 94.3 | 30.6 | 2.9 |
| SMIX | RF | 0.77 | 5.71 [0.00-17.61] | 0.89 | 12 | 87.5 | 26.4 | 3.7 |
| SMIX | XGB | 1.12 | 4.55 [0.00-11.65] | 0.54 | 23 | 86.7 | 24.6 | 1.9 |
| SMIX | MLP | 0.69 | 4.45 [0.00-16.16] | 0.38 | 10 | 61.8 | 18.5 | 0.8 |
| STAT960 | RF | 0.83 | 4.98 [0.13-14.94] | 0.65 | 16 | 94.2 | 41.2 | 39.8 |
| STAT960 | XGB | 0.72 | 3.76 [0.22-6.31] | 0.37 | 15 | 95.0 | 40.5 | 40.9 |
| STAT960 | MLP | 0.32 | 6.36 [0.56-11.20] | 1.08 | 2 | 89.8 | 34.4 | 30.2 |
| H_GG | RF | 0.97 | 4.30 [0.00-11.83] | 0.72 | 17 | 97.7 | 38.0 | 16.5 |
| H_GG | XGB | 0.85 | 4.42 [0.49-11.30] | 0.57 | 14 | 99.7 | 44.3 | 32.3 |
| H_GG | MLP | 0.47 | 4.13 [0.33-12.88] | 0.81 | 7 | 99.9 | 37.9 | 13.6 |

## What the numbers show (descriptive)
* Fallbacks: 828 of 3,240 split x bank x target cells at L = 1 (490 at L = 2); by
  enrolment mode, 9.4 % of the 4-session-participant cells (both L) and 49.8 % (L = 1) /
  23.7 % (L = 2) of the >= 6-session-participant cells.
* At the deployable choice the ENR-test rate is 3.41-6.23 FA/h (participant macro, all 36
  bank x target, L = 1; 3.44-6.36 at L = 2), single participants up to 17.61 FA/h; the
  enrolment-portion rate at the same choice is 0.19-1.27 FA/h (macro, headline arms, L = 1, incl.
  fallbacks). The most conservative grid point (f = 0.1 %, k3of5) gives 0.86-5.06 ENR-test
  FA/h for the headline arms (CURVE_ARMS.csv).

## Caveats
* Enrolment-portion FA/h is in-sample and coarse (about 5 FA/h per event for six
  participants); the grid floor is f = 0.1 % (about 2-20 enrolment windows over threshold
  per split depending on the participant).
* Task confound of the enrolment split for >= 6-session participants (R1 README).
* Session detection = within ~85 keystrokes (short attack sessions).

## Re-running
`bash drafts/r1c/run_enr_curves.sh [OUT] [args]`; same CLI as drafts/r1b/curves.py for other
roots (`--bmain`, `--banks`, `--conf-root`, `--conf-scores`, `--conf-index ''`,
`--conf-order-by-construction`, `--conf-manifest`, `--conf-sets`, `--union`, `--r1-dir ''`).
