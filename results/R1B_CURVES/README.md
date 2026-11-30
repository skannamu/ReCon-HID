# R1B_CURVES: operating curves (JISA v2, strengthening step R1b)

Definition: step brief (thresholds from Calibration-normal quantiles over a 7-point grid,
3 alarm rules, deployable and oracle summaries). Operationalisations: `DEVIATIONS.md`
(sections A/C written before computing; addendum D after the first computation, with no
effect on these numbers). Code: `working/drafts/r1b/` (`curves.py` rows + aggregation,
`verify_r1b.py` independent check, `run_curves.sh` launcher). All metric primitives are
imported unchanged from the validated R1 library `drafts/r1/ops_metrics.py` (sha256
299d063c..., identical to the R1 run). Only saved scores were read (B_MAIN, D3_CONF); no
model was fitted or re-scored; the jisa_v2_code repository was not modified (git head
4eb9188 at run time).

Status of the evaluation sets: **A_final is exploratory**; **A_conf (X1, X2, N, R, P) is a
descriptive re-analysis** of the already-scored confirmatory set. Summary (ii) **uses Test
normal data to pick the operating point (oracle reference, not deployable)**.

## Files
| file | content |
|---|---|
| `CURVE_ROWS.csv` | one row per split x bank x target x f x rule (90 x 12 x 3 x 7 x 3 = 68,040; floats `%.17g`, read with `float_precision="round_trip"`); `deploy_L1`/`deploy_L2` mark the summary-(i) choice of each split x bank x target, `*_fallback` marks the fallback |
| `CURVE_PARTICIPANT.csv` | per Test participant (mean over its 9 splits) x bank x target x f x rule (7,560) |
| `CURVE_ARMS.csv` | participant macro x bank x target x f x rule (756) with participant min / max |
| `SUMMARY_DEPLOYABLE.csv` | summary (i) for L = 1 and 2 FA/h: `level=participant` rows (10 per bank x target) and `level=macro` rows; chosen-f / chosen-rule counts, fallback counts |
| `SUMMARY_ORACLE.csv` | summary (ii) for L = 1 and 2: per participant x set (oracle value, maximising grid point, Test FA/h there, qualifying-point count, `no_qualifying_point`) and macro rows |
| `HEADLINE.csv` | headline extraction (RR, GG, SMIX, STAT960, H_GG x RF/XGB/MLP; both L) |
| `CURVE_CROSSCHECK.csv` | 32 agreement checks (R1_ROWS, Calibration vs R1 Test-normal hours, cal FPR <= f) |
| `_VERIFY.json` | independent loop re-implementation on sampled rows + selection/oracle re-derivation |
| `_RUN_META.json` | git head, script / library / DEVIATIONS sha256, args, M0-threshold check count |

## Definitions (short; exact rules in DEVIATIONS.md)
* Threshold thr(f) = `np.quantile(cal, 1-f, method="higher")` over the split's
  Calibration-normal window scores; alarm iff score > thr; f in 0.1/0.2/0.5/1/2/3/5 %.
* Rules any (1 of 1), k2of3, k3of5 over the last n windows of the same session; alarm
  events with a 50-keystroke refractory; FA/h = events / typing hours (first press to last
  release per session), separately on the Calibration participant's normal sessions
  (in-sample for the threshold) and on the Test participant's normal sessions.
* Session detection = share of attack sessions with >= 1 alarm event (sessions are
  84-98 keystrokes long). P = set-equal mean of X1, X2, N.
* (i) deployable: per split x bank x target the first (f, rule) in the order largest f,
  then any > k2of3 > k3of5, whose **Calibration** FA/h <= L; none -> fallback
  f = 0.1 % with k3of5. Participant macro of the Test-side values at the choice.
* (ii) oracle: per participant and grid point the mean over its 9 splits; best session
  detection among grid points whose participant-mean **Test** FA/h <= L; each set
  maximised separately; a participant with no qualifying point counts as 0 (count shown
  in parentheses = participants without a qualifying point, of 10).
* Participant macro = mean over a participant's 9 splits, then over the 10 participants.

## Verification
* Synthetic selftests (R1 event logic + selection / oracle logic) pass before every run.
* For f in {1, 3, 5} % every grid threshold equals the runner M0 threshold in
  `scores.npz` (9,720 checks), and all overlapping columns equal `R1_OPS/R1_ROWS.csv` M0
  rows exactly: 29,160 / 29,160 rows matched; threshold, Test-normal windows / sessions /
  hours / window FPR / rule rate / events / FA/h / session-alarm share, and sessions /
  detected / session detection of A_final, X1, X2, N, R, P all equal (max abs diff 0).
* Calibration-side windows, sessions and hours of each participant equal R1's Test-normal
  values of the same participant (20 / 20). Realised Calibration window FPR <= f in
  68,040 / 68,040 rows.
* `verify_r1b.py` (loop implementation from drafts/r1/verify_bruteforce.py, own order-
  statistic threshold): 56 sampled rows covering all 7 f values, 840 / 840 comparisons
  agree (threshold, Calibration and Test window FPR / events / hours / FA/h, session
  detection of A_final, X1, X2, N, R, P); deployable choice re-derived by a plain loop
  6,480 / 6,480; deployable macro 288 / 288; oracle participant values 240 / 240.

## Headline (participant macro; session detection in %)
(i) = deployable choice from Calibration FA/h only; (ii) = oracle reference using Test
normal. A_final exploratory; P and X2 descriptive A_conf re-analysis.

### FA limit L = 1 per hour
| arm | det. | (i) Cal FA/h | (i) Test FA/h [participant range] | (i) Test window FPR % | (i) fallback splits /90 | (i) A_final % | (i) P % | (i) X2 % | (ii) A_final % (no-point p) | (ii) P % (no-point p) | (ii) X2 % (no-point p) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RR | RF | 1.43 | 8.06 [0.57-27.67] | 3.60 | 71 | 84.2 | 25.9 | 3.1 | 15.5 (8) | 5.3 (8) | 0.3 (8) |
| RR | XGB | 1.47 | 7.22 [0.00-25.26] | 2.18 | 70 | 85.6 | 24.9 | 2.2 | 17.2 (8) | 5.2 (8) | 0.4 (8) |
| RR | MLP | 1.00 | 9.62 [0.17-38.77] | 3.45 | 49 | 72.0 | 20.7 | 1.6 | 22.8 (7) | 6.9 (7) | 0.5 (7) |
| GG | RF | 1.44 | 7.84 [0.19-37.16] | 3.63 | 75 | 87.8 | 29.1 | 1.7 | 18.7 (8) | 6.2 (8) | 0.3 (8) |
| GG | XGB | 1.69 | 7.33 [1.33-24.61] | 1.29 | 77 | 88.9 | 29.7 | 1.3 | 0.0 (10) | 0.0 (10) | 0.0 (10) |
| GG | MLP | 1.22 | 8.62 [0.38-36.68] | 2.06 | 58 | 94.4 | 28.3 | 2.5 | 18.7 (8) | 5.9 (8) | 0.3 (8) |
| SMIX | RF | 1.40 | 9.65 [0.00-35.71] | 5.01 | 76 | 81.2 | 22.7 | 1.6 | 25.1 (7) | 7.0 (7) | 0.4 (7) |
| SMIX | XGB | 1.33 | 9.21 [0.00-37.48] | 3.02 | 70 | 80.8 | 22.8 | 1.4 | 9.2 (9) | 3.1 (9) | 0.7 (9) |
| SMIX | MLP | 1.30 | 11.89 [0.00-47.46] | 3.51 | 56 | 57.4 | 18.4 | 1.0 | 7.5 (9) | 2.0 (9) | 0.2 (9) |
| STAT960 | RF | 1.08 | 5.34 [0.00-14.01] | 0.81 | 55 | 90.3 | 37.8 | 34.6 | 27.6 (7) | 12.0 (7) | 11.5 (7) |
| STAT960 | XGB | 1.14 | 3.80 [0.18-13.79] | 0.35 | 60 | 92.3 | 36.2 | 33.3 | 46.6 (5) | 18.3 (5) | 16.9 (5) |
| STAT960 | MLP | 0.30 | 4.16 [0.18-11.20] | 0.61 | 8 | 78.5 | 21.1 | 14.4 | 55.2 (3) | 13.6 (3) | 7.7 (3) |
| H_GG | RF | 1.38 | 6.06 [0.00-32.49] | 1.73 | 70 | 96.2 | 31.3 | 9.6 | 9.9 (9) | 3.3 (9) | 1.1 (9) |
| H_GG | XGB | 1.10 | 4.62 [0.00-17.53] | 0.48 | 56 | 98.9 | 36.6 | 21.8 | 19.8 (8) | 8.2 (8) | 6.1 (8) |
| H_GG | MLP | 0.34 | 4.76 [0.00-11.10] | 0.63 | 9 | 98.4 | 31.4 | 6.8 | 49.5 (5) | 15.8 (5) | 3.5 (5) |

### FA limit L = 2 per hour
| arm | det. | (i) Cal FA/h | (i) Test FA/h [participant range] | (i) Test window FPR % | (i) fallback splits /90 | (i) A_final % | (i) P % | (i) X2 % | (ii) A_final % (no-point p) | (ii) P % (no-point p) | (ii) X2 % (no-point p) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RR | RF | 1.58 | 9.02 [0.57-31.05] | 4.03 | 11 | 86.7 | 27.3 | 3.9 | 16.4 (8) | 5.6 (8) | 0.5 (8) |
| RR | XGB | 1.61 | 7.88 [0.00-28.47] | 2.27 | 19 | 87.3 | 25.5 | 2.4 | 17.5 (8) | 5.4 (8) | 0.6 (8) |
| RR | MLP | 1.35 | 10.55 [0.17-39.73] | 3.69 | 9 | 73.5 | 21.5 | 2.3 | 31.6 (6) | 9.9 (6) | 1.5 (6) |
| GG | RF | 1.58 | 9.09 [0.51-39.41] | 3.98 | 11 | 91.2 | 31.0 | 2.5 | 28.0 (7) | 9.5 (7) | 0.8 (7) |
| GG | XGB | 1.80 | 7.85 [1.33-25.26] | 1.38 | 23 | 91.4 | 30.5 | 1.5 | 25.8 (7) | 8.7 (7) | 0.6 (7) |
| GG | MLP | 1.52 | 9.46 [0.48-36.19] | 2.12 | 12 | 94.8 | 29.4 | 2.8 | 38.4 (6) | 12.5 (6) | 1.0 (6) |
| SMIX | RF | 1.51 | 11.35 [0.10-39.41] | 5.67 | 5 | 83.8 | 24.0 | 2.0 | 34.2 (6) | 9.6 (6) | 0.8 (6) |
| SMIX | XGB | 1.52 | 10.15 [0.00-39.41] | 3.45 | 10 | 83.1 | 23.7 | 1.9 | 25.6 (7) | 7.6 (7) | 1.0 (7) |
| SMIX | MLP | 1.66 | 12.55 [0.00-47.62] | 3.80 | 19 | 58.6 | 18.6 | 1.2 | 14.2 (8) | 4.0 (8) | 0.5 (8) |
| STAT960 | RF | 1.40 | 6.31 [0.00-14.35] | 0.94 | 9 | 91.6 | 39.3 | 36.9 | 28.7 (7) | 13.4 (7) | 13.3 (7) |
| STAT960 | XGB | 1.54 | 4.88 [0.72-14.81] | 0.42 | 7 | 93.5 | 37.9 | 36.3 | 56.1 (4) | 22.9 (4) | 21.9 (4) |
| STAT960 | MLP | 1.00 | 7.18 [0.18-21.23] | 0.99 | 0 | 84.9 | 26.1 | 19.8 | 70.0 (2) | 20.3 (2) | 13.6 (2) |
| H_GG | RF | 1.54 | 7.00 [0.00-36.68] | 1.84 | 14 | 96.9 | 33.1 | 11.2 | 29.4 (7) | 10.5 (7) | 3.9 (7) |
| H_GG | XGB | 1.41 | 6.23 [0.00-22.68] | 0.65 | 10 | 99.3 | 39.4 | 25.2 | 39.6 (6) | 16.4 (6) | 11.6 (6) |
| H_GG | MLP | 0.99 | 5.97 [0.14-15.71] | 0.86 | 0 | 99.6 | 34.2 | 9.2 | 87.5 (1) | 27.9 (1) | 6.1 (1) |

All 12 banks, every grid point and the per-participant values are in the CSV files.

## What the numbers show (descriptive)
* A Calibration FA/h <= 1 is rarely reachable on the grid: summary (i) falls back to
  f = 0.1 % / k3of5 in 1,937 of 3,240 split x bank x target cells at L = 1 (394 at L = 2).
  Calibration typing time is 0.62-3.19 h per participant (eight of ten below 1.2 h), so
  one event already exceeds 1 FA/h for the seven Calibration participants with < 1 h.
* The Calibration-to-Test gap is large: at the deployable choice the Test-normal rate is
  3.80-11.89 FA/h (participant macro, all 36 bank x target, L = 1) and 4.88-12.55 (L = 2),
  with single participants up to ~47 FA/h. Even the most conservative grid point
  (f = 0.1 %, k3of5) gives 0.98-11.61 FA/h on Test for the headline arms
  (CURVE_ARMS.csv).
* With the Test-normal oracle at <= 1 FA/h, most participants have no qualifying grid
  point (3-10 of 10 per bank x target, mean 7.2; at L = 2: 1-8, mean 5.9); oracle macro
  values are therefore low and driven by the few participants that qualify (p004 most
  often).

## Caveats
* The grid floor is f = 0.1 % (about 61 of ~61k Calibration windows over threshold for a
  typical split); lower FA rates would need smaller f than the brief's grid.
* FA/h resolution is 1 event / typing hours (0.62-3.19 h per participant; 11.8 h total).
* Calibration FA/h is in-sample (the same scores set the threshold).
* RF scores are discrete; tied scores make the realised Calibration window FPR <= f.
* Session detection is "within ~85 keystrokes" (short attack sessions; see R1 README).

## Re-running on other roots (no code change)
```
bash drafts/r1b/run_curves.sh                        # this run (B_MAIN + D3_CONF, then verify_r1b.py)
# R6 v2 arms with dev scores (X1, X2, N, R; the SBU array is not read):
bash drafts/r1b/run_curves.sh <out dir inside JISA_V2_20261130> \
  --bmain outputs/JISA_V2_20261130/R6_MAIN/runner \
  --conf-root outputs/JISA_V2_20261130/R6_MAIN/dev \
  --conf-scores '{split}/{bank}/{target}/scores_dev.npz' --conf-index '' \
  --conf-order-by-construction --r1-rows '' --headline-arms H_V2 V2_rf_ext_G ...
# a new evaluation set (A_conf2): --conf-root <scores root> --conf-manifest <A_conf2 manifest>
#   --conf-sets <names> --union P=<a,b,c> [--conf-scores <template>] [--conf-index <rel path>]
```
Banks are discovered per split when `--banks` is omitted (unknown dirs are labelled by
their name without `spec__`); banks without attack-set scores get NaN set columns and no
oracle rows. Score arrays are cast to float64. `verify_r1b.py` is specific to the
B_MAIN / D3_CONF layout and runs only in the default invocation. The R6 path was smoke-
tested on one completed split (output discarded).
