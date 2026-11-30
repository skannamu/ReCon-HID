# R1_OPS: operational metrics (JISA v2, strengthening step R1)

Frozen definitions: `jisa_v2_code/protocols/R0_DESIGN_V1.json` -> `r1_definitions`
(file unchanged since f5604bc). Deviations and operationalisations: `DEVIATIONS.md`,
written before any metric was computed. Code: `working/drafts/r1/`
(`ops_metrics.py` metrics + driver, `aggregate.py` macro table / cross-checks / summary,
`verify_bruteforce.py` independent check). No model was fitted or re-scored; only saved
scores were read (B_MAIN, B8_OOF, D3_CONF). The jisa_v2_code repository was not modified.

Status of the evaluation sets: **A_final is exploratory** (inspected before Phase B was
designed). **A_conf is a descriptive re-analysis** of the confirmatory set that was scored
once in D3; none of these numbers are confirmatory tests.

## Files
| file | content |
|---|---|
| `R1_ROWS.csv` | one row per split x bank x target x threshold x rule (77,760 rows; floats `%.17g`, read with `float_precision="round_trip"`) |
| `R1_ARMS.csv` | participant-macro by bank x target x set x threshold x rule (7,128 rows) |
| `R1_CROSSCHECK.csv` | agreement with existing project metrics (54 checks) |
| `R1_SUMMARY.json` | coverage, Test-normal hours, enrolment split per participant (incl. task composition), attack-session lengths, cross-checks, headline table |
| `DEVIATIONS.md` | the one infeasible item (M1 for MLP) and the fixed operationalisations |
| `_RUN_META.json`, `_ENR_SPLIT.json` | run provenance (git head, script sha256, args, session-length stats); per-split enrolment split counts |

## Units and definitions (short; see DEVIATIONS.md for the exact rules)
* Window: 50 keystrokes, stride 1; decision time = its last keystroke `end_k`.
* Thresholds: `M0` = Calibration-participant quantile (runner); `M1` = OOF pooled
  (B8, RF/XGB only); `ENR` = per-user enrolment quantile (method='higher') on the Test
  participant's own enrolment windows. Target FPR 1/3/5%. Alarm iff score > threshold.
* Rules: `any` (1 of 1), `k2of3`, `k3of5` over the last n windows of the same session.
* Alarm event: starts when the rule turns true; a new event needs the rule false on
  >= 50 consecutive keystrokes. False alarms per hour = events in Test-normal sessions /
  Test-normal typing hours (first press to last release).
* Session detection = share of attack sessions with >= 1 alarm event.
* Delay = keystrokes / seconds from the first keystroke of the attack session to the
  last keystroke of the first alarming window (press timestamps, state.csv).
* Sets: `afinal` (24 sessions per split), A_conf `X1` (250), `X2` (120), `N` (24), `R` (24);
  `P` = X1 u X2 u N, set-equal (shares = mean of the three sets; delay quantiles weighted
  1/(3 x detected sessions of the set)).
* Normal scope: M0/M1 use all Test-normal sessions (`normal_*`); ENR uses only the ENR-test
  portion. `*_enrscope` columns give every threshold on the ENR-test portion, so M0/M1/ENR
  can be compared on identical normal data.

## R1_ROWS.csv columns
`split, test, cal, bank, arm, target, thr_method (M0|M1|ENR), target_fpr, rule, threshold, normal_scope`

Normal side (scope = `normal_scope`): `normal_windows, normal_sessions, normal_hours,
normal_window_fpr` (share of windows over threshold), `normal_rule_window_rate` (share of
windows where the rule is true), `normal_events, normal_fa_per_hour,
normal_session_alarm_share` (share of normal sessions with >= 1 event). Same quantities on
the ENR-test portion: `normal_{windows,hours,window_fpr,rule_window_rate,events,fa_per_hour}_enrscope`.

Attack side, for each set S in afinal, X1, X2, N, R, P: `S_sessions, S_detected,
S_session_det, S_window_tpr` (raw window TPR), `S_rule_window_rate,
S_events_per_session, S_delay_keys_median, S_delay_keys_p90, S_delay_sec_median,
S_delay_sec_p90`. Delay statistics are over detected sessions only (NaN if none).

## R1_ARMS.csv columns
Keys: `bank, arm, target` (random_forest | xgboost | mlp | RF+XGB = per-participant mean of
RF and XGB), `set, thr_method, target_fpr, rule, normal_scope`.
Counts: `n_participants` (10), `n_split_rows` (90), `n_splits_no_detection` (splits whose
delay median is undefined; skipped in the delay means).
Metrics (participant macro: mean over the 9 splits of each Test participant, then over
the 10 participants): `session_det_pct, delay_keys_median, delay_keys_p90,
delay_sec_median, delay_sec_p90, window_tpr_pct, rule_window_rate_attack_pct,
events_per_attack_session, fa_per_hour, window_fpr_pct, rule_window_rate_normal_pct,
normal_session_alarm_pct, fa_per_hour_enrscope, window_fpr_enrscope_pct`, and the
participant range `*_pmin / *_pmax` for session detection, FA/h and window FPR.
"delay_*_median" in ARMS = macro mean of per-split medians.

## Verification
* Synthetic selftest of rules, events/refractory, delays, hours (run before every job).
* `R1_CROSSCHECK.csv`: 54 checks / 181,440 pairs against analysis/metrics.py
  (`B_MAIN/METRICS_A3.csv`: delay_keys_median, undetected sessions, 2-of-3 / 3-of-5 session
  and window rates on A_final and Test-normal), runner `RESULTS.csv` (M0 thresholds,
  Test FPR, A_final TPR and session-any at 1/3/5%), B8 M1 rows, and D3 confirmatory rows
  (A_conf window TPR and session-any, Test FPR, M0 and M1). All equal; the largest
  difference is 2.2e-16 (P window TPR, float summation order).
* `verify_bruteforce.py`: loop-based re-implementation (own window-order rebuild of A_conf
  from window.csv, own enrolment split from folder-name chronology, own event state
  machine) on 60 random rows: 1,103 / 1,103 comparisons agree (events, hours, FA/h, ENR
  thresholds, session detection, delay medians in keystrokes and seconds for all sets);
  A_conf order equals the D3 index in 240 / 240 checks.

## Caveats (read before using the numbers)
* Attack sessions are short: A_final 84-96 keystrokes (median 89; 9.5-26.6 s), A_conf
  X1/X2/N 84-89 keystrokes, R 85-98. The first window ends at keystroke 50 and 3-of-5 can
  first fire at keystroke 52, so delays are bounded by the session length and medians are
  conditional on detection. Session detection means "within ~85 keystrokes".
* Test-normal typing time is small: 0.62-3.19 h per participant over all sessions
  (11.8 h total), 0.42-1.99 h in the ENR-test portion; one event in a 0.45 h portion is
  2.2 FA/h.
* ENR: the 1% enrolment threshold gives about 2% window FPR on the ENR-test portion
  (between-session drift). Task confound: for participants with >= 6 sessions the
  enrolment sessions are the chronologically first ones and do not cover the four tasks
  evenly (p004 enrols on korean_typing only; p006 on english + korean typing); see
  `R1_SUMMARY.json` -> `enrollment`. 4-session participants enrol on the first 30% of
  every session (all tasks).
* M1 is not available for MLP (DEVIATIONS A1).
* STAT2448 = bank dir `stage2__cge`.

## Re-running on new score roots
```
source jisa_v2_code/run_env.sh
$JV2_PY drafts/r1/ops_metrics.py --out <dir inside JISA_V2_20261130> \
    --bmain <B_MAIN-like root> [--banks ...] [--m1-root <B8-like root or ''>] \
    --conf-root <D3_CONF-like root> --conf-manifest <A_conf2 manifest> \
    --conf-sets <set names> --union P=<a,b,c> \
    [--conf-scores '{split}/{bank}/{target}/scores_conf.npz'] [--conf-index private/index.npz]
$JV2_PY drafts/r1/aggregate.py --dir <same dir> [--d3rows '' ...]
```
Banks are discovered per split when `--banks` is omitted; unknown bank dirs get their dir
name as arm label. Missing cross-check sources are skipped.
