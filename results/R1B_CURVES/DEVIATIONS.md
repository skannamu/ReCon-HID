# R1b operating curves: operationalisations and deviations

Written 2026-11-30 16:40 KST, BEFORE any R1b number was computed. The R1b definition is
the one fixed in the step brief (thresholds from Calibration-normal quantiles at
f in {0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05}, rules any / k2of3 / k3of5,
summaries (i) deployable and (ii) oracle). All R1 operationalisations
(`R1_OPS/DEVIATIONS.md` B1-B5, B7-B10: window order, k-of-n at session start, alarm
events with a 50-keystroke refractory, typing hours, A_conf order rebuild, set-equal P,
participant macro, STAT2448 = `stage2__cge`) are kept unchanged and are executed by
importing `drafts/r1/ops_metrics.py` (build_table, rule_alarm via normal_metrics /
attack_metrics, alarm_events, build_conf_tables, normal_session_info). The R1 ENR and
M1 threshold methods are not part of R1b.

## A. Deviations (infeasible items)

None known before computing.

## C. Operationalisations of points the brief leaves open

C1. Threshold. thr(f) = np.quantile(cal.astype(float64), 1 - f, method="higher") over ALL
Calibration-normal window scores of the split x bank x target (`scores.npz['cal']`);
alarm iff score > thr (same convention as the runner's `quantile_threshold` and R1 M0).
For f in {0.01, 0.03, 0.05} thr(f) must equal `scores.npz['thresholds']` (runner M0),
otherwise the run aborts. Scores of other roots (e.g. float32 dev scores) are cast to
float64 before comparison. Tied scores can make the realised Calibration window FPR
smaller than f; it is reported (`cal_window_fpr`).

C2. Calibration-normal side. Windows = `private/window_index.npz` `cal_*` arrays (all
windows of the Calibration participant's normal sessions as used by the runner), ordered
and timed exactly as Test-normal in R1 (state.csv of the Calibration participant's
sessions in normal_n10_clean via `ops_metrics.normal_session_info`; hours = first press
to last release per session, R1 B5). Events, rules and refractory as R1 B2/B3. These
numbers are in-sample for the threshold (the same scores set it). The run aborts if the
cal windows are not all from the split's Calibration participant.

C3. Test-normal side = all Test-normal sessions of the split (R1 normal scope
`all_test_sessions`); no enrolment portion. Columns: windows, sessions, hours, window
FPR (share of windows over threshold), rule-true window rate, events, FA/h, share of
normal sessions with >= 1 event.

C4. Attack side. A_final (24 sessions per split, R1 tables) and A_conf X1, X2, N, R
(order rebuilt from the manifest as R1 B7; the rebuilt session sequence must equal the
score root's `private/index.npz` `<set>_session` or, when that file does not exist, the
`<set>_session` array stored in the score npz; if neither exists the run aborts).
Session detection = share of sessions with >= 1 alarm event (equivalently >= 1
rule-true window). P = X1 u X2 u N set-equal: P session detection = unweighted mean of
the three set shares (R1 B8); P_sessions / P_detected are plain sums (informational).
Delays and window TPRs are not part of R1b and are not computed.

C5. Summary (i) deployable, per split x bank x target and FA limit L in {1.0, 2.0}:
candidates are the 21 grid points ordered by f descending, then rule any, k2of3,
k3of5; the first candidate with Calibration FA/h <= L (inclusive, raw float64, no
rounding) is chosen. If none qualifies, f = 0.001 with k3of5 is used and the split is
flagged `fallback` (its Calibration FA/h is then > L). The choice uses only
Calibration-participant normal data. Reported at the choice: Calibration FA/h, Test
FA/h, Test window FPR, Test session-alarm share and session detection for every
attack set. "Most sensitive" means the order above, not measured detection; a
qualifying point with a smaller f or stricter rule can detect more and is not chosen.
The per-split choice is stored in CURVE_ROWS (`deploy_L1`, `deploy_L2`, and the
`*_fallback` flags).

C6. Summary (ii) oracle (uses Test normal; NOT deployable, reference only). For each
Test participant p and grid point g: participant mean over p's 9 splits of Test FA/h and
of session detection of attack set S. Qualifying points: participant-mean Test FA/h
<= L (inclusive). Oracle(p, S) = max over qualifying g of the participant-mean session
detection of S; every set S (afinal, X1, X2, N, R, P) is maximised separately, so the
maximising g can differ between sets. The reported g breaks ties in the C5 order
(largest f, then any > k2of3 > k3of5). If no grid point qualifies for p, Oracle(p, S)
= 0 (a threshold above every score has zero alarms and zero detection), flagged
`no_qualifying_point`; the number of such participants is reported. The macro value is
the mean of Oracle(p, S) over the 10 participants. One grid point is applied to all 9
splits of p; the oracle is computed separately per bank x target and per FA limit.

C7. Participant macro (R1 B9): mean over a Test participant's 9 splits, then mean over
the 10 participants; participant min / max are reported. Per-participant values:
CURVE_PARTICIPANT.csv (every grid point) and the `level = participant` rows of
SUMMARY_DEPLOYABLE.csv / SUMMARY_ORACLE.csv.

C8. Reuse on other roots. The driver takes the score root, banks, targets, seed, the
attack-set root / manifest / set names / score file template / index file and the union
definition as CLI arguments. Sets other than attack sets (e.g. `SBU` in dev score files)
are not read. A missing `afinal` array in a score file skips A_final for that root.

C9. Cross-checks run after computing (results in CURVE_CROSSCHECK.csv; any mismatch is
reported, not hidden): (a) for f in {0.01, 0.03, 0.05} all overlapping columns equal the
R1 M0 rows of R1_OPS/R1_ROWS.csv (threshold, normal windows / sessions / hours / window
FPR / rule rate / events / FA/h / session-alarm share, and sessions / detected / session
detection of afinal, X1, X2, N, R, P); (b) the Calibration windows / sessions / hours of
participant p equal R1's Test-normal windows / sessions / hours of p; (c) cal window FPR
<= f in every row; (d) an independent loop implementation (drafts/r1/verify_bruteforce.py
functions) re-computes Calibration and Test events / hours / FA/h and session detection
for a random sample of rows, including the f values not covered by R1.

## D. Addendum (2026-11-30 16:50 KST, after the first computation; no effect on the B_MAIN / D3_CONF numbers)

D1. For future roots whose attack-set score files carry neither `private/index.npz` nor
`<set>_session` arrays (the R6_MAIN/dev files written by r5/score_dev.py), C4 would abort.
The opt-in flag `--conf-order-by-construction` accepts such files because r5/score_dev.py
and d3/score_conf.py build each set's window order with the same
`FeatureV2WindowDataset.from_paths` call over the same manifest that
`ops_metrics.build_conf_tables` uses; score lengths are still checked. The B_MAIN /
D3_CONF run does not use the flag (the index file exists for all 90 splits).
D2. Oracle rows are omitted (not set to 0) for a set that has no scores at all for a
bank x target (possible on R6 roots where some banks have no dev scores); C6's
zero rule applies only when scores exist but no grid point qualifies.
