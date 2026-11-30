# R1 operational metrics: deviations and operationalisations

Written 2026-11-30 15:47 KST, BEFORE any R1 metric was computed. The frozen
definitions are `protocols/R0_DESIGN_V1.json` -> `r1_definitions` (git f5604bc).
Nothing below changes a frozen definition; section A lists the one thing that
cannot be computed, section B fixes points that the frozen text leaves open.

## A. Deviations (infeasible items)

A1. **M1 (OOF pooled) thresholds for the MLP target are not computed.**
`B8_OOF/<split>/ROWS.csv` (b8/oof_threshold.py, B8 protocol) holds M1_oof8
thresholds only for random_forest and xgboost. An MLP M1 threshold would need
4 new out-of-fold MLP fits per split x bank (4,320 fits), i.e. new models, which
is outside R1 (a metrics step over existing scores). R1 therefore reports M1
for RF and XGB only; MLP rows exist for M0 and ENR.

## B. Operationalisations of under-specified points (fixed before computing)

B1. Window order and keystroke indexing. Windows of a session are ordered by
window_id (verified: stride 1 keystroke, contiguous, 50 keystrokes per window,
start_k = 1 for the first window, keystroke_index in state.csv is 0-based and
consecutive). A window's decision time is its last keystroke `end_k`.

B2. k-of-n rules ("any" = 1-of-1, 2-of-3, 3-of-5) are evaluated over the last n
windows of the same session; at the start of a session only the windows that
exist are counted (identical to analysis/metrics.py `kofn_alarm`).

B3. Alarm events. Let t be the windows where the rule is true. The first such
window in a session starts an event. A later rule-true window starts a new event
iff the rule was false on >= 50 consecutive keystrokes before it, i.e.
`end_k(current) - end_k(previous rule-true window) - 1 >= 50`.
Events never span sessions (every session starts with no event).

B4. Detection delay. First alarming window = first window of the session where
the rule is true (= start of the first event).
keys = end_k(first alarming window) - k0, where k0 is the first keystroke of the
session (smallest keystroke_index in its state.csv; 0). This equals the
`delay_keys` convention of analysis/metrics.py.
seconds = (press_timestamp(end_k) - press_timestamp(k0)) / 1e9 from state.csv.
Per split the median (and p90) is taken over detected sessions only; undetected
sessions are counted separately. A split with no detected session has an
undefined median; participant-macro means then skip it and the number of
skipped splits is reported.

B5. Typing hours = (max release_timestamp_ns - min press_timestamp_ns) over the
session's state.csv rows ("first press to last release"). The last row's release
is not always the maximum, hence max.

B6. Enrolment split (ENR), per Test participant, using the participant's normal
sessions as they appear in the split's Test-normal windows:
  * chronology = session_summary.json `started_wall_time_ns` (verified identical
    to folder-name order for all 10 participants);
  * >= 6 sessions: n_enrol = floor(n / 3 + 0.5), the nearest integer (n = 6, 8, 16, 20
    occur -> 2, 3, 5, 7 enrolment sessions; no .5 ties are possible);
    all windows of enrolment sessions enrol, all windows of the remaining sessions
    are ENR-test windows;
  * 4 sessions (no participant has 5): per session N = number of keystrokes in
    state.csv, boundary B = floor(0.3 * N + 0.5) (round half up); keystrokes 0..B-1 are enrolment;
    enrolment windows are windows with end_k <= B-1; ENR-test windows are windows
    with start_k >= B + 50; windows in between are unused;
  * threshold = np.quantile(enrolment scores, 1 - f, method='higher'), alarm if
    score > threshold (same convention as M0's quantile_threshold), f = 1/3/5%.
  * ENR-test typing hours: for whole test sessions as B5; for a 4-session
    participant's test portion = max release - press time of the first keystroke
    of the first ENR-test window (start_k), mirroring B5 which also counts the
    keystrokes before the first full window.
  * Normal FPR / false alarms under ENR use only the ENR-test windows/hours.
    For comparability, M0 and M1 are ALSO reported on the same ENR-test portion
    (columns with suffix `_enrscope`); the primary M0/M1 normal metrics use all
    Test-normal sessions.
  * Disclosure (task confound): the four normal tasks (korean_typing,
    english_typing, free_writing, coding_controlled) are not balanced between
    enrolment and test portions for >= 6-session participants; the composition
    is reported in R1_SUMMARY.json.

B7. A_conf descriptive analysis. A_conf window order is reconstructed exactly
as d3/score_conf.py builds it (FeatureV2WindowDataset.from_paths over the
manifest's window paths of each set, which sorts the paths); the reconstructed
session sequence must equal D3_CONF/<split>/private/index.npz `<set>_session`
for every split, otherwise the run aborts. No model is re-run; only saved scores
are read.

B8. P = X1 u X2 u N, set-equal: a per-split P metric is the unweighted mean of
the three set metrics for shares/rates (session detection, window TPR); for
delay medians/p90 a weighted quantile over the pooled detected sessions with
weight 1/(3 * detected sessions in the set) is used.

B9. Participant-macro: per Test participant mean over its 9 splits, then mean
over the 10 participants (as analysis/report_b.py, d3/analyze_conf.py). The
RF+XGB row averages RF and XGB per participant before the participant mean.

B10. STAT2448 is stored under bank dir `stage2__cge` (not `spec__STAT2448`).
