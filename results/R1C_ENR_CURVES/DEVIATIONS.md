# R1c enrolment-threshold operating curves: operationalisations and deviations

Written 2026-11-30 16:49 KST, BEFORE any R1c number was computed. Definition: step brief
(R1b grid f in {0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05} x rules any / k2of3 / k3of5,
with the Test participant's per-user ENROLMENT threshold instead of the Calibration
threshold; deployable choice from the enrolment-portion FA/h). All R1 operationalisations
(`R1_OPS/DEVIATIONS.md` B1-B10) and the R1b ones that apply (`R1B_CURVES/DEVIATIONS.md`
C3-C5, C7) are kept; metric primitives are imported unchanged from
`drafts/r1/ops_metrics.py` (enrollment_split, enr_threshold, build_table, normal_metrics,
attack_metrics, build_conf_tables) and the selection / macro helpers from
`drafts/r1b/curves.py`.

## A. Deviations (infeasible items)

None known before computing.

## E. Operationalisations

E1. Enrolment split and threshold exactly as R1 B6: Test participant's normal sessions
of the split, chronology by `started_wall_time_ns`; >= 6 sessions -> the first
floor(n/3 + 0.5) sessions enrol (whole sessions); 4 sessions -> per session the first
B = floor(0.3 N + 0.5) keystrokes enrol (windows with end_k <= k0 + B - 1), ENR-test
windows start at start_k >= k0 + B + 50. thr(f) = np.quantile(enrolment-window scores,
1 - f, method="higher") (`ops_metrics.enr_threshold`); alarm iff score > thr. For f in
{0.01, 0.03, 0.05} thr(f) must equal R1's ENR threshold (cross-check).

E2. Enrolment-portion false alarms (in-sample: the same scores set the threshold).
Windows = enrolment windows only; rules, events and the 50-keystroke refractory as R1
B2/B3, per session. Typing hours of the enrolment portion:
  * >= 6-session participants: whole enrolment sessions, R1 B5 (first press to last
    release of the session), as computed by `ops_metrics.build_table`;
  * 4-session participants: per session, keystrokes k0 .. k0 + B - 1 (the enrolment
    keystrokes of B6, including those before the first full window, mirroring B5):
    hours = (max release_timestamp_ns over those keystrokes - min press_timestamp_ns
    over those keystrokes) / 3.6e12; summed over the four sessions. (build_table would
    count the session's last release, which belongs to the ENR-test part.)
  FA/h = enrolment events / enrolment hours. One event in a 4-session participant's
  enrolment portion (about 0.2 h) is about 5 FA/h; this resolution is reported.

E3. Test side = the ENR-test portion only (R1 `normal_scope = enr_test`: windows,
sessions, hours by R1 B6 / B5, window FPR, rule rate, events, FA/h, session-alarm
share). Windows between the two portions (4-session participants) are unused.

E4. Attack side: A_final and A_conf X1, X2, N, R scored against the split's ENR
threshold (same tables as R1 / R1b); session detection = share of sessions with >= 1
alarm event; P = set-equal mean of X1, X2, N session detection.

E5. Deployable summary, per split x bank x target and L in {1.0, 2.0}: the first grid
point in the order largest f, then any > k2of3 > k3of5, whose ENROLMENT-portion FA/h
<= L (inclusive, raw float64); none -> fallback f = 0.001 with k3of5, flagged. Reported
at the choice: enrolment FA/h, ENR-test FA/h, ENR-test window FPR, session-alarm share,
session detection of every set. Participant macro: mean over a participant's 9 splits,
then over the 10 participants (R1 B9); participant min / max reported. No oracle summary
is part of R1c.

E6. Cross-checks after computing (CURVE_CROSSCHECK.csv): (a) for f in {0.01, 0.03, 0.05}
all overlapping columns equal R1_ROWS ENR rows (threshold; normal_* of scope enr_test vs
test_*; sessions / detected / session detection of afinal, X1, X2, N, R, P);
(b) enrolment / ENR-test window counts and ENR-test hours equal R1 `_ENR_SPLIT.json`;
(c) for >= 6-session participants the enrolment hours equal the sum of R1-B5 session
hours (by construction) and enrolment + ENR-test hours equal R1 all-test hours;
(d) independent loop re-computation on sampled rows (verify_r1c.py: own enrolment split
from folder-name chronology, own order-statistic threshold, own release-based enrolment
hours, loop event state machine from drafts/r1/verify_bruteforce.py).
