# R2 prior-work detectors: deviations and operationalisations

Written 2026-11-30 (KST), BEFORE any R2 score or metric was computed. The frozen
definitions are `protocols/R0_DESIGN_V1.json` -> `r2_baselines` (git f5604bc), with
the enrolment split of `r1_definitions.enrollment`. Nothing below changes a frozen
definition. Section A lists infeasible items, section B fixes points the frozen
text leaves open, section C fixes the (descriptive) analysis plan.

## A. Deviations (infeasible items)

None. All four frozen detectors (duckhunt_speed, isolation_forest, mahalanobis,
scaled_manhattan_user) are computed exactly as written, on the existing 90 splits,
A_final, A_conf (X1, X2, N, R) and the D2 SBU external-normal windows. No Aalto data
and no new attack data are used. No fitted model is saved.

## B. Operationalisations of under-specified points (fixed before computing)

B1. Inputs (identical to transfer/runner.py and d3/score_conf.py). Per split:
`R.split_inputs(split)`; `_load_frozen_normal_splits(...)` -> train_raw, cal, test;
`train = apply_rule(train_raw, "equal", 20261107)`; `norm = db._fit_normalizer(train)`;
612-d features `db._full_features(ds, norm)`. "Train-normal" for isolation_forest and
mahalanobis = the balanced Train-normal `train` (the same normal windows the B_MAIN
targets were fitted on). A_final = the runner's `afinal` windows (split A_final
manifest, `FeatureV2WindowDataset.from_paths` order). A_conf set k = from_paths over the
manifest's window paths of set k (as d3/score_conf.py). SBU = non-excluded rows of
D2_EXT_NORMAL/SBU_MANIFEST.jsonl (hash-checked), from_paths order. Gates (run aborts on
failure): Test-normal, Calibration-normal and A_final window order (session, window_id,
start_k) must equal B_MAIN/<split>/private/window_index.npz and the lengths of
B_MAIN scores.npz `test`/`cal`/`afinal`; for the default A_conf manifest the per-set
session sequence and the SBU participant sequence must equal
D3_CONF/<split>/private/index.npz.

B2. duckhunt_speed: score = un-normalised `press_rate_hz` (index 0 of the 12-d
WINDOW_CONTEXT_FEATURES block, read from the window's raw context vector before the
normaliser); higher = more attack-like; no training.

B3. isolation_forest: sklearn 1.7.2 `IsolationForest(n_estimators=300,
random_state=20261107)`, every other argument at its default (max_samples='auto',
contamination='auto', max_features=1.0, bootstrap=False, n_jobs=None), fitted on the
float32 612-d normalised Train-normal; score = `-score_samples(X)`.

B4. mahalanobis: sklearn `LedoitWolf()` (defaults, assume_centered=False) fitted on the
612-d normalised Train-normal cast to float64; score = `LedoitWolf.mahalanobis(X)`,
which is the squared Mahalanobis distance.

B5. scaled_manhattan_user: 24 features per window = the 12 raw window-context features
+ the 12 per-feature means over the 50 keystrokes of the raw 50x12 sequence block
(un-normalised: the split normaliser is a per-feature affine median/IQR map, so it would
only change the role of the 1e-6 guard, and the raw version keeps the per-user detector
independent of other participants' data). mean_j = enrolment mean; MAD_j = MEAN absolute
deviation about mean_j (Killourhy & Maxion 2009 scaled Manhattan; the frozen formula
centres on the mean, so MAD is read as mean absolute deviation, not median absolute
deviation). score = sum_j |x_j - mean_j| / (MAD_j + 1e-6). The template depends only on
the Test participant's enrolment windows, so its scores are identical across the 9
splits of a Test participant except for the Calibration-normal scores.

B6. Enrolment split ("R1 split"): adopted verbatim from R1_OPS/DEVIATIONS.md B6
(implemented independently in prior_detectors.py): chronology = session_summary.json
`started_wall_time_ns`; >= 6 sessions: n_enrol = round(n/3) (n = 6, 8, 16, 20 ->
2, 3, 5, 7), all windows of the enrolment sessions enrol, all windows of the other
sessions are ENR-test; 4 sessions: per session N = number of keystroke rows in
state.csv, B = round(0.3 N) (Python round; the three exact .5 cases, N = 2645, 3165,
3105, resolve upward, i.e. identical to half-up), enrolment windows end_k <= B-1,
ENR-test windows start_k >= B+50, windows in between unused.

B7. Thresholds and scopes.
  * M0 (all detectors): Calibration-normal quantile at 1/3/5% via
    `quantile_threshold` (np.quantile(cal, 1-f, method="higher")); alarm iff score > thr.
  * scope "full" (duckhunt_speed, isolation_forest, mahalanobis): negatives = all
    Test-normal windows (identical set/order to B_MAIN scores.npz["test"]), as in
    B_MAIN/D3.
  * scope "enr" (all four detectors): negatives = ENR-test windows only.
    scaled_manhattan_user is reported ONLY in scope "enr" (its enrolment windows are its
    training data).
  * ENR threshold (scope "enr", all four detectors): quantile of the detector's scores
    on the Test participant's enrolment windows (in-sample for scaled_manhattan_user,
    as R1 defines it), f = 1/3/5%.
  * scaled_manhattan_user under M0 scores the Calibration participant's windows against
    the Test participant's template (a foreign-user calibration). It is reported because
    M0 is the common rule of the paper; ENR is the per-user rule of R1. Both are reported
    and neither is selected after seeing results.
  * Attack windows (A_final, A_conf) and SBU windows are always complete sets; the
    enrolment split applies only to Test-normal windows.

B8. Metrics per detector x split x scope (same definitions as analysis/metrics.py for
A_final and d3/analyze_conf.py for A_conf): Test-normal FPR at M0 (and ENR); per attack
set TPR at 1/3/5%, McClish-standardised pAUC at FPR <= 5% and <= 1%
(roc_auc_score(max_fpr)), AUROC, oracle TPR at a Test-normal 1% threshold (diagnostic),
session-any detection at 1%, per-scenario/per-family TPR at M0 1%; A_final metrics use
unweighted roc_auc_score (as metrics.py), A_conf metrics use the D3 `wauc` with unit
weights; P = X1 u X2 u N with set-equal weights 1/(3 n_set) (D3); SBU user-macro FPR
(mean over SBU users of the per-user share of windows over the threshold) at 1/3/5%.
M1 (OOF) thresholds are not part of R2 and are not computed.

B9. Participant macro: per Test participant mean over its 9 splits, then mean over the
10 Test participants (analysis/report_b.py, d3/analyze_conf.py).

B10. Comparison with the existing banks (R2_VS_BMAIN.csv) READS D3_CONF/ANALYSIS/D3_ARMS.csv
(fractions; multiplied by 100 for the table) and B_MAIN/REPORT_B_ARMS.csv (already in
percent). REPORT_B_ARMS holds RF+XGB (RF_XGB_mean) only for pAUC5; the other RF+XGB
A_final cells are filled with the mean of the read RF and XGB values (exact, because the
participant macro is linear) and are marked `derived_mean_of_read_RF_XGB`.

B11. Matched-scope diagnostic (R2_BANKS_ENRSCOPE.csv): because scaled_manhattan_user is
evaluated on ENR-test windows only, the banks GG, STAT960 and H_GG (RF, XGB) are also
evaluated on the same ENR-test windows from their SAVED scores (B_MAIN scores.npz
test/afinal/thresholds and D3_CONF scores_conf.npz); no model is re-run. Diagnostic only.

B12. Storage: per split one compressed float64 score file R2_PRIOR/SCORES/<split>/scores.npz
(detector x set) plus integer index codes (no session or user identifiers) in
SCORES/<split>/private/index.npz; no models. Code lives in drafts/r2/.

B13. Reuse: a new attack manifest (JSON {"windows": [{"set", "window_path",
"window_sha256"}]} or JSONL of such rows) is scored with
`prior_detectors.py score --attack-manifest <file> --out <new dir>` and analysed with
`prior_detectors.py analyze --out <new dir> --primary <sets>`, without code changes.

## C. Analysis plan (descriptive; R0 fixes no R2 hypothesis)

C1. Headline: participant-macro pAUC5, Test-normal FPR and TPR at Calibration 1% for the
four prior detectors vs GG, STAT960, H_GG (RF, XGB, RF+XGB) on A_final and A_conf P, X1,
X2, N (and R), and SBU user-macro FPR at Calibration 1%.

C2. Contrasts (R2_CONTRASTS.csv, descriptive): prior detector minus comparator bank
(H_GG, GG, STAT960; per-participant mean of RF and XGB), metrics AF_pauc5, P_pauc5,
X1_pauc5, X2_pauc5, N_pauc5, R_pauc5, test_fpr_M0_1, AF_tpr_M0_1, P_tpr_M0_1,
sbu_fpr_M0_1. Exact two-sided sign-flip over the 10 Test participants
(analysis/stats.paired_contrast, bootstrap seed 20261130), Holm across the four prior
detectors within each (metric, comparator). The global detectors use scope "full" against
the banks' read per-split values (D3_ROWS.csv, B_MAIN METRICS_A3.csv/RESULTS.csv); for
scaled_manhattan_user the threshold-free and Test-FPR metrics are compared on the
matched ENR-test scope (B11), TPR and SBU FPR at M0 are scope-free. Every contrast is
reported.
