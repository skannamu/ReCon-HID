#!/usr/bin/env python3
"""R2 prior-work detector baselines (protocols/R0_DESIGN_V1.json -> r2_baselines).

Detectors (frozen definitions; operationalisations in R2_PRIOR/DEVIATIONS.md):
  duckhunt_speed         raw window press rate (keys/s)
  isolation_forest       IsolationForest(n_estimators=300, random_state=20261107) on the
                         612-d normalised Train-normal; score = -score_samples
  mahalanobis            Ledoit-Wolf Gaussian on the 612-d Train-normal; squared distance
  scaled_manhattan_user  per-user template on the Test participant's enrolment windows
                         (R1 split); 12 raw context + 12 per-feature sequence means

Subcommands
  score    --splits S1 S2 ... --out DIR [--attack-manifest M] [--sets ...] [--no-sbu]
           Fits the detectors per split (inputs identical to transfer/runner.py and
           d3/score_conf.py), scores Calibration/Test normal, A_final, every set of the
           attack manifest and the D2 SBU windows; writes DIR/SCORES/<split>/scores.npz,
           DIR/SCORES/<split>/private/index.npz (integer codes only) and RECEIPT.json.
           No model is saved.
  analyze  --out DIR [--primary X1 X2 N] [--compare]
           Computes per-split rows, participant-macro arms, (optionally) the comparison
           with the existing banks, the matched-scope bank diagnostic and the contrasts.

A new attack set is scored by pointing --attack-manifest at a new manifest
(JSON {"windows": [{"set", "window_path", "window_sha256"}, ...]} or JSONL rows) with a
new --out directory; no code change is needed.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import os
import shutil
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE_ROOT = Path("/home/js/reconhid_claude_workspace/working/jisa_v2_code")
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "analysis"))
from transfer import runner as R  # noqa: E402
import stats as S  # noqa: E402

OUT_ROOT = R.V2_OUT_ROOT
B_MAIN = OUT_ROOT / "B_MAIN"
D3 = OUT_ROOT / "D3_CONF"
D2 = OUT_ROOT / "D2_EXT_NORMAL"
DEFAULT_MANIFEST = OUT_ROOT / "D1_CONF/A_CONF_MANIFEST.json"
R0_DESIGN = CODE_ROOT / "protocols/R0_DESIGN_V1.json"
SEED = 20261107
TFPRS = (0.01, 0.03, 0.05)
DETECTORS = ("duckhunt_speed", "isolation_forest", "mahalanobis", "scaled_manhattan_user")
GLOBAL_DETECTORS = DETECTORS[:3]
SM_EPS = 1e-6
MIN_FREE_GB = 21.0
FROZEN_R2 = {
    "duckhunt_speed": "score = window press rate (keys/s); threshold at Calibration-normal quantile (DuckHunt-style max-speed rule)",
    "isolation_forest": "IsolationForest(n_estimators=300, random_state=20261107) on Train-normal 612-d (same normaliser); score = -score_samples",
    "mahalanobis": "Ledoit-Wolf Gaussian on Train-normal 612-d; score = squared Mahalanobis distance",
    "scaled_manhattan_user": "per-user enrolment windows (R1 split); score = sum_j |x_j - mean_j| / (MAD_j + 1e-6) over the 12 window-context features and per-feature means of the 50x12 block",
}


def tag(f):
    return str(int(round(f * 100)))


def disk_ok(path):
    free = shutil.disk_usage(path).free / 1e9
    R.need(free >= MIN_FREE_GB, f"only {free:.1f} GB free (< {MIN_FREE_GB})")
    return free


def check_frozen():
    d = json.loads(R0_DESIGN.read_text())
    R.need(d["status"] == "frozen", "R0 design not frozen")
    R.need(d["r2_baselines"] == FROZEN_R2, "r2_baselines text differs from the implemented definitions")
    return R.sha(R0_DESIGN)


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def load_ds(paths):
    from src.data_v2 import FeatureV2WindowDataset
    ds, _ = FeatureV2WindowDataset.from_paths(paths)
    return ds


def read_manifest(path):
    """set -> list of window paths (hash-checked when a hash is given)."""
    p = Path(path)
    txt = p.read_text()
    try:
        obj = json.loads(txt)
        rows = obj["windows"] if isinstance(obj, dict) else obj
    except json.JSONDecodeError:
        rows = [json.loads(l) for l in txt.splitlines() if l.strip()]
    out = defaultdict(list)
    for w in rows:
        if w.get("excluded"):
            continue
        wp = Path(w["window_path"])
        if w.get("window_sha256"):
            R.need(R.sha(wp) == w["window_sha256"], "attack window hash")
        out[str(w["set"])].append(wp)
    R.need(out, "empty attack manifest")
    return dict(out)


def codes(values):
    _, inv = np.unique(np.asarray(values), return_inverse=True)
    return inv.astype(np.int32)


def raw_ctx(ds):
    return ds.context_array.astype(np.float64)


def sm_features(ds):
    """12 raw context features + 12 per-feature means of the raw 50x12 block."""
    return np.concatenate([ds.context_array.astype(np.float64),
                           ds.sequence_array.astype(np.float64).mean(axis=1)], axis=1)


def _state_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


def enrolment_split(test_ds, participant):
    """R1 split (R1_OPS/DEVIATIONS.md B6). Returns (enrol mask, enr-test mask, info)."""
    sess = np.array([s.session_id for s in test_ds])
    start = np.array([s.start_keystroke_index for s in test_ds], dtype=np.int64)
    end = np.array([s.end_keystroke_index for s in test_ds], dtype=np.int64)
    R.need(all(s.participant_id == participant for s in test_ds), "Test participant mismatch")
    proot = R.NORMAL_ROOT / participant
    uniq = sorted(set(sess.tolist()))
    t0 = {}
    for u in uniq:
        summ = json.loads((proot / u / "session_summary.json").read_text())
        R.need(summ["session_id"] == u, "session summary id")
        t0[u] = int(summ["started_wall_time_ns"])
    chrono = sorted(uniq, key=lambda u: t0[u])
    n = len(chrono)
    enrol = np.zeros(len(sess), bool)
    test = np.zeros(len(sess), bool)
    info = dict(n_sessions=n)
    if n >= 6:
        ne = int(round(n / 3))
        es = set(chrono[:ne])
        enrol = np.isin(sess, list(es))
        test = ~enrol
        info.update(rule="sessions_first_third", n_enrol_sessions=ne)
    else:
        R.need(n == 4, f"{participant}: {n} sessions (rule defined for 4 or >= 6)")
        bounds = []
        for u in chrono:
            N = _state_rows(proot / u / "state" / "state.csv")
            B = int(round(0.3 * N))
            m = sess == u
            enrol |= m & (end <= B - 1)
            test |= m & (start >= B + 50)
            bounds.append(dict(keystrokes=N, boundary=B))
        info.update(rule="keystrokes_first_30pct", sessions=bounds)
    R.need(not (enrol & test).any(), "enrol/test overlap")
    info.update(n_enrol_windows=int(enrol.sum()), n_enrtest_windows=int(test.sum()),
                n_unused_windows=int((~enrol & ~test).sum()))
    return enrol, test, info


# ---------------------------------------------------------------------------
# detectors
# ---------------------------------------------------------------------------
def fit_detectors(x_norm612, enrol_raw):
    from sklearn.covariance import LedoitWolf
    from sklearn.ensemble import IsolationForest
    iforest = IsolationForest(n_estimators=300, random_state=SEED).fit(x_norm612)
    lw = LedoitWolf().fit(x_norm612.astype(np.float64))
    mu = enrol_raw.mean(axis=0)
    mad = np.abs(enrol_raw - mu).mean(axis=0)
    return dict(
        duckhunt_speed=lambda ds, x: raw_ctx(ds)[:, 0],
        isolation_forest=lambda ds, x: -iforest.score_samples(x).astype(np.float64),
        mahalanobis=lambda ds, x: lw.mahalanobis(x.astype(np.float64)).astype(np.float64),
        scaled_manhattan_user=lambda ds, x: (np.abs(sm_features(ds) - mu) / (mad + SM_EPS)).sum(axis=1),
    ), dict(lw_shrinkage=float(lw.shrinkage_), sm_zero_mad_features=int((mad == 0).sum()))


def _idx_equal(ds, bidx, name):
    return (np.array_equal(np.array([s.session_id for s in ds]), bidx[f"{name}_session"])
            and np.array_equal(np.array([s.window_id for s in ds], dtype=np.int64), bidx[f"{name}_window_id"])
            and np.array_equal(np.array([s.start_keystroke_index for s in ds], dtype=np.int64), bidx[f"{name}_start_k"]))


def score_split(split, out_root, attack_sets, sbu_ds, manifest_is_default):
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.journal_extension import detector_baselines as db
    from src.features.schema import WINDOW_CONTEXT_FEATURES
    from transfer.normal_rules import apply_rule

    out = out_root / "SCORES" / split
    if (out / "DONE").is_file():
        print("SKIP_DONE", split, flush=True)
        return
    t0 = time.monotonic()
    free = disk_ok(out_root)
    R.need(WINDOW_CONTEXT_FEATURES[0] == "press_rate_hz", "press rate index")
    info = R.split_inputs(split)
    train_raw, cal, test = _load_frozen_normal_splits(
        dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"], parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", SEED)
    norm = db._fit_normalizer(train)
    x_norm = db._full_features(train, norm)
    af = load_ds(info["attack_paths"])
    R.need(all(s.label == "attack" and s.scenario in info["heldout_families"] for s in af), "A_final labels")

    # ---- gates: identical Test/Calibration/A_final windows as the runner ----
    bidx = np.load(B_MAIN / split / "private/window_index.npz")
    bsc = np.load(B_MAIN / split / "rq2__recon_hid/random_forest" / f"seed{SEED}" / "scores.npz")
    gates = {}
    for name, ds in (("test", test), ("cal", cal), ("afinal", af)):
        R.need(len(ds) == len(bsc[name]), f"{name}: length differs from B_MAIN scores.npz")
        R.need(_idx_equal(ds, bidx, name), f"{name}: window order differs from B_MAIN window_index")
        gates[name] = dict(n=len(ds), order_equal_to_bmain=True)
    sets = dict(cal=cal, test=test, AF=af)
    for k, ds in attack_sets.items():
        sets[k] = ds
    if sbu_ds is not None:
        sets["SBU"] = sbu_ds
    if manifest_is_default:
        didx = np.load(D3 / split / "private/index.npz")
        dsc = np.load(D3 / split / "rq2__recon_hid/random_forest/scores_conf.npz")
        for k, ds in attack_sets.items():
            R.need(len(ds) == len(dsc[k]) and np.array_equal(np.array([s.session_id for s in ds]), didx[f"{k}_session"]),
                   f"{k}: order differs from D3")
            gates[k] = dict(n=len(ds), order_equal_to_d3=True)
        if sbu_ds is not None:
            R.need(len(sbu_ds) == len(dsc["SBU"]) and np.array_equal(
                np.array([s.participant_id for s in sbu_ds]), didx["SBU_participant"]), "SBU order differs from D3")
            gates["SBU"] = dict(n=len(sbu_ds), order_equal_to_d3=True)

    enrol, enrtest, enr_info = enrolment_split(test, info["test"])
    dets, fit_info = fit_detectors(x_norm, sm_features(test)[enrol])
    res = {}
    timing = {}
    for name, ds in sets.items():
        x = db._full_features(ds, norm)
        R.need(x.shape[1] == 612, "612-d")
        for d in DETECTORS:
            tt = time.monotonic()
            v = np.asarray(dets[d](ds, x), dtype=np.float64)
            R.need(v.shape == (len(ds),) and np.isfinite(v).all(), f"non-finite {d} {name}")
            res[f"{d}__{name}"] = v
            timing[f"{d}__{name}"] = round(time.monotonic() - tt, 2)
    res["test_enrol"] = enrol
    res["test_enrtest"] = enrtest
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "scores.partial.npz"
    np.savez_compressed(tmp, **res)
    os.replace(tmp, out / "scores.npz")
    priv = out / "private"
    priv.mkdir(mode=0o700, exist_ok=True)
    meta = dict(AF_session=codes([s.session_id for s in af]), AF_scenario=np.array([s.scenario for s in af]),
                AF_window_id=np.array([s.window_id for s in af], dtype=np.int64),
                test_session=codes([s.session_id for s in test]))
    for k, ds in attack_sets.items():
        meta[f"{k}_session"] = codes([s.session_id for s in ds])
        meta[f"{k}_scenario"] = np.array([s.scenario for s in ds])
    if sbu_ds is not None:
        meta["SBU_user"] = codes([s.participant_id for s in sbu_ds])
    tmp = priv / "index.partial.npz"
    np.savez_compressed(tmp, **meta)
    os.replace(tmp, priv / "index.npz")
    os.chmod(priv / "index.npz", 0o600)
    import sklearn
    R.atomic_json(out / "RECEIPT.json", dict(
        split=split, test=info["test"], cal=info["cal"], gates=gates, enrolment=enr_info,
        n=dict(train_normal=len(train), **{k: len(v) for k, v in sets.items()}),
        attack_sets=sorted(attack_sets), sbu=sbu_ds is not None, fit=dict(lw_shrinkage=fit_info["lw_shrinkage"],
                                                                         sm_zero_mad_features=fit_info["sm_zero_mad_features"]),
        timing_s=timing, seconds=round(time.monotonic() - t0, 1), free_gb_at_start=round(free, 1),
        script_sha256=R.sha(Path(__file__)), r0_design_sha256=R.sha(R0_DESIGN), sklearn=sklearn.__version__,
        threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", split, round(time.monotonic() - t0, 1), flush=True)


def cmd_score(a):
    check_frozen()
    out_root = Path(a.out).resolve()
    R.need(R.within(out_root, OUT_ROOT) and out_root != OUT_ROOT.resolve(), "out outside V2 root")
    out_root.mkdir(parents=True, exist_ok=True)
    disk_ok(out_root)
    man = Path(a.attack_manifest).resolve()
    by_set = read_manifest(man)
    names = a.sets or sorted(by_set)
    attack_sets = {}
    for k in names:
        ds = load_ds(by_set[k])
        R.need(all(s.label == "attack" for s in ds), f"{k}: label")
        attack_sets[k] = ds
    sbu_ds = None
    if not a.no_sbu:
        sbu = [json.loads(l) for l in (D2 / "SBU_MANIFEST.jsonl").read_text().splitlines() if l.strip()]
        sbu = [r for r in sbu if not r["excluded"]]
        R.need(all(R.sha(Path(r["window_path"])) == r["window_sha256"] for r in sbu), "SBU window hash")
        sbu_ds = load_ds([r["window_path"] for r in sbu])
        R.need(all(s.label == "normal" for s in sbu_ds), "SBU label")
    cfg = out_root / "SCORE_CONFIG.json"
    conf = dict(attack_manifest=str(man), attack_manifest_sha256=R.sha(man), sets=names, sbu=not a.no_sbu,
                default_manifest=man == DEFAULT_MANIFEST.resolve())
    if cfg.is_file():
        R.need(json.loads(cfg.read_text()) == conf, "SCORE_CONFIG differs from earlier invocation in this --out")
    else:
        try:
            R.atomic_json(cfg, conf)
        except FileNotFoundError:  # parallel workers race on the temp name
            pass
    for sp in a.splits:
        score_split(sp, out_root, attack_sets, sbu_ds, conf["default_manifest"])


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def wauc(neg, pos, wpos, max_fpr=None):  # d3/analyze_conf.py
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    s = np.r_[neg, pos]
    w = np.r_[np.ones(len(neg)), wpos * len(pos) / wpos.sum()]
    return float(roc_auc_score(y, s, sample_weight=w, max_fpr=max_fpr))


def plain_auc(neg, pos, max_fpr=None):  # analysis/metrics.py
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    return float(roc_auc_score(y, np.r_[neg, pos], max_fpr=max_fpr))


def eval_scope(sc, idx, neg_mask, enrol_mask, attack_sets, primary, with_enr):
    """One metric row. sc: dict with cal, test, AF, <sets>, SBU score arrays."""
    from src.training_v9.scoring import quantile_threshold
    neg = sc["test"][neg_mask]
    thr = {("M0", f): quantile_threshold(sc["cal"], target_fpr=f) for f in TFPRS}
    if with_enr:
        enr = sc["test"][enrol_mask]
        thr.update({("ENR", f): quantile_threshold(enr, target_fpr=f) for f in TFPRS})
    row = dict(n_neg=int(len(neg)))
    for (rule, f), t in thr.items():
        g = f"{rule}_{tag(f)}"
        row[f"thr_{g}"] = float(t)
        row[f"test_fpr_{g}"] = float(np.mean(neg > t))
        if rule == "M0":
            row[f"cal_fpr_{g}"] = float(np.mean(sc["cal"] > t))
        else:
            row[f"enrol_fpr_{g}"] = float(np.mean(enr > t))
    t_or = float(np.quantile(neg, 0.99, method="higher"))
    if "AF" in sc:
        pos = sc["AF"]
        row["AF_auroc"] = plain_auc(neg, pos)
        row["AF_pauc1"] = plain_auc(neg, pos, 0.01)
        row["AF_pauc5"] = plain_auc(neg, pos, 0.05)
        row["AF_oracle_tpr_test1"] = float(np.mean(pos > t_or))
        sess = idx["AF_session"]
        groups = [np.flatnonzero(sess == q) for q in np.unique(sess)]
        for (rule, f), t in thr.items():
            det = pos > t
            row[f"AF_tpr_{rule}_{tag(f)}"] = float(det.mean())
            row[f"AF_session_any_{rule}_{tag(f)}"] = float(np.mean([det[g].any() for g in groups]))
        fam = idx["AF_scenario"]
        for fm in np.unique(fam):
            row[f"AF_fam__{fm}__tpr_M0_1"] = float(np.mean(pos[fam == fm] > thr[("M0", 0.01)]))
    for k in attack_sets:
        pk = sc[k]
        one = np.ones(len(pk))
        row[f"{k}_pauc5"] = wauc(neg, pk, one, 0.05)
        row[f"{k}_pauc1"] = wauc(neg, pk, one, 0.01)
        row[f"{k}_auroc"] = wauc(neg, pk, one)
        sess = idx[f"{k}_session"]
        groups = [np.flatnonzero(sess == q) for q in np.unique(sess)]
        for (rule, f), t in thr.items():
            det = pk > t
            row[f"{k}_tpr_{rule}_{tag(f)}"] = float(det.mean())
            if f == 0.01:
                row[f"{k}_session_any_{rule}_1"] = float(np.mean([det[g].any() for g in groups]))
        scen = idx[f"{k}_scenario"]
        for s_ in np.unique(scen):
            row[f"scen__{s_}__tpr_M0_1"] = float(np.mean(pk[scen == s_] > thr[("M0", 0.01)]))
    if primary and all(k in sc for k in primary):
        pos = np.concatenate([sc[k] for k in primary])
        w = np.concatenate([np.full(len(sc[k]), 1.0 / (len(primary) * len(sc[k]))) for k in primary])
        row["P_pauc5"] = wauc(neg, pos, w, 0.05)
        row["P_pauc1"] = wauc(neg, pos, w, 0.01)
        row["P_auroc"] = wauc(neg, pos, w)
        row["P_oracle_tpr_test1"] = float(np.sum(w * (pos > t_or)) / w.sum())
        for (rule, f), t in thr.items():
            row[f"P_tpr_{rule}_{tag(f)}"] = float(np.sum(w * (pos > t)) / w.sum())
    if "SBU" in sc:
        inv = idx["SBU_user"]
        cnt = np.bincount(inv)
        for (rule, f), t in thr.items():
            row[f"sbu_fpr_{rule}_{tag(f)}"] = float((np.bincount(inv, weights=(sc["SBU"] > t).astype(float)) / cnt).mean())
    return row


def split_meta(split):
    t, c = split.removeprefix("test_").split("__cal_")
    return dict(split=split, test=t, cal=c)


def prior_rows(out_root, split, attack_sets, primary):
    z = np.load(out_root / "SCORES" / split / "scores.npz")
    idx = np.load(out_root / "SCORES" / split / "private/index.npz")
    enrol, enrtest = z["test_enrol"], z["test_enrtest"]
    rows = []
    for d in DETECTORS:
        sc = {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(d + "__")}
        scopes = (("enr",) if d == "scaled_manhattan_user" else ("full", "enr"))
        for scope in scopes:
            m = np.ones(len(enrol), bool) if scope == "full" else enrtest
            r = dict(**split_meta(split), detector=d, scope=scope, n_enrol=int(enrol.sum()))
            r.update(eval_scope(sc, idx, m, enrol, attack_sets, primary, with_enr=(scope == "enr")))
            rows.append(r)
    return rows


BANKS = {"GG": "rq2__recon_hid", "STAT960": "spec__STAT960", "H_GG": "spec__H_GG"}
BANK_TARGETS = ("random_forest", "xgboost")


def bank_rows(out_root, split, attack_sets, primary):
    """Existing banks evaluated from SAVED scores: scope full (code check vs D3/B_MAIN) and
    scope enr (matched-scope diagnostic)."""
    z = np.load(out_root / "SCORES" / split / "scores.npz")
    idx = np.load(out_root / "SCORES" / split / "private/index.npz")
    enrol, enrtest = z["test_enrol"], z["test_enrtest"]
    rows = []
    for arm, bdir in BANKS.items():
        for tgt in BANK_TARGETS:
            sv = np.load(B_MAIN / split / bdir / tgt / f"seed{SEED}" / "scores.npz")
            sc = dict(cal=sv["cal"], test=sv["test"], AF=sv["afinal"])
            from src.training_v9.scoring import quantile_threshold
            R.need(all(quantile_threshold(sv["cal"], target_fpr=float(f)) == float(t)
                       for f, t in zip(sv["target_fprs"], sv["thresholds"])), "saved thresholds not reproduced")
            cf = np.load(D3 / split / bdir / tgt / "scores_conf.npz")
            for k in attack_sets:
                sc[k] = cf[k]
            sc["SBU"] = cf["SBU"]
            for scope in ("full", "enr"):
                m = np.ones(len(enrol), bool) if scope == "full" else enrtest
                r = dict(**split_meta(split), detector=f"{arm}:{tgt}", arm=arm, target=tgt, scope=scope,
                         n_enrol=int(enrol.sum()))
                r.update(eval_scope(sc, idx, m, enrol, attack_sets, primary, with_enr=(scope == "enr")))
                rows.append(r)
    return rows


def write_csv(path, rows, first=()):
    keys = list(first) + sorted({k for r in rows for k in r} - set(first),
                                key=lambda k: (k.startswith("scen__") or k.startswith("AF_fam__"), k))
    tmp = Path(str(path) + ".partial")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def pmacro(rows, metric, key=("detector", "scope"), val=None):
    """{group: {participant: mean over its 9 splits}}"""
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if metric in r and r[metric] != "" and r[metric] is not None:
            g[tuple(r[k] for k in key)][r["test"]].append(float(r[metric]))
    out = {}
    for k, per in g.items():
        R.need(all(len(v) == 9 for v in per.values()), f"participant macro incomplete {k} {metric}")
        out[k] = {p: float(np.mean(v)) for p, v in sorted(per.items())}
    return out


def split_metric(m):
    """column name -> (set, metric)"""
    if m.startswith("scen__"):
        _, s, rest = m.split("__")
        return f"scen:{s}", rest
    if m.startswith("AF_fam__"):
        _, s, rest = m.split("__")
        return f"AF:{s}", rest
    for pre, name in (("test_fpr_", "TestNormal"), ("cal_fpr_", "CalNormal"), ("enrol_fpr_", "EnrolNormal"),
                      ("sbu_fpr_", "SBU")):
        if m.startswith(pre):
            return name, "fpr_" + m[len(pre):]
    if m.startswith("thr_"):
        return "-", "threshold_" + m[4:]
    if m in ("n_neg", "n_enrol"):
        return "-", m
    s, rest = m.split("_", 1)
    return s, rest


def arms_table(rows, participants):
    meta = {"split", "test", "cal", "detector", "scope", "arm", "target"}
    metrics = sorted({k for r in rows for k in r} - meta)
    out = []
    groups = sorted({(r["detector"], r["scope"]) for r in rows})
    for m in metrics:
        pm = pmacro(rows, m)
        for gkey in groups:
            if gkey not in pm:
                continue
            per = pm[gkey]
            vals = list(per.values())
            sset, met = split_metric(m)
            rec = dict(detector=gkey[0], scope=gkey[1], set=sset, metric=met, column=m, value=float(np.mean(vals)),
                       sd_participants=float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"),
                       min_participant=float(min(vals)), max_participant=float(max(vals)), n_participants=len(vals))
            for p in participants:
                rec[p] = per.get(p, "")
            out.append(rec)
    out.sort(key=lambda r: (DETECTORS.index(r["detector"]) if r["detector"] in DETECTORS else 9, r["scope"], r["set"], r["metric"]))
    return out


# ---- existing bank numbers (read, not recomputed) ----
AF_MAP = {"AF_pauc5": "pauc_std_le5", "AF_pauc1": "pauc_std_le1", "AF_auroc": "auroc", "AF_tpr_M0_1": "A_final_tpr",
          "AF_tpr_M0_3": "A_final_tpr_at3", "AF_tpr_M0_5": "A_final_tpr_at5",
          "AF_session_any_M0_1": "A_final_session_any_rate", "AF_oracle_tpr_test1": "oracle_tpr_at_test1",
          "AFtestfpr_M0_1": "test_normal_fpr", "AFtestfpr_M0_3": "test_normal_fpr_at3",
          "AFtestfpr_M0_5": "test_normal_fpr_at5"}
VS_METRICS = (["AF_pauc5", "AF_pauc1", "AF_auroc", "AF_tpr_M0_1", "AF_tpr_M0_3", "AF_tpr_M0_5", "AF_session_any_M0_1",
               "AF_oracle_tpr_test1", "test_fpr_M0_1", "test_fpr_M0_3", "test_fpr_M0_5", "P_pauc5", "P_pauc1", "P_auroc",
               "P_tpr_M0_1", "P_tpr_M0_3", "P_tpr_M0_5", "P_oracle_tpr_test1"]
              + [f"{k}_{m}" for k in ("X1", "X2", "N", "R") for m in ("pauc5", "pauc1", "auroc", "tpr_M0_1", "tpr_M0_3",
                                                                       "tpr_M0_5", "session_any_M0_1")]
              + ["sbu_fpr_M0_1", "sbu_fpr_M0_5"])
TGT_D3 = {"random_forest": "random_forest", "xgboost": "xgboost", "mlp": "mlp", "RF+XGB": "random_forest+xgboost",
          "lstm_d5": "lstm_d5"}
TGT_B = {"random_forest": "random_forest", "xgboost": "xgboost", "mlp": "mlp", "RF+XGB": "RF_XGB_mean"}


def vs_bmain(arm_rows_prior, bank_arm_rows):
    d3 = R.csv_rows(D3 / "ANALYSIS/D3_ARMS.csv")
    rb = R.csv_rows(B_MAIN / "REPORT_B_ARMS.csv")
    d3i = {(r["arm"], r["target"]): r for r in d3}
    rbi = {(r["arm"], r["detector"]): r for r in rb}
    arms = sorted({r["arm"] for r in d3})
    out, checks = [], []
    for arm in arms:
        for tg in ("random_forest", "xgboost", "RF+XGB", "mlp", "lstm_d5"):
            d = d3i.get((arm, TGT_D3[tg]))
            b = rbi.get((arm, TGT_B.get(tg, "")))
            if d is None and b is None:
                continue
            rec = dict(kind="existing_bank", detector=arm, target=tg, scope="full",
                       source_aconf="D3_CONF/ANALYSIS/D3_ARMS.csv x100" if d else "",
                       source_afinal="B_MAIN/REPORT_B_ARMS.csv" if b else "")
            for m in VS_METRICS:
                if m.startswith("AF_"):
                    if b is not None and b.get(AF_MAP[m], "") != "":
                        rec[m] = float(b[AF_MAP[m]])
                    elif tg == "RF+XGB":
                        rf, xg = rbi.get((arm, "random_forest")), rbi.get((arm, "xgboost"))
                        if rf and xg and rf.get(AF_MAP[m], "") != "" and xg.get(AF_MAP[m], "") != "":
                            rec[m] = 0.5 * (float(rf[AF_MAP[m]]) + float(xg[AF_MAP[m]]))
                            rec["source_afinal"] = "B_MAIN/REPORT_B_ARMS.csv (+derived_mean_of_read_RF_XGB)"
                elif d is not None and d.get(m, "") != "":
                    rec[m] = 100.0 * float(d[m])
            if d is not None and b is not None and d.get("test_fpr_M0_1", "") != "" and b.get("test_normal_fpr", "") != "":
                checks.append(abs(100 * float(d["test_fpr_M0_1"]) - float(b["test_normal_fpr"])))
            out.append(rec)
    for r in arm_rows_prior + bank_arm_rows:
        out.append(r)
    return out, (max(checks) if checks else None)


def wide_from_arms(arm_rows, kind, target_of):
    g = defaultdict(dict)
    for r in arm_rows:
        g[(r["detector"], r["scope"])][r["column"]] = 100.0 * r["value"]
    out = []
    for (det, scope), vals in g.items():
        rec = dict(kind=kind, detector=det, target=target_of(det), scope=scope,
                   source_aconf="R2_PRIOR (this step)" if kind == "prior_detector" else "R2 diagnostic from saved scores",
                   source_afinal="R2_PRIOR (this step)" if kind == "prior_detector" else "R2 diagnostic from saved scores")
        for m in VS_METRICS:
            if m in vals:
                rec[m] = vals[m]
        for m in ("test_fpr_ENR_1", "AF_tpr_ENR_1", "P_tpr_ENR_1", "X1_tpr_ENR_1", "X2_tpr_ENR_1", "N_tpr_ENR_1",
                  "R_tpr_ENR_1", "sbu_fpr_ENR_1"):
            if m in vals:
                rec[m] = vals[m]
        out.append(rec)
    return out


@functools.lru_cache(maxsize=None)
def cached_rows(name):
    if name == "METRICS_A3":
        return [r for r in R.csv_rows(B_MAIN / "METRICS_A3.csv") if int(r["model_seed"]) == SEED]
    if name == "RESULTS":
        return [r for p in sorted(B_MAIN.glob("test_*/RESULTS.csv")) for r in R.csv_rows(p)
                if int(r["model_seed"]) == SEED]
    return R.csv_rows(D3 / "ANALYSIS/D3_ROWS.csv")


def bank_per_participant(metric, arm, targets=BANK_TARGETS):
    """per-participant RF+XGB mean of an existing bank, from READ per-split rows."""
    if metric.startswith("AF_"):
        src = {"AF_pauc5": ("METRICS_A3", "pauc_std_le5"), "AF_tpr_M0_1": ("RESULTS", "A_final_tpr")}[metric]
        rows = cached_rows(src[0])
        bank_id = {"GG": "rq2:recon_hid", "STAT960": "spec:STAT960", "H_GG": "spec:H_GG"}[arm]
        sel = [dict(split=r["split"], test=split_meta(r["split"])["test"], target=r["detector"], v=r[src[1]])
               for r in rows if r["bank_id"] == bank_id and r["detector"] in targets]
    else:
        rows = cached_rows("D3_ROWS")
        sel = [dict(split=r["split"], test=r["test"], target=r["target"], v=r[metric])
               for r in rows if r["arm"] == arm and r["target"] in targets]
    per = []
    for t in targets:
        m = pmacro([x for x in sel if x["target"] == t], "v", key=("target",))
        per.append(m[(t,)])
    return {p: float(np.mean([d[p] for d in per])) for p in per[0]}


CONTRAST_METRICS = ["AF_pauc5", "P_pauc5", "X1_pauc5", "X2_pauc5", "N_pauc5", "R_pauc5", "test_fpr_M0_1",
                    "AF_tpr_M0_1", "P_tpr_M0_1", "sbu_fpr_M0_1"]
SCOPE_FREE = {"AF_tpr_M0_1", "P_tpr_M0_1", "sbu_fpr_M0_1"}


def contrasts(prior_rows_all, bank_rows_all):
    out = []
    bank_enr = defaultdict(dict)
    for arm in BANKS:
        for m in CONTRAST_METRICS:
            pm = [pmacro([r for r in bank_rows_all if r["arm"] == arm and r["target"] == t and r["scope"] == "enr"],
                         m, key=("arm",))[(arm,)] for t in BANK_TARGETS]
            bank_enr[arm][m] = {p: float(np.mean([d[p] for d in pm])) for p in pm[0]}
    checks = {}
    for m in CONTRAST_METRICS:
        for ci, arm in enumerate(BANKS):
            ref_full = bank_per_participant(m, arm)
            # code check: the same metric recomputed from saved scores must equal the read value
            pm = [pmacro([r for r in bank_rows_all if r["arm"] == arm and r["target"] == t and r["scope"] == "full"],
                         m, key=("arm",))[(arm,)] for t in BANK_TARGETS]
            mine = {p: float(np.mean([d[p] for d in pm])) for p in pm[0]}
            checks[f"{arm}:{m}"] = max(abs(mine[p] - ref_full[p]) for p in ref_full)
            recs = {}
            for d in DETECTORS:
                if d == "scaled_manhattan_user":
                    scope = "enr"
                    ref = ref_full if m in SCOPE_FREE else bank_enr[arm][m]
                    ref_src = "read (scope-free)" if m in SCOPE_FREE else "bank enr-scope diagnostic"
                else:
                    scope, ref, ref_src = "full", ref_full, "read per-split rows (D3_ROWS / METRICS_A3 / RESULTS)"
                a = pmacro([r for r in prior_rows_all if r["detector"] == d and r["scope"] == scope], m)[(d, scope)]
                recs[d] = (S.paired_contrast(a, ref, seed=20261130, alternative="two-sided"), scope, ref_src,
                           float(np.mean(list(a.values()))), float(np.mean(list(ref.values()))))
            holm = S.holm({d: v[0]["p_signflip"] for d, v in recs.items()})
            for d, (c, scope, ref_src, ma, mr) in recs.items():
                out.append(dict(metric=m, comparator=f"{arm} (RF+XGB)", detector=d, detector_scope=scope,
                                comparator_source=ref_src, detector_mean_pct=100 * ma, comparator_mean_pct=100 * mr,
                                mean_delta_pp=c["mean_delta"], median_delta_pp=c["median_delta"],
                                ci95_low_pp=c["ci95_low"], ci95_high_pp=c["ci95_high"], wins=c["wins"], ties=c["ties"],
                                losses=c["losses"], p_signflip_two_sided=c["p_signflip"], p_holm_4detectors=holm[d]))
    return out, checks


def cmd_analyze(a):
    out_root = Path(a.out).resolve()
    R.need(R.within(out_root, OUT_ROOT), "out outside V2 root")
    conf = json.loads((out_root / "SCORE_CONFIG.json").read_text())
    splits = sorted(p.parent.name for p in (out_root / "SCORES").glob("test_*/DONE"))
    R.need(len(splits) == 90, f"{len(splits)} scored splits (need 90)")
    attack_sets = conf["sets"]
    primary = a.primary if a.primary is not None else [k for k in ("X1", "X2", "N") if k in attack_sets]
    rows = []
    for sp in splits:
        rows += prior_rows(out_root, sp, attack_sets, primary)
    first = ("split", "test", "cal", "detector", "scope", "n_neg", "n_enrol")
    write_csv(out_root / "R2_ROWS.csv", rows, first)
    participants = sorted({r["test"] for r in rows})
    arms = arms_table(rows, participants)
    write_csv(out_root / "R2_ARMS.csv", arms, ("detector", "scope", "set", "metric", "column", "value", "sd_participants",
                                               "min_participant", "max_participant", "n_participants", *participants))
    receipts = [json.loads((out_root / "SCORES" / sp / "RECEIPT.json").read_text()) for sp in splits]
    enr = {}
    for r in receipts:
        enr.setdefault(r["test"], {k: v for k, v in r["enrolment"].items() if k != "sessions"})
    summary = dict(step="R2 prior-work detector baselines", definitions=FROZEN_R2, r0_design_sha256=R.sha(R0_DESIGN),
                   score_config=conf, primary=primary, splits=len(splits), participants=participants,
                   rows=len(rows), enrolment=enr, analyzer_sha256=R.sha(Path(__file__)),
                   score_script_sha256=sorted({r["script_sha256"] for r in receipts}),
                   gates_passed=all(all(g.get("order_equal_to_bmain", g.get("order_equal_to_d3")) for g in r["gates"].values())
                                    for r in receipts),
                   lw_shrinkage_range=[min(r["fit"]["lw_shrinkage"] for r in receipts),
                                       max(r["fit"]["lw_shrinkage"] for r in receipts)],
                   sm_zero_mad_features={r["test"]: r["fit"]["sm_zero_mad_features"] for r in receipts},
                   score_seconds_total=round(sum(r["seconds"] for r in receipts), 1))
    av = {(r["detector"], r["scope"], r["column"]): r["value"] for r in arms}
    if a.compare:
        R.need(conf["default_manifest"], "--compare needs the default A_conf manifest scores")
        brows = []
        for sp in splits:
            brows += bank_rows(out_root, sp, attack_sets, primary)
        for r in brows:
            r["detector"] = f"{r['arm']}:{r['target']}"
        barms = arms_table(brows, participants)
        # RF+XGB mean rows for the banks
        for arm in BANKS:
            for scope in ("full", "enr"):
                cols = {r["column"] for r in barms if r["detector"] == f"{arm}:random_forest" and r["scope"] == scope}
                for c in cols:
                    rf = next(r for r in barms if r["detector"] == f"{arm}:random_forest" and r["scope"] == scope and r["column"] == c)
                    xg = next(r for r in barms if r["detector"] == f"{arm}:xgboost" and r["scope"] == scope and r["column"] == c)
                    per = {p: 0.5 * (rf[p] + xg[p]) for p in participants}
                    vals = list(per.values())
                    barms.append(dict(rf, detector=f"{arm}:RF+XGB", value=float(np.mean(vals)),
                                      sd_participants=float(np.std(vals, ddof=1)), min_participant=min(vals),
                                      max_participant=max(vals), **per))
        write_csv(out_root / "R2_BANKS_ENRSCOPE.csv", [r for r in barms if r["scope"] == "enr"],
                  ("detector", "scope", "set", "metric", "column", "value", "sd_participants", "min_participant",
                   "max_participant", "n_participants", *participants))
        prior_wide = wide_from_arms(arms, "prior_detector", lambda d: "prior")
        bank_wide = wide_from_arms([r for r in barms if r["scope"] == "enr"], "existing_bank_enr_scope_diagnostic",
                                   lambda d: d.split(":")[1])
        for r in bank_wide:
            r["detector"] = r["detector"].split(":")[0]
        vs, d3_vs_b_fpr = vs_bmain(prior_wide, bank_wide)
        write_csv(out_root / "R2_VS_BMAIN.csv", vs, ("kind", "detector", "target", "scope", "source_aconf",
                                                     "source_afinal", *VS_METRICS))
        con, checks = contrasts(rows, brows)
        write_csv(out_root / "R2_CONTRASTS.csv", con, ("metric", "comparator", "detector", "detector_scope"))
        # code check: bank full-scope values recomputed from saved scores vs the read D3/B_MAIN arm tables
        bav = {(r["detector"], r["scope"], r["column"]): r["value"] for r in barms}
        vsi = {(r["detector"], r["target"]): r for r in vs if r["kind"] == "existing_bank"}
        arm_check = {}
        for arm in BANKS:
            for tg in ("random_forest", "xgboost", "RF+XGB"):
                ref = vsi[(arm, tg)]
                diffs = [abs(100 * bav[(f"{arm}:{tg}", "full", m)] - ref[m]) for m in VS_METRICS
                         if m in ref and (f"{arm}:{tg}", "full", m) in bav]
                arm_check[f"{arm}:{tg}"] = dict(n_metrics=len(diffs), max_abs_diff_pp=max(diffs))
        summary["code_checks"] = dict(
            note="bank metrics recomputed from saved scores with this script's metric code vs the read D3/B_MAIN values",
            per_participant_max_abs_diff=checks, arm_table_max_abs_diff_pp=arm_check,
            d3_test_fpr_vs_reportb_max_abs_diff_pp=d3_vs_b_fpr)
        vsx = {(r["detector"], r["target"], r["scope"], r["kind"]): r for r in vs}
        head = {}
        for k, r in vsx.items():
            if k[0] in DETECTORS or (k[0] in BANKS and k[1] in ("random_forest", "xgboost", "RF+XGB")):
                head["|".join(k)] = {m: r.get(m) for m in ("AF_pauc5", "AF_tpr_M0_1", "test_fpr_M0_1", "P_pauc5",
                                                          "P_tpr_M0_1", "X1_pauc5", "X1_tpr_M0_1", "X2_pauc5",
                                                          "X2_tpr_M0_1", "N_pauc5", "N_tpr_M0_1", "R_pauc5", "R_tpr_M0_1",
                                                          "sbu_fpr_M0_1", "test_fpr_ENR_1", "AF_tpr_ENR_1", "P_tpr_ENR_1",
                                                          "sbu_fpr_ENR_1")}
        summary["headline_pct"] = head
        summary["contrasts_n"] = len(con)
    summary["prior_arm_values_pct"] = {f"{d}|{s}|{c}": 100 * v for (d, s, c), v in av.items()
                                       if c in ("AF_pauc5", "AF_tpr_M0_1", "test_fpr_M0_1", "P_pauc5", "P_tpr_M0_1",
                                                "X1_pauc5", "X2_pauc5", "N_pauc5", "R_pauc5", "X1_tpr_M0_1",
                                                "X2_tpr_M0_1", "N_tpr_M0_1", "R_tpr_M0_1", "sbu_fpr_M0_1",
                                                "test_fpr_ENR_1", "AF_tpr_ENR_1", "P_tpr_ENR_1", "sbu_fpr_ENR_1")}
    summary["finished"] = R.now_iso()
    R.atomic_json(out_root / "R2_SUMMARY.json", summary)
    print("ANALYZE_DONE rows", len(rows), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--splits", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--attack-manifest", default=str(DEFAULT_MANIFEST))
    s.add_argument("--sets", nargs="+", default=None, help="attack sets to score (default: all in the manifest)")
    s.add_argument("--no-sbu", action="store_true")
    z = sub.add_parser("analyze")
    z.add_argument("--out", required=True)
    z.add_argument("--primary", nargs="*", default=None, help="sets pooled set-equally into P (default X1 X2 N)")
    z.add_argument("--compare", action="store_true", help="compare with the existing banks (default A_conf only)")
    a = ap.parse_args()
    R.need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only: source run_env.sh")
    if a.cmd == "score":
        cmd_score(a)
    else:
        cmd_analyze(a)


if __name__ == "__main__":
    main()
