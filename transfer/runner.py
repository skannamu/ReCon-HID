#!/usr/bin/env python3
"""JISA v2 unified transfer runner (Phase A1).

Ports the evaluation logic of the frozen pilot
``/home/js/reconhid_phase4_transfer_pilot_v1.py`` (sha 1daa9355...) without the
global ``SPLIT`` patching used by the old all90 / 2x2 controllers:

* split and output root are arguments;
* attack-training banks are plugins (RQ2 arms, ablation arms, Stage-2 C/G/E,
  arbitrary window specs);
* targets (random_forest, xgboost, mlp) and model seeds are arguments;
* every fit stores calibration / Test-normal / A_final scores (npz) and,
  optionally, the fitted model (joblib).

Normal data loading, balancing, normalisation, feature construction,
thresholding and the RF/XGB hyper-parameters are taken verbatim from the
pilot so that G0 (A2) can reproduce the 720-row 2x2 ledger exactly.

Original trees are only read. Writes go exclusively below ``--out-root``,
which must lie inside the JISA v2 output root.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Fixed locations and pins
# ---------------------------------------------------------------------------
BASE = Path("/data/reconhid_js")
# Outputs live in the js home workspace (lab-server policy 2026-11-29: home is free to
# use, /data only when home lacks space). A2_G0/A4_SEEDS were first written to
# /data/reconhid_js/paper_readiness/JISA_V2_20261130 and moved here (sha256-verified).
V2_OUT_ROOT = Path("/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130")
MIN_FREE_GB = 20.0  # refuse to start if the output filesystem has less free space
RQ2_ROOT = BASE / "reruns/N10_RQ2_NEW_RUNS"
RQ2_ENDPOINTS = RQ2_ROOT / "N10_RQ2_PAPER_FULLRUN_V1/ALL_1080_ENDPOINTS.csv"
ABL_ROOT = BASE / "reruns/N10_ABLATION_NEW_RUNS"
ABL_ENDPOINTS = ABL_ROOT / "N10_ABLATION_FULLRUN_V1/ALL_720_ENDPOINTS.csv"
FULLCHAIN = BASE / "reruns/paper_final_N10_fullchain_20261101_074821_016333"
STAGE2_INV = FULLCHAIN / "03_stage2_attack_centric/invocations"
NORMAL_ROOT = BASE / "paper_final/01_dataset/normal_n10_clean"
PROTOCOL = BASE / "paper_final/04_configs/evaluation_protocol_v9_paper_n10.json"

CODE_ROOT = Path(__file__).resolve().parents[1]
VENDOR = CODE_ROOT / "vendor/n10_03_code"
VENDOR_SUMS = CODE_ROOT / "vendor/VENDOR_SHA256SUMS.txt"

PINS = {
    "pilot_runner": "1daa935529ff71a226832ba9606238abf509c3621d1a3d0bb40f46738a5e2b29",
    "rq2_endpoints": "27a851d0d60602f01068ed74d3fb01fda4cb49c52e9e8d01fbdbe39d518d06a0",
    "ablation_endpoints": "2bf4fd8113948f006fa9eae2f1aec33768fdc0159f6d0654446f9f2df837cb8b",
    "protocol": None,  # recorded, checked against frozen status flag below
}
DEPENDENCY_PINS = {  # identical to the 2x2 kit pins
    "src/coevolution_v9/hardened_trainer.py": "5b7955414444918f455e39151288666dba7d8b3915323972a1a60d78606e5b5a",
    "src/data_v2/torch_dataset.py": "0a40b6348163243befafdf8ab6b338dc4b3c40aff81027c5d4be312b1c9c3a3c",
    "src/journal_extension/detector_baselines.py": "47c454e5fbab17ebc156e41b3732b86feff9439ac92dae06af4dcac2cc27038f",
    "src/training_v9/scoring.py": "6651476b6f3b5bb0e8a42d9afb7be7aa9f0810f390db3b0939acb1cdd0d57eaf",
}

PILOT_SEED = 20261107          # pilot SEED: balancing seed and model random_state
PRIMARY_TARGET_FPR = 0.01      # pilot TARGET_FPR
EXTRA_TARGET_FPRS = (0.03, 0.05)
PILOT_N_JOBS = 4
BANK_WINDOWS_PER_ROUND = 192
RQ2_METHODS = ("recon_hid", "random_iterative", "static_mixed")
ABL_METHODS = ("guided_window_random_parent", "random_window_guided_parent")
STAGE2_METHODS = ("constant", "gaussian", "empirical")
ARM_CODE = {
    "random_iterative": "RR", "guided_window_random_parent": "GR",
    "random_window_guided_parent": "RG", "recon_hid": "GG",
    "static_mixed": "SMIX",
}
TARGETS = ("random_forest", "xgboost", "mlp")

# MLP target configuration. Fixed here (2026-11-29) before any MLP result exists.
MLP_CONFIG = dict(
    hidden_layer_sizes=(256, 128), activation="relu", solver="adam",
    alpha=1e-4, batch_size=256, learning_rate_init=1e-3, max_iter=200,
    early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
    tol=1e-4, shuffle=True,
)


class GateError(RuntimeError):
    pass


def need(cond, msg):
    if not cond:
        raise GateError("JISA_V2_RUNNER_GATE_FAIL: " + str(msg))


def sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def loadjson(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def within(path, root) -> bool:
    try:
        return Path(path).resolve().is_relative_to(Path(root).resolve())
    except (OSError, ValueError):
        return False


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def atomic_write_text(path: Path, text: str):
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_json(path: Path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def now_iso():
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Environment / provenance
# ---------------------------------------------------------------------------
def verify_environment(allow_dirty: bool):
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "set CUDA_VISIBLE_DEVICES='' (CPU only)")
    need(sys.dont_write_bytecode or os.environ.get("PYTHONDONTWRITEBYTECODE"),
         "run with -B or PYTHONDONTWRITEBYTECODE=1")
    import src  # noqa: F401  (resolved through PYTHONPATH)
    src_root = Path(sys.modules["src"].__file__).resolve().parent
    need(src_root == (VENDOR / "src").resolve(),
         f"src must be imported from vendor copy, got {src_root}")
    bad = []
    for line in VENDOR_SUMS.read_text().splitlines():
        digest, rel = line.split(None, 1)
        if sha(VENDOR / rel.strip()) != digest:
            bad.append(rel)
    need(not bad, f"vendor hash mismatch: {bad}")
    for rel, want in DEPENDENCY_PINS.items():
        need(sha(VENDOR / rel) == want, "dependency pin mismatch " + rel)
    commit, dirty = git_state()
    need(allow_dirty or not dirty, "jisa_v2_code working tree is dirty (commit first or --allow-dirty)")
    return dict(git_commit=commit, git_dirty=dirty, vendor_files=len(VENDOR_SUMS.read_text().splitlines()))


def git_state():
    try:
        commit = subprocess.check_output(["git", "-C", str(CODE_ROOT), "rev-parse", "HEAD"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "-C", str(CODE_ROOT), "status", "--porcelain"],
                                         text=True, stderr=subprocess.DEVNULL)
        return commit, bool(status.strip())
    except Exception:
        return None, True


def library_versions():
    import numpy, sklearn, xgboost, joblib
    return dict(python=platform.python_version(), numpy=numpy.__version__,
                sklearn=sklearn.__version__, xgboost=xgboost.__version__,
                joblib=joblib.__version__)


# ---------------------------------------------------------------------------
# Split inputs (port of pilot.inputs(), parametrised by split)
# ---------------------------------------------------------------------------
def rq2_run_dir(split: str) -> Path:
    return RQ2_ROOT / ("n10_rq2_smoke_n10_rq2_paper_fullrun_v1_" + split)


def split_inputs(split: str) -> dict:
    need(sha(RQ2_ENDPOINTS) == PINS["rq2_endpoints"], "RQ2 endpoint matrix hash")
    need((RQ2_ENDPOINTS.parent / "FULLRUN_PASS").is_file(), "Original RQ2 not PASS")
    need(PROTOCOL.is_file() and NORMAL_ROOT.is_dir(), "Input missing")
    protocol = loadjson(PROTOCOL)
    need(protocol.get("status") == "frozen_before_main_results", "Protocol not frozen")
    need(protocol["normal_data"]["threshold_source"] == "calibration_only", "Threshold policy changed")
    train_families = set(protocol["coevolution"]["required_families"])
    heldout_families = set(protocol["final_evaluation"]["heldout_families"])
    need(not train_families & heldout_families, "Train/evaluation family overlap")

    rows = csv_rows(RQ2_ENDPOINTS)
    need(len(rows) == 1080, "Original endpoint matrix invalid")
    d5 = [r for r in rows if r["split"] == split and int(r["checkpoint"]) == 5]
    need(len(d5) == 3 and {r["method"] for r in d5} == set(RQ2_METHODS), "D5 matrix incomplete")
    need(len({r["final_attack_raw_window_fingerprint"] for r in d5}) == 1, "A-final fingerprint mismatch")

    run = rq2_run_dir(split)
    need(run.is_dir(), "Original split run missing")
    roles = []
    for method in ("recon_hid", "random_iterative"):  # pilot role check
        ck = Path(next(r["checkpoint_path"] for r in d5 if r["method"] == method))
        need(ck.is_dir() and within(ck, run) and ck.name == "D5", "D5 checkpoint invalid")
        roles.append(loadjson(ck / "split_manifest.json"))
    for role in roles[1:]:
        for key in ("group_mode", "train_groups", "calibration_groups", "test_groups"):
            need(role[key] == roles[0][key], "Participant role mismatch")
    role = roles[0]
    test, cal = split.removeprefix("test_").split("__cal_")
    need(role["test_groups"] == [test] and role["calibration_groups"] == [cal]
         and len(role["train_groups"]) == 8, "Split structure invalid")
    need(not (set(role["train_groups"]) & {test, cal}), "Participant leakage")
    normal_manifest = Path(role["normal_source_manifest"])
    need(normal_manifest.is_file(), "Normal manifest missing")

    ev_path = run / split / "recon_hid/fixed_endpoints/D5_fixed/final_evaluation/final_evaluation_manifest.json"
    need(ev_path.is_file(), "A-final manifest missing")
    ev = loadjson(ev_path)
    a_manifest = Path(ev["A_final_manifest_path"])
    need(a_manifest.is_file() and within(a_manifest, run), "A-final location invalid")
    need(sha(a_manifest) == ev["A_final_manifest_sha256"], "A-final manifest hash mismatch")
    a_entries = [json.loads(l) for l in a_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    need(len(a_entries) == int(protocol["final_evaluation"]["candidate_sessions"]), "A-final candidate count")
    need({x["family"] for x in a_entries} == heldout_families, "A-final family mismatch")
    attack_paths = [Path(x["window_path"]) for x in a_entries]
    need(all(p.is_file() and within(p, run) and sha(p) == x["window_sha256"]
             for p, x in zip(attack_paths, a_entries)), "A-final window hash mismatch")
    return dict(
        split=split, test=test, cal=cal, role=role, run=run,
        normal_manifest=normal_manifest, attack_paths=attack_paths,
        a_manifest=a_manifest, a_entries=a_entries,
        train_families=train_families, heldout_families=heldout_families,
        fingerprint=d5[0]["final_attack_raw_window_fingerprint"],
        protocol_sha256=sha(PROTOCOL), normal_manifest_sha256=sha(normal_manifest),
        a_manifest_sha256=sha(a_manifest),
    )


# ---------------------------------------------------------------------------
# Bank plugins. Each resolves to an ordered list of items
#   {"path": str, "sha256": str, "rows": None | [row_number, ...]}
# plus metadata. Order is preserved exactly (it affects RF/XGB fits).
# ---------------------------------------------------------------------------
def _round_bank_items(train_root: Path, method: str, run_root: Path) -> list[dict]:
    manifests = sorted(train_root.rglob("round_manifest.json"))
    need(len(manifests) == 5, f"{method}: rounds != 5")
    by_round = {}
    for mf in manifests:
        m = loadjson(mf)
        rnd = int(m["round_index"])
        need(m["experiment_method"] == method and rnd in range(5) and rnd not in by_round,
             f"round identity mismatch {mf}")
        w = m["weakness_mining"]
        bank = Path(w["hard_window_path"]).resolve()
        need(within(bank, run_root) and bank.is_file() and bank.name == "window.csv",
             "Hard-negative location invalid")
        need(int(w["hard_negative_count"]) == BANK_WINDOWS_PER_ROUND, "Budget mismatch")
        digest = sha(bank)
        need(digest == w["hard_window_sha256"], "Hash mismatch " + str(bank))
        by_round[rnd] = dict(path=str(bank), sha256=digest, rows=None, round=rnd)
    need(set(by_round) == set(range(5)), "Missing round")
    items = [by_round[r] for r in range(5)]
    # pilot iterated sorted(rglob) order; assert it equals round order
    need([i["path"] for i in items] ==
         [str(Path(loadjson(mf)["weakness_mining"]["hard_window_path"]).resolve()) for mf in manifests],
         "round order differs from sorted manifest order")
    return items


def bank_rq2(split: str, method: str, info: dict) -> dict:
    need(method in RQ2_METHODS, "unknown RQ2 method " + method)
    run = info["run"]
    items = _round_bank_items(run / split / method / "fixed_training", method, run)
    return dict(bank_id=f"rq2:{method}", arm=ARM_CODE[method], source="RQ2_fixed_budget",
                items=items, expect_windows=960, expect_families=info["train_families"])


def bank_ablation(split: str, method: str, info: dict) -> dict:
    need(method in ABL_METHODS, "unknown ablation method " + method)
    need(sha(ABL_ENDPOINTS) == PINS["ablation_endpoints"], "ablation endpoint hash")
    need((ABL_ENDPOINTS.parent / "FULLRUN_PASS").is_file(), "ablation not PASS")
    ends = [r for r in csv_rows(ABL_ENDPOINTS)
            if r["split"] == split and r["method"] == method and int(r["checkpoint"]) == 5]
    need(len(ends) == 1, "ablation D5 endpoint missing")
    end = ends[0]
    need(end["final_attack_raw_window_fingerprint"] == info["fingerprint"], "ablation A_final fingerprint")
    parent = Path(end["source_run_dir"]).resolve()
    need(within(parent, ABL_ROOT), "ablation source outside N10 ablation root")
    run = parent / split
    items = _round_bank_items(run / method / "fixed_training", method, run)
    ck = Path(end["checkpoint_path"]).resolve()
    need(ck.is_dir() and within(ck, run) and (ck / "split_manifest.json").is_file(), "ablation checkpoint")
    role = loadjson(ck / "split_manifest.json")
    for k in ("group_mode", "train_groups", "calibration_groups", "test_groups"):
        need(role[k] == info["role"][k], "ablation participant role mismatch")
    return dict(bank_id=f"ablation:{method}", arm=ARM_CODE[method], source="N10_ablation",
                items=items, expect_windows=960, expect_families=info["train_families"])


def stage2_split_dir(split: str) -> Path:
    hits = sorted(STAGE2_INV.glob(f"gpu*/[0-9][0-9][0-9]_{split}/{split}"))
    need(len(hits) == 1, f"Stage-2 split dir not unique for {split}: {len(hits)}")
    return hits[0]


def bank_stage2(split: str, methods: str, info: dict) -> dict:
    wanted = STAGE2_METHODS if methods in ("cge", "all") else tuple(methods.split("+"))
    need(all(m in STAGE2_METHODS for m in wanted), "unknown Stage-2 method " + methods)
    root = stage2_split_dir(split) / "02_supervised_attack_train"
    items = []
    for m in wanted:
        summary = loadjson(root / m / "summary.json")
        need(summary.get("status") == "PASS" and summary.get("defender_feedback_used") is False,
             "Stage-2 summary not PASS/defender-free " + m)
        entries = [json.loads(l) for l in (root / m / "baseline_manifest.jsonl").read_text().splitlines() if l.strip()]
        need(len(entries) == int(summary["candidate_count"]), "Stage-2 candidate count " + m)
        for e in entries:
            p = Path(e["window_path"]).resolve()
            need(p.is_file() and within(p, root / m), "Stage-2 window path " + str(p))
            digest = sha(p)
            need(digest == e["window_sha256"], "Stage-2 window hash " + str(p))
            items.append(dict(path=str(p), sha256=digest, rows=None, candidate_id=e["candidate_id"], method=m))
    items.sort(key=lambda it: Path(it["path"]))  # = from_paths order actually used for fitting
    tag = "cge" if set(wanted) == set(STAGE2_METHODS) else "+".join(wanted)
    return dict(bank_id=f"stage2:{tag}", arm="STAT" if tag == "cge" else "STAT_" + tag,
                source="fullchain_stage2_frozen", items=items, expect_windows=None,
                expect_families={"journal_" + m for m in wanted})  # scenario labels of Stage-2 windows


def bank_spec(split: str, spec_path: str, info: dict) -> dict:
    spec = loadjson(spec_path)
    need(spec.get("split") == split, "spec split mismatch")
    for it in spec["items"]:
        need(sha(it["path"]) == it["sha256"], "spec item hash " + it["path"])
    return dict(bank_id=f"spec:{spec['name']}", arm=spec.get("arm", spec["name"]),
                source="spec:" + str(Path(spec_path).resolve()) + "@" + sha(spec_path),
                items=spec["items"], expect_windows=spec.get("expect_windows"),
                expect_families=set(spec["expect_families"]) if spec.get("expect_families") else None)


BANK_PLUGINS = {"rq2": bank_rq2, "ablation": bank_ablation, "stage2": bank_stage2, "spec": bank_spec}


def resolve_bank(token: str, split: str, info: dict) -> dict:
    kind, _, arg = token.partition(":")
    need(kind in BANK_PLUGINS and arg, "bank token must be kind:arg, got " + token)
    if kind == "spec":
        arg = arg.replace("{split}", split)  # one launcher argument for all splits
    return BANK_PLUGINS[kind](split, arg, info)


def load_bank(bank: dict):
    """Load a bank. Plugin banks (rq2/ablation/stage2) use the original
    FeatureV2WindowDataset.from_paths, which SORTS paths (pilot behaviour);
    spec banks keep the explicit item/row order of the spec."""
    from src.data_v2 import FeatureV2WindowDataset
    if not bank["bank_id"].startswith("spec:"):
        need(all(it.get("rows") is None for it in bank["items"]), "row selection only allowed in spec banks")
        ds, _ = FeatureV2WindowDataset.from_paths([Path(it["path"]) for it in bank["items"]])
        return ds
    samples = []
    for it in bank["items"]:
        ds, _ = FeatureV2WindowDataset.from_paths([Path(it["path"])])
        if it.get("rows") is None:
            samples.extend(ds)
        else:
            by_row = {s.row_number: s for s in ds}
            need(all(r in by_row for r in it["rows"]), "spec row missing in " + it["path"])
            samples.extend(by_row[r] for r in it["rows"])
    return FeatureV2WindowDataset(samples)


def bank_dir_name(bank_id: str) -> str:
    return bank_id.replace(":", "__").replace("+", "-").replace("/", "_")


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
def make_model(target: str, seed: int, n_normal: int, n_attack: int, n_jobs: int):
    if target == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", random_state=seed, n_jobs=n_jobs)
    if target == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=1.0, reg_alpha=0.0, reg_lambda=1.0,
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            scale_pos_weight=n_normal / n_attack, random_state=seed, n_jobs=n_jobs)
    if target == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(random_state=seed, **MLP_CONFIG)
    raise GateError("unknown target " + target)


def fit_model(model, target, x_train, y_train):
    import numpy as np
    if target == "mlp":  # class-balanced sample weights (RF uses class_weight, XGB scale_pos_weight)
        n = len(y_train)
        w = np.where(y_train == 1, n / (2.0 * (y_train == 1).sum()), n / (2.0 * (y_train == 0).sum()))
        model.fit(x_train, y_train, sample_weight=w)
    else:
        model.fit(x_train, y_train)
    return model


# ---------------------------------------------------------------------------
# Main evaluation for one split
# ---------------------------------------------------------------------------
def evaluate_split(args, env_receipt):
    import numpy as np
    import joblib
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.data_v2 import FeatureV2WindowDataset
    from src.journal_extension import detector_baselines as db
    from src.training_v9.scoring import quantile_threshold

    split = args.split
    out_root = Path(args.out_root).resolve()
    need(within(out_root, V2_OUT_ROOT) and out_root != V2_OUT_ROOT.resolve(),
         f"--out-root must be a subdirectory of {V2_OUT_ROOT}")
    import shutil
    free_gb = shutil.disk_usage(out_root if out_root.exists() else out_root.parent).free / 1e9
    need(free_gb >= args.min_free_gb, f"only {free_gb:.1f} GB free on output filesystem (< {args.min_free_gb})")
    out = out_root / split
    out.mkdir(parents=True, exist_ok=True)
    private = out / "private"
    private.mkdir(mode=0o700, exist_ok=True)

    t0 = time.monotonic()
    info = split_inputs(split)
    banks = [resolve_bank(tok, split, info) for tok in args.banks]
    need(len({b["bank_id"] for b in banks}) == len(banks), "duplicate bank ids")

    combos = [(b, t, s) for b in banks for t in args.targets for s in args.model_seeds]
    todo = [(b, t, s) for b, t, s in combos
            if args.force or not (out / bank_dir_name(b["bank_id"]) / t / f"seed{s}" / "DONE").is_file()]
    print("SPLIT", split, "COMBOS", len(combos), "TODO", len(todo), flush=True)

    # ---- normal data (pilot verbatim) ----
    print("NORMAL_DATA_LOAD", flush=True)
    train_raw, cal, test = _load_frozen_normal_splits(
        dataset_root=NORMAL_ROOT, manifest_path=info["normal_manifest"],
        parent_split_manifest=info["role"])
    from transfer.normal_rules import apply_rule
    train, balance_report = apply_rule(train_raw, args.normal_rule, args.balance_seed)
    normalizer = db._fit_normalizer(train)
    x_normal = db._full_features(train, normalizer)
    x_cal = db._full_features(cal, normalizer)
    x_test = db._full_features(test, normalizer)
    need(x_normal.shape[1] == x_cal.shape[1] == x_test.shape[1] == 612, "Feature dimension mismatch")

    a_final, _ = FeatureV2WindowDataset.from_paths(info["attack_paths"])
    x_attack_test = db._full_features(a_final, normalizer)
    need(all(s.scenario in info["heldout_families"] and s.label == "attack" for s in a_final),
         "A-final labels invalid")
    normal_sessions = {s.session_id for d in (train_raw, cal, test) for s in d}
    attack_sessions = {s.session_id for s in a_final}
    need(not normal_sessions & attack_sessions, "Normal/A-final session overlap")
    print("NORMAL", len(train), len(cal), len(test), "A_FINAL", len(a_final), flush=True)

    # private index (session ids / window order) for later metrics (A3); never printed
    idx_path = private / "window_index.npz"
    if not idx_path.is_file():
        def meta(ds):
            return dict(session=np.array([s.session_id for s in ds]),
                        participant=np.array([s.participant_id for s in ds]),
                        window_id=np.array([s.window_id for s in ds], dtype=np.int64),
                        start_k=np.array([s.start_keystroke_index for s in ds], dtype=np.int64),
                        end_k=np.array([s.end_keystroke_index for s in ds], dtype=np.int64),
                        scenario=np.array([s.scenario for s in ds]))
        payload = {}
        for name, ds in (("cal", cal), ("test", test), ("afinal", a_final)):
            for k, v in meta(ds).items():
                payload[f"{name}_{k}"] = v
        tmp = private / "window_index.partial.npz"
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, idx_path)
        os.chmod(idx_path, 0o600)

    families = sorted(info["heldout_families"])
    fam_index = {f: np.array([i for i, s in enumerate(a_final) if s.scenario == f]) for f in families}
    sess_index = defaultdict(list)
    for i, s in enumerate(a_final):
        sess_index[s.session_id].append(i)
    sess_lists = [np.array(v) for v in sess_index.values()]

    split_receipt = dict(
        status="SPLIT_INPUTS_VERIFIED", split=split, test=info["test"], cal=info["cal"],
        train_groups=info["role"]["train_groups"], A_final_fingerprint=info["fingerprint"],
        A_final_manifest_sha256=info["a_manifest_sha256"], normal_manifest_sha256=info["normal_manifest_sha256"],
        protocol_sha256=info["protocol_sha256"], normal_train_windows=len(train),
        normal_calibration_windows=len(cal), normal_test_windows=len(test),
        A_final_windows=len(a_final), A_final_sessions=len(sess_index),
        normal_rule=args.normal_rule, balance_seed=args.balance_seed,
        balance_report_keys=sorted(balance_report) if isinstance(balance_report, dict) else None,
    )
    atomic_json(out / "SPLIT_INPUTS.json", split_receipt)

    results = []
    for bank in banks:
        bdir = out / bank_dir_name(bank["bank_id"])
        bank_todo = [(t, s) for b, t, s in todo if b is bank]
        if not bank_todo:
            continue
        attack_bank = load_bank(bank)
        if bank["expect_windows"] is not None:
            need(len(attack_bank) == bank["expect_windows"], f"{bank['bank_id']}: budget {len(attack_bank)}")
        need(all(s.label == "attack" for s in attack_bank), "bank label not attack")
        if bank["expect_families"]:
            need(all(s.scenario in bank["expect_families"] for s in attack_bank),
                 f"{bank['bank_id']}: family mismatch")
        need(not any(s.scenario in info["heldout_families"] for s in attack_bank),
             f"{bank['bank_id']}: held-out family in training bank")
        bank_sessions = {s.session_id for s in attack_bank}
        need(not bank_sessions & attack_sessions, "Training attack/A-final session overlap")
        need(not bank_sessions & normal_sessions, "Training attack/normal session overlap")
        x_attack = db._full_features(attack_bank, normalizer)
        x_train = np.concatenate((x_normal, x_attack))
        y_train = np.concatenate((np.zeros(len(x_normal), dtype=np.int64), np.ones(len(x_attack), dtype=np.int64)))
        bdir.mkdir(parents=True, exist_ok=True)
        atomic_json(bdir / "BANK.json", dict(
            bank_id=bank["bank_id"], arm=bank["arm"], source=bank["source"], windows=len(attack_bank),
            unique_sessions=len(bank_sessions), families=sorted({s.scenario for s in attack_bank}),
            items=[{k: v for k, v in it.items()} for it in bank["items"]]))
        print("BANK", bank["bank_id"], len(attack_bank), "sessions", len(bank_sessions), flush=True)

        for target, seed in bank_todo:
            cdir = bdir / target / f"seed{seed}"
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "DONE").unlink(missing_ok=True)
            tf = time.monotonic()
            model = make_model(target, seed, len(x_normal), len(x_attack), args.n_jobs)
            fit_model(model, target, x_train, y_train)
            if target == "random_forest":
                # sklearn RF predict_proba with n_jobs>1 sums tree outputs in a
                # thread-dependent order (ulp-level jitter, G0 finding 2026-11-29);
                # n_jobs=1 gives the deterministic sequential sum.
                model.n_jobs = args.predict_n_jobs
            ai = list(model.classes_).index(1)
            cal_scores = model.predict_proba(x_cal)[:, ai]
            test_scores = model.predict_proba(x_test)[:, ai]
            a_scores = model.predict_proba(x_attack_test)[:, ai]
            need(all(np.isfinite(v).all() for v in (cal_scores, test_scores, a_scores)), "Non-finite score")
            row = dict(
                split=split, bank_id=bank["bank_id"], arm=bank["arm"], detector=target, model_seed=seed,
                balance_seed=args.balance_seed, normal_rule=args.normal_rule,
                rf_predict_n_jobs=args.predict_n_jobs if target == "random_forest" else None,
                normal_train_windows=len(train), attack_train_windows=len(attack_bank),
                attack_train_sessions=len(bank_sessions),
                normal_calibration_windows=len(cal), normal_test_windows=len(test),
                A_final_windows=len(a_final), A_final_sessions=len(sess_index),
                target_calibration_fpr=PRIMARY_TARGET_FPR,
            )
            thresholds = {}
            for tfpr in (PRIMARY_TARGET_FPR, *EXTRA_TARGET_FPRS):
                thr = quantile_threshold(cal_scores, target_fpr=tfpr)
                thresholds[tfpr] = thr
                det = a_scores > thr
                tag = "" if tfpr == PRIMARY_TARGET_FPR else f"_at{int(round(tfpr * 100))}"
                row["empirical_calibration_fpr" + tag] = float(np.mean(cal_scores > thr))
                row["threshold" + tag] = float(thr)
                row["test_normal_fpr" + tag] = float(np.mean(test_scores > thr))
                row["A_final_tpr" + tag] = float(det.mean())
                row["A_final_session_any_rate" + tag] = float(np.mean([det[ix].any() for ix in sess_lists]))
                for f in families:
                    row[f"tpr_{f}{tag}"] = float(det[fam_index[f]].mean())
            row["fit_seconds"] = round(time.monotonic() - tf, 2)
            tmp = cdir / "scores.partial.npz"
            np.savez_compressed(tmp, cal=np.asarray(cal_scores, dtype=np.float64),
                                test=np.asarray(test_scores, dtype=np.float64),
                                afinal=np.asarray(a_scores, dtype=np.float64),
                                target_fprs=np.array(list(thresholds), dtype=np.float64),
                                thresholds=np.array(list(thresholds.values()), dtype=np.float64))
            os.replace(tmp, cdir / "scores.npz")
            if args.save_models:
                joblib.dump(model, cdir / "model.joblib", compress=3)
            atomic_json(cdir / "RESULT.json", row)
            atomic_write_text(cdir / "DONE", now_iso() + "\n")
            results.append(row)
            print("EVAL", bank["bank_id"], target, seed, "TPR", round(row["A_final_tpr"] * 100, 3),
                  "FPR", round(row["test_normal_fpr"] * 100, 3), "thr", repr(row["threshold"]), flush=True)

    # collect all finished rows for this split (including earlier invocations)
    all_rows = [loadjson(p) for p in sorted(out.glob("*/*/seed*/RESULT.json"))
                if (p.parent / "DONE").is_file()]
    if all_rows:
        keys = list(dict.fromkeys(k for r in all_rows for k in r))
        tmp = out / "RESULTS.partial.csv"
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(all_rows)
        os.replace(tmp, out / "RESULTS.csv")
    receipt = dict(
        status="JISA_V2_TRANSFER_SPLIT_PASS", split=split, finished_utc=now_iso(),
        runner_sha256=sha(Path(__file__)), runner_path=str(Path(__file__).resolve()),
        argv=sys.argv, banks=[b["bank_id"] for b in banks], targets=args.targets,
        model_seeds=args.model_seeds, n_jobs=args.n_jobs, predict_n_jobs=args.predict_n_jobs, save_models=args.save_models,
        new_rows_this_invocation=len(results), total_rows=len(all_rows),
        elapsed_seconds=round(time.monotonic() - t0, 2), mlp_config=MLP_CONFIG,
        env=env_receipt, libraries=library_versions(), host=platform.node(),
        pins=PINS, dependency_pins=DEPENDENCY_PINS,
        thread_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
    )
    atomic_json(out / f"RECEIPT_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json", receipt)
    print("JISA_V2_TRANSFER_SPLIT_PASS", split, "rows", len(all_rows), "sec", receipt["elapsed_seconds"], flush=True)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--banks", nargs="+", required=True,
                    help="rq2:<method> | ablation:<method> | stage2:cge|<m+m> | spec:<json>")
    ap.add_argument("--targets", nargs="+", default=["random_forest", "xgboost"], choices=TARGETS)
    ap.add_argument("--model-seeds", nargs="+", type=int, default=[PILOT_SEED])
    ap.add_argument("--balance-seed", type=int, default=PILOT_SEED)
    ap.add_argument("--normal-rule", default="equal",
                    choices=("equal", "R1_equal_passwarn", "R2_equal_pass", "R3_cap_passwarn", "R4_cap_pass"))
    ap.add_argument("--n-jobs", type=int, default=PILOT_N_JOBS)
    ap.add_argument("--predict-n-jobs", type=int, default=1,
                    help="RF prediction threads; 1 = deterministic (A2_G0 used 4, pilot-identical)")
    ap.add_argument("--save-models", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
    ap.add_argument("--force", action="store_true", help="refit combos that already have DONE")
    ap.add_argument("--check-only", action="store_true", help="verify inputs and banks, fit nothing")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    env_receipt = verify_environment(args.allow_dirty)
    if args.check_only:
        info = split_inputs(args.split)
        for tok in args.banks:
            b = resolve_bank(tok, args.split, info)
            print("BANK_OK", b["bank_id"], "items", len(b["items"]), flush=True)
        print("CHECK_PASS", args.split, "A_final_sessions", len(info["a_entries"]), flush=True)
        return
    evaluate_split(args, env_receipt)


if __name__ == "__main__":
    main()
