#!/usr/bin/env python3
"""B6 / D3 key secondary: proximity of evaluation attack sets to the training banks.

Classifier two-sample test: for one split, bank windows (label 0) versus evaluation-set
windows (label 1) in the split's normalised 612-d feature space; 5-fold stratified CV of a
RandomForest (200 trees, min_samples_leaf 2, balanced, seed 20261130); AUROC of the
out-of-fold scores. 0.5 = indistinguishable (close), 1.0 = fully separable (far).
Evaluation sets: A_final families (seen), A_conf X1/X2/N/R (after generation).
No detector is used. Run on the 10 designated splits (protocols/E_DESIGNATED_SPLITS.txt).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

OUT_ROOT = R.V2_OUT_ROOT
B_SPECS = OUT_ROOT / "B_SPECS"
BANKS = {"RR": "rq2:random_iterative", "GR": "ablation:guided_window_random_parent",
         "RG": "ablation:random_window_guided_parent", "GG": "rq2:recon_hid", "SMIX": "rq2:static_mixed",
         "STAT2448": "stage2:cge", "STAT960": "spec:{B}/STAT960.json", "H_GG": "spec:{B}/H_GG.json",
         "H_RR": "spec:{B}/H_RR.json"}


def main():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.data_v2 import FeatureV2WindowDataset
    from src.journal_extension import detector_baselines as db
    from transfer.normal_rules import apply_rule

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--aconf", default=str(OUT_ROOT / "D1_CONF/A_CONF_MANIFEST.json"))
    ap.add_argument("--max-per-side", type=int, default=2000)
    a = ap.parse_args()
    t0 = time.monotonic()
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, OUT_ROOT), "out outside V2 root")
    out.mkdir(parents=True, exist_ok=True)
    info = R.split_inputs(a.split)
    train_raw, _, _ = _load_frozen_normal_splits(
        dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"], parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    norm = db._fit_normalizer(train)
    rng = np.random.default_rng(20261130)

    def cap(x):
        return x if len(x) <= a.max_per_side else x[np.sort(rng.choice(len(x), a.max_per_side, replace=False))]

    evals = {}
    af, _ = FeatureV2WindowDataset.from_paths(info["attack_paths"])
    for fam in sorted({s.scenario for s in af}):
        evals[f"Afinal:{fam}"] = db._full_features(type(af)([s for s in af if s.scenario == fam]), norm)
    if Path(a.aconf).is_file():
        ac = json.loads(Path(a.aconf).read_text())
        for name in ("X1", "X2", "N", "R"):
            ds, _ = FeatureV2WindowDataset.from_paths([w["window_path"] for w in ac["windows"] if w["set"] == name])
            evals[f"Aconf:{name}"] = db._full_features(ds, norm)
    banks = {}
    for arm, tok in BANKS.items():
        bank = R.load_bank(R.resolve_bank(tok.replace("{B}", str(B_SPECS / a.split)), a.split, info))
        banks[arm] = db._full_features(bank, norm)
    rows = []
    for arm, xb in banks.items():
        for name, xe in evals.items():
            x0, x1 = cap(xb), cap(xe)
            x = np.concatenate([x0, x1])
            y = np.r_[np.zeros(len(x0)), np.ones(len(x1))]
            oof = np.zeros(len(y))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=20261130).split(x, y):
                m = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced",
                                           random_state=20261130, n_jobs=4).fit(x[tr], y[tr])
                oof[te] = m.predict_proba(x[te])[:, 1]
            rows.append(dict(split=a.split, bank=arm, eval_set=name, n_bank=len(x0), n_eval=len(x1),
                             two_sample_auc=float(roc_auc_score(y, oof))))
    R.atomic_json(out / "PROXIMITY.json", dict(split=a.split, rows=rows, script_sha256=R.sha(Path(__file__)),
                                               seconds=round(time.monotonic() - t0, 1), finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, len(rows), round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
