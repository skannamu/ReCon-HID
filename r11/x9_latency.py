#!/usr/bin/env python3
"""X9b (2026-12-02, post hoc, descriptive; pre-registered in working/LOG.md): inference cost. A synthetic
200-keystroke command session (r11/tool_gen, mid-range controls; no participant data) is turned into raw events,
states, 50-keystroke windows and 612-d features exactly as in the pipeline, and scored by the stored GG and
STAT960 models of one split (RF/XGBoost/MLP), one thread. Reports the median of 5 runs, per window."""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from d1.common import write_session  # noqa: E402
from r11 import tool_gen as T  # noqa: E402
from transfer import runner as R  # noqa: E402


def main():
    import joblib
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
    from src.data_v2 import FeatureV2WindowDataset
    from src.journal_extension import detector_baselines as db
    from transfer.normal_rules import apply_rule
    split = "test_p001__cal_p003"
    O = R.V2_OUT_ROOT
    out = O / "R11_X9"
    tmp = out / "_lat"
    info = R.split_inputs(split)
    train_raw, _, _ = _load_frozen_normal_splits(dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"],
                                                 parent_split_manifest=info["role"])
    train, _ = apply_rule(train_raw, "equal", 20261107)
    norm = db._fit_normalizer(train)
    pol = T.ToolPolicy(u=(0.5, 0.5, 0.5, 0.5))
    res = {}
    ext = []
    for rep in range(5):
        st = T.strokes(pol, 200, 1000 + rep)
        t0 = time.perf_counter()
        rec = write_session(tmp / f"r{rep}", f"lat_{rep}", st, scenario="latency", input_source="x9b", metadata={})
        ds, _ = FeatureV2WindowDataset.from_paths([rec["window_path"]])
        x = db._full_features(ds, norm)
        ext.append((time.perf_counter() - t0) / len(ds))
    res["windows_per_session"] = int(len(ds))
    res["extract_ms_per_window"] = 1000 * float(np.median(ext))
    for b in ("rq2__recon_hid", "spec__STAT960"):
        for t in ("random_forest", "xgboost", "mlp"):
            m = joblib.load(O / "B_MAIN" / split / b / t / "seed20261107/model.joblib")
            if hasattr(m, "n_jobs"):
                m.n_jobs = 1
            one, batch = [], []
            for _ in range(5):
                t0 = time.perf_counter()
                for i in range(len(x)):
                    m.predict_proba(x[i:i + 1])
                one.append((time.perf_counter() - t0) / len(x))
                t0 = time.perf_counter()
                m.predict_proba(x)
                batch.append((time.perf_counter() - t0) / len(x))
            res[f"{b}|{t}|ms_per_window_single"] = 1000 * float(np.median(one))
            res[f"{b}|{t}|ms_per_window_batch"] = 1000 * float(np.median(batch))
            res[f"{b}|{t}|model_mb"] = os.path.getsize(O / "B_MAIN" / split / b / t / "seed20261107/model.joblib") / 1e6
    shutil.rmtree(tmp)
    json.dump(res, open(out / "X9_LATENCY.json", "w"), indent=1)
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}, indent=0))


if __name__ == "__main__":
    main()
