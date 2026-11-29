#!/usr/bin/env python3
"""D3/F source-LSTM scoring: the frozen D5_fixed defenders of the five source arms
(RQ2: recon_hid=GG, random_iterative=RR, static_mixed=SMIX; ablation: GR, RG) score the
Test-normal windows (integrity: must reproduce the saved D5_fixed V_final predictions) and
the requested evaluation inputs. Decision rule and 1% threshold are the defender's own
calibration (max_component_threshold_ratio, Calibration participant only).
Integrity: Test-normal decision scores must equal the saved V_final predictions exactly (CUDA).

--inputs aconf   : A_conf sets X1, X2, N, R + SBU + Test q1ms (D3; confirmatory)
--inputs selftest: A_final (already inspected) as a pseudo set, no external data
--inputs physical: the 49 physical sessions (Phase F)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from transfer import runner as R  # noqa: E402

OUT_ROOT = R.V2_OUT_ROOT
RQ2 = Path("/data/reconhid_js/reruns/N10_RQ2_NEW_RUNS")
ABL = Path("/data/reconhid_js/reruns/N10_ABLATION_NEW_RUNS")
METHODS = {"GG": ("rq2", "recon_hid"), "RR": ("rq2", "random_iterative"), "SMIX": ("rq2", "static_mixed"),
           "GR": ("ablation", "guided_window_random_parent"), "RG": ("ablation", "random_window_guided_parent")}
D2 = OUT_ROOT / "D2_EXT_NORMAL"


def run_dir(kind, split):
    if kind == "rq2":
        return RQ2 / f"n10_rq2_smoke_n10_rq2_paper_fullrun_v1_{split}" / split
    return ABL / f"n10_rq2_smoke_ablation_fullv1_{split}" / split


def frozen_dir(kind, method, split):
    fe = run_dir(kind, split) / method / "fixed_endpoints/D5_fixed/final_evaluation"
    cands = [p.parent for p in (fe / "frozen_defender").rglob("best_model.pt")]
    R.need(len(cands) == 1, f"frozen defender not unique for {kind}/{method}/{split}")
    return cands[0], fe / "V_final/normal_test_window_predictions.csv"


def load_ds(paths):
    from src.data_v2 import FeatureV2WindowDataset
    ds, _ = FeatureV2WindowDataset.from_paths(paths)
    return ds


def main():
    from src.coevolution_v9.bundle import load_defender_bundle
    from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", choices=("aconf", "selftest", "physical"), required=True)
    ap.add_argument("--aconf", default=str(OUT_ROOT / "D1_CONF/A_CONF_MANIFEST.json"))
    ap.add_argument("--physical-list", default="")
    ap.add_argument("--device", default="cuda:0",
                    help="the saved D5_fixed predictions were computed on CUDA; CPU differs by up to 2e-3 (1/12,041 "
                         "decisions on the selftest split), so integrity requires CUDA")
    a = ap.parse_args()
    t0 = time.monotonic()
    out = Path(a.out).resolve() / a.split
    R.need(R.within(out, OUT_ROOT), "out outside V2 root")
    R.need(not (out / "DONE").exists(), "split already scored")
    out.mkdir(parents=True, exist_ok=True)
    info = R.split_inputs(a.split)
    _, cal, test = _load_frozen_normal_splits(
        dataset_root=R.NORMAL_ROOT, manifest_path=info["normal_manifest"], parent_split_manifest=info["role"])

    inputs = {}
    if a.inputs == "selftest":
        inputs["AFINAL"] = load_ds(info["attack_paths"])
    elif a.inputs == "aconf":
        aconf = json.loads(Path(a.aconf).read_text())
        for name in ("X1", "X2", "N", "R"):
            inputs[name] = load_ds([w["window_path"] for w in aconf["windows"] if w["set"] == name])
        sbu = [json.loads(l) for l in (D2 / "SBU_MANIFEST.jsonl").read_text().splitlines() if l.strip()]
        inputs["SBU"] = load_ds([r["window_path"] for r in sbu if not r["excluded"]])
        q = [json.loads(l) for l in (D2 / "private_n10_q1ms/N10_Q1MS_MANIFEST.jsonl").read_text().splitlines() if l.strip()]
        ts = {s.session_id for s in test}
        qds = load_ds([r["q1ms_path"] for r in q if r["participant"] == info["test"]])
        inputs["Q1"] = type(qds)([s for s in qds if s.session_id in ts])
        R.need(len(inputs["Q1"]) == len(test), "q1ms window count")
    else:
        paths = [l.strip() for l in Path(a.physical_list).read_text().splitlines() if l.strip()]
        inputs["PHYS"] = load_ds(paths)

    rows = []
    for arm, (kind, method) in METHODS.items():
        fdir, pred_csv = frozen_dir(kind, method, a.split)
        b = load_defender_bundle(fdir, map_location=a.device)
        thr = float(b._decision_threshold())
        st = b.score_dataset(test, device=a.device)
        saved = {}
        with open(pred_csv) as f:
            for r in csv.DictReader(f):
                saved[(r["session_id"], int(r["window_id"]))] = (float(r["decision_score"]), int(r["predicted_attack"]))
        keys = [(s.session_id, int(s.window_id)) for s in test]
        R.need(set(keys) == set(saved), f"{arm}: test window set differs from saved D5_fixed predictions")
        ref = np.array([saved[k][0] for k in keys])
        refp = np.array([saved[k][1] for k in keys])
        diff = float(np.max(np.abs(st.decision_score - ref)))
        agree = float(np.mean(st.predicted_attack.astype(int) == refp))
        res = dict(test=np.asarray(st.decision_score, np.float64), threshold=np.array([thr]))
        for k, ds in inputs.items():
            res[k] = np.asarray(b.score_dataset(ds, device=a.device).decision_score, np.float64)
        np.savez_compressed(out / f"lstm_{arm}.npz", **res)
        rows.append(dict(arm=arm, method=method, frozen_dir=str(fdir), model_sha256=R.sha(fdir / "best_model.pt"),
                         threshold=thr, test_max_abs_diff_vs_saved=diff, test_decision_agreement=agree,
                         test_fpr=float(np.mean(st.decision_score > thr))))
        R.need(agree == 1.0 and diff <= 1e-6, f"{arm}: integrity vs saved D5_fixed predictions failed "
                                                 f"(max diff {diff}, agreement {agree})")
    meta = {}
    for k, ds in inputs.items():
        meta[k + "_session"] = np.array([s.session_id for s in ds])
        meta[k + "_scenario"] = np.array([s.scenario for s in ds])
        meta[k + "_participant"] = np.array([s.participant_id for s in ds])
    priv = out / "private"
    priv.mkdir(mode=0o700, exist_ok=True)
    np.savez_compressed(priv / "index.npz", **meta)
    os.chmod(priv / "index.npz", 0o600)
    R.atomic_json(out / "RECEIPT.json", dict(split=a.split, inputs=a.inputs, device=a.device, rows=rows,
                                             script_sha256=R.sha(Path(__file__)),
                                             seconds=round(time.monotonic() - t0, 1), finished=R.now_iso()))
    R.atomic_write_text(out / "DONE", R.now_iso() + "\n")
    print("DONE", a.split, json.dumps([(r["arm"], round(r["test_max_abs_diff_vs_saved"], 8),
                                        r["test_decision_agreement"]) for r in rows]), flush=True)


if __name__ == "__main__":
    main()
