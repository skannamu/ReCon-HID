from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.journal_extension.normal_behavior_fit import (
    fit_profile,
)

from .evaluator import (
    _seed,
    run_attack_centric_final_evaluation,
)


STATIC_METHODS = (
    "constant",
    "gaussian",
    "empirical",
)


def _read_json(
    path: Path,
) -> dict[str, Any]:
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def _write_json(
    path: Path,
    obj: dict[str, Any],
) -> None:
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )


def _resolve_roles(
    split_dir: Path,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    manifest = _read_json(
        split_dir
        / "recon_hid"
        / "defenders"
        / "D0"
        / "split_manifest.json"
    )

    train = tuple(
        str(x)
        for x in manifest["train_groups"]
    )

    cal = tuple(
        str(x)
        for x in manifest[
            "calibration_groups"
        ]
    )

    test = tuple(
        str(x)
        for x in manifest["test_groups"]
    )

    if (
        set(train) & set(cal)
        or set(train) & set(test)
        or set(cal) & set(test)
    ):
        raise ValueError(
            "Participant role overlap"
        )

    return train, cal, test


def _generate_one_method(
    *,
    profile_path: Path,
    output_dir: Path,
    method: str,
    candidates: int,
    keystrokes: int,
    seed: int,
) -> None:
    command = [
        sys.executable,
        "-m",
        (
            "src.journal_extension."
            "baseline_attack_generator"
        ),
        "--profile",
        str(profile_path),
        "--output-dir",
        str(output_dir),
        "--methods",
        method,
        "--candidates-per-method",
        str(candidates),
        "--keystrokes",
        str(keystrokes),
        "--seed",
        str(seed),
    ]

    subprocess.run(
        command,
        check=True,
    )


def _manifest_rows(
    path: Path,
) -> int:
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return sum(
            1
            for line in f
            if line.strip()
        )


def run_attack_centric_split(
    *,
    protocol_path: str | Path,
    split_dir: str | Path,
    dataset_root: str | Path,
    validator_csv: str | Path,
    output_dir: str | Path,
    mode: str,
    device: str,
) -> dict[str, Any]:

    protocol_path = Path(
        protocol_path
    ).resolve()

    split_dir = Path(
        split_dir
    ).resolve()

    dataset_root = Path(
        dataset_root
    ).resolve()

    validator_csv = Path(
        validator_csv
    ).resolve()

    output_dir = Path(
        output_dir
    ).resolve()

    if mode not in {
        "smoke_n4",
        "main_n6",
        "main_n10",
    }:
        raise ValueError(
            f"Unsupported mode: {mode}"
        )

    if output_dir.exists():
        raise FileExistsError(
            output_dir
        )

    protocol = _read_json(
        protocol_path
    )

    train, cal, test = (
        _resolve_roles(split_dir)
    )

    expected_train = {
        "smoke_n4": 2,
        "main_n6": 4,
        "main_n10": 8,
    }[mode]

    if len(train) != expected_train:
        raise ValueError(
            f"{mode}: expected "
            f"{expected_train} Train participants, "
            f"got {train}"
        )

    if len(cal) != 1 or len(test) != 1:
        raise ValueError(
            "Expected exactly one Calibration "
            "and one Test participant"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    split_id = split_dir.name

    # --------------------------------------------------------
    # 1. Current split Train-only normal profile
    # --------------------------------------------------------

    profile_dir = (
        output_dir
        / "01_train_normal_profile"
    )

    fit_profile(
        dataset_root=dataset_root,
        validator_csv=validator_csv,
        train_participants=train,
        output_dir=profile_dir,
    )

    profile_path = (
        profile_dir
        / "normal_behavior_profile.json"
    )

    profile = _read_json(
        profile_path
    )

    source = profile["source"]

    requested = set(
        str(x)
        for x in source[
            "train_participants"
        ]
    )

    opened = set(
        str(x)
        for x in source[
            "opened_participants"
        ]
    )

    if requested != set(train):
        raise ValueError(
            "Profile requested participants "
            "do not match split Train"
        )

    if opened != set(train):
        raise ValueError(
            "Profile opened participants "
            "do not match split Train"
        )

    if opened & (
        set(cal) | set(test)
    ):
        raise ValueError(
            "Calibration/Test leakage into "
            "Train-normal profile"
        )

    # --------------------------------------------------------
    # 2. Per-split RF/XGB C/G/E training bank
    # --------------------------------------------------------

    bank_cfg = protocol[
        "rf_xgb_attack_training"
    ]

    if (
        bank_cfg[
            "generation_scope"
        ]
        != "per_split_train_only"
    ):
        raise ValueError(
            "C/G/E generation scope mismatch"
        )

    candidates = int(
        bank_cfg[
            "candidate_sessions_per_method"
        ]
    )

    keystrokes = int(
        bank_cfg[
            "logical_keystrokes_per_session"
        ]
    )

    bank_root = (
        output_dir
        / "02_supervised_attack_train"
    )

    bank_root.mkdir()

    protocol_id = str(
        protocol["protocol_id"]
    )

    base_seed = int(
        protocol[
            "seed_contract"
        ][
            "base_seed"
        ]
    )

    attack_seeds: dict[
        str,
        int,
    ] = {}

    for method in STATIC_METHODS:
        component = (
            f"cge::{method}::"
            "supervised_training"
        )

        method_seed = _seed(
            protocol_id=protocol_id,
            split_id=split_id,
            component=component,
            base_seed=base_seed,
        )

        attack_seeds[
            method
        ] = method_seed

        method_root = (
            bank_root
            / method
        )

        _generate_one_method(
            profile_path=profile_path,
            output_dir=method_root,
            method=method,
            candidates=candidates,
            keystrokes=keystrokes,
            seed=method_seed,
        )

        manifest = (
            method_root
            / "baseline_manifest.jsonl"
        )

        if not manifest.is_file():
            raise FileNotFoundError(
                manifest
            )

        rows = _manifest_rows(
            manifest
        )

        if rows != candidates:
            raise ValueError(
                f"{method}: expected "
                f"{candidates} candidates, "
                f"got {rows}"
            )

    # --------------------------------------------------------
    # 3. Six-detector common A_final evaluation
    # --------------------------------------------------------

    eval_output = (
        output_dir
        / "03_common_afinal_eval"
    )

    summary = (
        run_attack_centric_final_evaluation(
            protocol_path=protocol_path,
            split_dir=split_dir,
            dataset_root=dataset_root,
            validator_csv=validator_csv,
            attack_train_root=bank_root,
            output_dir=eval_output,
            device=device,
        )
    )

    if summary["status"] != "PASS":
        raise RuntimeError(
            "Attack-centric evaluation did not PASS"
        )

    if (
        summary["A_final"]
        ["training_source_overlap"]
        is not False
    ):
        raise RuntimeError(
            "A_final/train-bank overlap detected"
        )

    # --------------------------------------------------------
    # 4. Split-level provenance manifest
    # --------------------------------------------------------

    result = {
        "status":
            "PASS",
        "mode":
            mode,
        "split_id":
            split_id,
        "roles": {
            "train":
                list(train),
            "calibration":
                list(cal),
            "test":
                list(test),
        },
        "train_profile": {
            "path":
                str(profile_path),
            "requested_participants":
                sorted(requested),
            "opened_participants":
                sorted(opened),
            "cal_test_leakage":
                False,
        },
        "supervised_attack_train": {
            "root":
                str(bank_root),
            "methods":
                list(STATIC_METHODS),
            "candidate_sessions_per_method":
                candidates,
            "logical_keystrokes_per_session":
                keystrokes,
            "seeds":
                attack_seeds,
            "fit_source":
                "current_split_train_normal_only",
            "A_final_used":
                False,
        },
        "evaluation": {
            "output":
                str(eval_output),
            "same_A_final_for_all_detectors":
                True,
            "detector_count":
                len(
                    summary["detectors"]
                ),
            "detectors":
                sorted(
                    summary["detectors"]
                ),
            "A_final_candidates":
                summary["A_final"]
                ["candidate_count"],
            "A_final_windows":
                summary["A_final"]
                ["window_count"],
        },
    }

    _write_json(
        output_dir
        / "split_run_manifest.json",
        result,
    )

    return result
