from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.journal_extension import detector_baselines as db

from .detectors import (
    DecisionResult,
    build_attack_centric_suite,
)


def _read_json(
    path: Path,
) -> dict[str, Any]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def _sha256(
    path: Path,
) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def _atomic_json(
    path: Path,
    obj: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    tmp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    tmp.replace(path)


def _write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        raise ValueError(
            f"No rows to write: {path}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def _seed(
    *,
    protocol_id: str,
    split_id: str,
    component: str,
    base_seed: int,
) -> int:
    text = (
        f"{protocol_id}::{split_id}::"
        f"{component}::{base_seed}"
    )

    digest = hashlib.sha256(
        text.encode("utf-8")
    ).digest()

    return int.from_bytes(
        digest[:4],
        "big",
    ) & 0x7FFFFFFF


def _prediction_rows(
    dataset,
    result: DecisionResult,
    *,
    dataset_type: str,
) -> list[dict[str, Any]]:
    if len(dataset) != len(
        result.predicted_attack
    ):
        raise ValueError(
            "Dataset/prediction length mismatch"
        )

    rows: list[dict[str, Any]] = []

    for i, sample in enumerate(dataset):
        rows.append({
            "dataset_type":
                dataset_type,
            "participant_id":
                sample.participant_id,
            "session_id":
                sample.session_id,
            "scenario_or_family":
                sample.scenario,
            "window_id":
                sample.window_id,
            "source_file":
                sample.source_file,
            "row_number":
                sample.row_number,
            "decision_score":
                float(
                    result.decision_score[i]
                ),
            "predicted_attack":
                int(
                    result.predicted_attack[i]
                ),
        })

    return rows


def _group_metrics(
    rows: list[dict[str, Any]],
    *,
    keys: tuple[str, ...],
    truth_attack: bool,
) -> list[dict[str, Any]]:
    grouped: dict[
        tuple[str, ...],
        list[dict[str, Any]],
    ] = {}

    for row in rows:
        key = tuple(
            str(row[k])
            for k in keys
        )

        grouped.setdefault(
            key,
            [],
        ).append(row)

    result: list[dict[str, Any]] = []

    for key in sorted(grouped):
        group = grouped[key]

        predicted = np.asarray(
            [
                int(
                    row["predicted_attack"]
                )
                for row in group
            ],
            dtype=np.int64,
        )

        positive_rate = float(
            predicted.mean()
        )

        item = {
            name: value
            for name, value
            in zip(
                keys,
                key,
                strict=True,
            )
        }

        item.update({
            "window_count":
                len(group),
            "predicted_attack_count":
                int(predicted.sum()),
            "positive_rate":
                positive_rate,
            "fpr":
                (
                    ""
                    if truth_attack
                    else positive_rate
                ),
            "tpr":
                (
                    positive_rate
                    if truth_attack
                    else ""
                ),
            "bypass_rate":
                (
                    1.0 - positive_rate
                    if truth_attack
                    else ""
                ),
            "any_attack_prediction":
                int(bool(predicted.any())),
            "majority_attack_prediction":
                int(
                    positive_rate >= 0.5
                ),
            "mean_decision_score":
                float(
                    np.mean([
                        float(
                            row[
                                "decision_score"
                            ]
                        )
                        for row in group
                    ])
                ),
            "max_decision_score":
                float(
                    np.max([
                        float(
                            row[
                                "decision_score"
                            ]
                        )
                        for row in group
                    ])
                ),
        })

        result.append(item)

    return result


def _validate_protocol(
    protocol: dict[str, Any],
) -> None:
    allowed_statuses = {
        "draft_pre_smoke",
        "frozen_before_N6_results",
    }

    if (protocol.get("status") not in allowed_statuses) and (protocol.get('status') != 'frozen_before_N10_results'):
        raise ValueError(
            "Unsupported attack-centric protocol status: "
            f"{protocol.get('status')!r}"
        )

    feature = protocol[
        "feature_representation"
    ]

    if int(
        feature["full_dimensions"]
    ) != 612:
        raise ValueError(
            "Protocol must use full 612 features"
        )

    if feature[
        "baseline_feature_mode"
    ] != "full_612":
        raise ValueError(
            "Protocol feature mode mismatch"
        )

    threshold = protocol["threshold"]

    if float(
        threshold["target_fpr"]
    ) != 0.01:
        raise ValueError(
            "Target FPR must be 0.01"
        )

    attack = protocol[
        "canonical_attack"
    ]

    for key in (
        "used_for_training",
        "used_for_calibration",
        "used_for_model_selection",
        "used_for_hardening",
    ):
        if bool(attack[key]):
            raise ValueError(
                f"A_final leakage contract failed: {key}"
            )


def _resolve_split(
    split_dir: Path,
) -> dict[str, Any]:
    split_dir = split_dir.resolve()

    recon = split_dir / "recon_hid"

    d0 = (
        recon
        / "defenders"
        / "D0"
    )

    final_eval = (
        recon
        / "final_evaluation"
    )

    dfinal = (
        final_eval
        / "frozen_defender"
    )

    afinal = (
        final_eval
        / "A_final"
    )

    final_manifest_path = (
        final_eval
        / "final_evaluation_manifest.json"
    )

    final_metrics_path = (
        final_eval
        / "V_final"
        / "final_metrics.json"
    )

    required = [
        d0,
        dfinal,
        afinal,
        final_manifest_path,
        final_metrics_path,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    split_manifest = _read_json(
        d0 / "split_manifest.json"
    )

    train = [
        str(x)
        for x in split_manifest[
            "train_groups"
        ]
    ]

    calibration = [
        str(x)
        for x in split_manifest[
            "calibration_groups"
        ]
    ]

    test = [
        str(x)
        for x in split_manifest[
            "test_groups"
        ]
    ]

    db._assert_role_disjoint(
        train,
        calibration,
        test,
    )

    return {
        "split_dir":
            split_dir,
        "split_id":
            split_dir.name,
        "recon_dir":
            recon,
        "d0_dir":
            d0,
        "dfinal_dir":
            dfinal,
        "afinal_root":
            afinal,
        "final_manifest_path":
            final_manifest_path,
        "final_metrics_path":
            final_metrics_path,
        "train":
            train,
        "calibration":
            calibration,
        "test":
            test,
    }


def _verify_original_final_contract(
    resolved: dict[str, Any],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    final_manifest = _read_json(
        resolved["final_manifest_path"]
    )

    final_metrics = _read_json(
        resolved["final_metrics_path"]
    )

    if final_manifest.get(
        "status"
    ) != "COMPLETE":
        raise ValueError(
            "Original final evaluation is not COMPLETE"
        )

    if final_metrics.get(
        "status"
    ) != "PASS":
        raise ValueError(
            "Original final metrics are not PASS"
        )

    methodology = final_metrics.get(
        "methodology",
        {},
    )

    required_false = (
        "threshold_recalibrated_on_final_data",
        "model_selected_on_final_data",
        "A_final_used_for_training",
        "A_final_parent_policy_used",
    )

    for key in required_false:
        if bool(
            methodology.get(
                key,
                True,
            )
        ):
            raise ValueError(
                f"Original A_final leakage guard failed: {key}"
            )

    if not bool(
        methodology.get(
            "defender_frozen_before_scoring",
            False,
        )
    ):
        raise ValueError(
            "D_final was not frozen before final scoring"
        )

    lineage = final_metrics.get(
        "lineage_audit",
        {}
    )

    if lineage.get(
        "status"
    ) != "PASS":
        raise ValueError(
            "Original A_final lineage audit is not PASS"
        )

    manifest_path = Path(
        str(
            final_manifest[
                "A_final_manifest_path"
            ]
        )
    )

    expected_sha = str(
        final_manifest[
            "A_final_manifest_sha256"
        ]
    )

    if _sha256(
        manifest_path
    ) != expected_sha:
        raise RuntimeError(
            "A_final manifest hash mismatch"
        )

    freeze_manifest = _read_json(
        resolved[
            "dfinal_dir"
        ]
        / "freeze_manifest.json"
    )

    for artifact in freeze_manifest[
        "artifacts"
    ]:
        local_path = (
            resolved["dfinal_dir"]
            / str(artifact["name"])
        )

        if _sha256(
            local_path
        ) != str(
            artifact["sha256"]
        ):
            raise RuntimeError(
                "Frozen D_final artifact changed: "
                f"{local_path}"
            )

    expected_families = set(
        protocol[
            "canonical_attack"
        ][
            "expected_families"
        ]
    )

    return {
        "final_manifest":
            final_manifest,
        "final_metrics":
            final_metrics,
        "expected_families":
            expected_families,
    }


def run_attack_centric_final_evaluation(
    *,
    protocol_path: str | Path,
    split_dir: str | Path,
    dataset_root: str | Path,
    validator_csv: str | Path,
    attack_train_root: str | Path,
    output_dir: str | Path,
    device: str = "cuda",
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

    attack_train_root = Path(
        attack_train_root
    ).resolve()

    output_dir = Path(
        output_dir
    ).resolve()

    if output_dir.exists():
        raise FileExistsError(
            output_dir
        )

    protocol = _read_json(
        protocol_path
    )

    _validate_protocol(
        protocol
    )

    resolved = _resolve_split(
        split_dir
    )

    original = (
        _verify_original_final_contract(
            resolved,
            protocol,
        )
    )

    afinal_dataset = (
        db._load_attack_bank(
            resolved[
                "afinal_root"
            ]
        )
    )

    afinal_sessions = {
        str(sample.session_id)
        for sample in afinal_dataset
    }

    afinal_families = {
        str(sample.scenario)
        for sample in afinal_dataset
    }

    expected_count = int(
        protocol[
            "canonical_attack"
        ][
            "expected_candidate_count"
        ]
    )

    if len(
        afinal_sessions
    ) != expected_count:
        raise ValueError(
            "A_final candidate count mismatch: "
            f"expected={expected_count}, "
            f"actual={len(afinal_sessions)}"
        )

    if afinal_families != (
        original[
            "expected_families"
        ]
    ):
        raise ValueError(
            "A_final family mismatch: "
            f"expected={sorted(original['expected_families'])}, "
            f"actual={sorted(afinal_families)}"
        )

    attack_train_dataset = (
        db._load_attack_bank(
            attack_train_root
        )
    )

    train_sources = {
        str(
            Path(
                sample.source_file
            ).resolve()
        )
        for sample
        in attack_train_dataset
    }

    afinal_sources = {
        str(
            Path(
                sample.source_file
            ).resolve()
        )
        for sample
        in afinal_dataset
    }

    overlap = (
        train_sources
        & afinal_sources
    )

    if overlap:
        raise ValueError(
            "RF/XGB attack-training bank overlaps A_final: "
            f"{sorted(overlap)[:5]}"
        )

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

    split_id = str(
        resolved["split_id"]
    )

    seeds = {
        component:
            _seed(
                protocol_id=protocol_id,
                split_id=split_id,
                component=component,
                base_seed=base_seed,
            )
        for component in (
            "normal_balance",
            "random_forest",
            "xgboost",
            "isolation_forest",
        )
    }

    suite = build_attack_centric_suite(
        dataset_root=dataset_root,
        validator_csv=validator_csv,
        train_participants=
            resolved["train"],
        calibration_participants=
            resolved["calibration"],
        test_participants=
            resolved["test"],
        attack_train_root=
            attack_train_root,
        recon_d0_dir=
            resolved["d0_dir"],
        recon_dfinal_dir=
            resolved["dfinal_dir"],
        balance_seed=
            seeds["normal_balance"],
        rf_seed=
            seeds["random_forest"],
        xgb_seed=
            seeds["xgboost"],
        if_seed=
            seeds["isolation_forest"],
        isolation_forest_params=
            protocol[
                "detectors"
            ][
                "isolation_forest"
            ],
        one_class_svm_params=
            protocol[
                "detectors"
            ][
                "one_class_svm"
            ],
        recon_device=device,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    detector_rows: list[
        dict[str, Any]
    ] = []

    detector_json: dict[
        str,
        Any,
    ] = {}

    for (
        name,
        adapter,
    ) in suite.adapters.items():

        normal_result = (
            adapter.score_dataset(
                suite.test
            )
        )

        attack_result = (
            adapter.score_dataset(
                afinal_dataset
            )
        )

        normal_rows = _prediction_rows(
            suite.test,
            normal_result,
            dataset_type="normal_test",
        )

        attack_rows = _prediction_rows(
            afinal_dataset,
            attack_result,
            dataset_type="A_final",
        )

        normal_sessions = (
            _group_metrics(
                normal_rows,
                keys=(
                    "participant_id",
                    "session_id",
                    "scenario_or_family",
                ),
                truth_attack=False,
            )
        )

        attack_candidates = (
            _group_metrics(
                attack_rows,
                keys=(
                    "session_id",
                    "scenario_or_family",
                ),
                truth_attack=True,
            )
        )

        attack_families = (
            _group_metrics(
                attack_rows,
                keys=(
                    "scenario_or_family",
                ),
                truth_attack=True,
            )
        )

        detector_dir = (
            output_dir
            / name
        )

        _write_csv(
            detector_dir
            / "normal_test_window_predictions.csv",
            normal_rows,
        )

        _write_csv(
            detector_dir
            / "A_final_window_predictions.csv",
            attack_rows,
        )

        _write_csv(
            detector_dir
            / "normal_test_session_metrics.csv",
            normal_sessions,
        )

        _write_csv(
            detector_dir
            / "A_final_candidate_metrics.csv",
            attack_candidates,
        )

        _write_csv(
            detector_dir
            / "A_final_family_metrics.csv",
            attack_families,
        )

        normal_pred = np.asarray(
            normal_result.predicted_attack,
            dtype=np.int64,
        )

        attack_pred = np.asarray(
            attack_result.predicted_attack,
            dtype=np.int64,
        )

        normal_session_fpr = [
            float(row["positive_rate"])
            for row in normal_sessions
        ]

        candidate_tpr = [
            float(row["positive_rate"])
            for row in attack_candidates
        ]

        family_tpr = [
            float(row["positive_rate"])
            for row in attack_families
        ]

        metrics = {
            "detector":
                name,
            "threshold":
                float(
                    adapter.threshold
                ),
            "calibration_fpr":
                float(
                    suite.metadata[
                        "detectors"
                    ][
                        name
                    ][
                        "calibration_fpr"
                    ]
                ),
            "test_normal_window_fpr":
                float(
                    normal_pred.mean()
                ),
            "test_normal_macro_session_fpr":
                float(
                    np.mean(
                        normal_session_fpr
                    )
                ),
            "A_final_window_tpr":
                float(
                    attack_pred.mean()
                ),
            "A_final_window_bypass_rate":
                float(
                    1.0
                    - attack_pred.mean()
                ),
            "A_final_macro_candidate_tpr":
                float(
                    np.mean(
                        candidate_tpr
                    )
                ),
            "A_final_macro_candidate_bypass_rate":
                float(
                    1.0
                    - np.mean(
                        candidate_tpr
                    )
                ),
            "A_final_macro_family_tpr":
                float(
                    np.mean(
                        family_tpr
                    )
                ),
            "A_final_macro_family_bypass_rate":
                float(
                    1.0
                    - np.mean(
                        family_tpr
                    )
                ),
            "A_final_candidate_any_detection_rate":
                float(
                    np.mean([
                        int(
                            row[
                                "any_attack_prediction"
                            ]
                        )
                        for row
                        in attack_candidates
                    ])
                ),
            "A_final_candidate_majority_detection_rate":
                float(
                    np.mean([
                        int(
                            row[
                                "majority_attack_prediction"
                            ]
                        )
                        for row
                        in attack_candidates
                    ])
                ),
            "A_final_windows":
                len(afinal_dataset),
            "A_final_candidates":
                len(afinal_sessions),
        }

        detector_rows.append(
            metrics
        )

        detector_json[
            name
        ] = metrics

    _write_csv(
        output_dir
        / "detector_summary.csv",
        detector_rows,
    )

    summary = {
        "status": "PASS",
        "protocol_id":
            protocol_id,
        "protocol_status":
            protocol["status"],
        "protocol_path":
            str(protocol_path),
        "protocol_sha256":
            _sha256(protocol_path),
        "split_id":
            split_id,
        "participants": {
            "train":
                resolved["train"],
            "calibration":
                resolved["calibration"],
            "test":
                resolved["test"],
        },
        "canonical_sources": {
            "A_final":
                str(
                    resolved[
                        "afinal_root"
                    ]
                ),
            "D0":
                str(
                    resolved[
                        "d0_dir"
                    ]
                ),
            "D_final":
                str(
                    resolved[
                        "dfinal_dir"
                    ]
                ),
            "RF_XGB_attack_training":
                str(
                    attack_train_root
                ),
        },
        "A_final": {
            "candidate_count":
                len(
                    afinal_sessions
                ),
            "window_count":
                len(
                    afinal_dataset
                ),
            "families":
                sorted(
                    afinal_families
                ),
            "training_source_overlap":
                False,
        },
        "seeds":
            seeds,
        "suite_metadata":
            suite.metadata,
        "detectors":
            detector_json,
        "methodology": {
            "same_A_final_for_all_detectors":
                True,
            "A_final_used_for_training":
                False,
            "A_final_used_for_threshold":
                False,
            "A_final_used_for_model_selection":
                False,
            "test_used_for_training":
                False,
            "test_used_for_threshold":
                False,
            "full_612_for_RF_XGB_IF_OCSVM":
                True,
            "performance_results_used_for_design":
                False,
        },
    }

    _atomic_json(
        output_dir
        / "evaluation_summary.json",
        summary,
    )

    _atomic_json(
        output_dir
        / "evaluation_complete.json",
        {
            "status": "COMPLETE",
            "summary":
                str(
                    output_dir
                    / "evaluation_summary.json"
                ),
        },
    )

    return summary
