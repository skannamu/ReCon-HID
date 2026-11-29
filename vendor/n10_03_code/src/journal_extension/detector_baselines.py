"""Detector baselines for the ReCon-HID journal extension.

Implemented here:
- Simple Timing: normal-only robust timing anomaly detector.
- Random Forest: supervised full Feature-Schema-v2 detector.

Protocol principles:
- normal sessions are admitted only through the official validator PASS set;
- participant roles are explicit and disjoint;
- normal training uses the same stride-5 participant×scenario balancing
  contract as Stable-v9;
- normalization is fitted on Train normal only;
- RF receives a separate synthetic attack-training bank;
- Calibration normal defines the deployed threshold;
- Test data never affects fitting, training, or threshold selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.data_v2 import (
    BalancedSamplingConfig,
    FeatureV2WindowDataset,
    balanced_subsample,
)
from src.features.schema import (
    EXPECTED_SCHEMA_SHA256,
    FEATURE_SCHEMA_VERSION,
    SEQUENCE_FEATURES,
    WINDOW_CONTEXT_FEATURES,
)
from src.training_v9 import FeatureNormalizerV2
from src.training_v9.scoring import (
    empirical_fpr,
    quantile_threshold,
)


NORMAL_LABELS = {"normal", "benign", "0"}
ATTACK_LABELS = {"attack", "malicious", "1"}

SIMPLE_TIMING_CONTEXT_FEATURES = (
    "press_rate_hz",
    "active_press_interval_median_s",
    "active_press_interval_robust_cv",
    "pause_rate",
    "pause_time_fraction",
    "max_pause_interval_s",
    "hold_time_robust_cv",
)

TARGET_FPR = 0.01
DEFAULT_SEED = 20260902


def _sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
    }


def _normal_label(label: str) -> bool:
    return label.strip().lower() in NORMAL_LABELS


def _attack_label(label: str) -> bool:
    return label.strip().lower() in ATTACK_LABELS


def _load_valid_normal_paths(
    *,
    dataset_root: Path,
    validator_csv: Path,
    participants: Sequence[str],
) -> list[Path]:
    dataset_root = dataset_root.resolve()
    requested = set(participants)

    if not requested:
        raise ValueError(
            "participants must not be empty"
        )

    found_participants: set[str] = set()
    paths: list[Path] = []

    with validator_csv.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        reader = csv.DictReader(f)

        required = {
            "participant_id",
            "status",
            "is_valid_for_training",
            "session_dir",
        }

        missing = required - set(
            reader.fieldnames or ()
        )

        if missing:
            raise ValueError(
                "Validator missing columns: "
                f"{sorted(missing)}"
            )

        for row in reader:
            participant = (
                row["participant_id"].strip()
            )

            if participant not in requested:
                continue

            if row["status"].strip().upper() != "PASS":
                continue

            if not _truthy(
                row["is_valid_for_training"]
            ):
                continue

            session_dir = Path(
                row["session_dir"]
            ).resolve()

            try:
                session_dir.relative_to(
                    dataset_root
                )
            except ValueError as exc:
                raise ValueError(
                    "Validator session escaped "
                    f"dataset root: {session_dir}"
                ) from exc

            window_path = (
                session_dir
                / "window"
                / "window.csv"
            )

            if not window_path.is_file():
                raise FileNotFoundError(
                    window_path
                )

            paths.append(window_path)
            found_participants.add(
                participant
            )

    missing_participants = (
        requested - found_participants
    )

    if missing_participants:
        raise ValueError(
            "No valid sessions for participants: "
            f"{sorted(missing_participants)}"
        )

    return sorted(set(paths))


def _load_normal_role(
    *,
    dataset_root: Path,
    validator_csv: Path,
    participants: Sequence[str],
) -> FeatureV2WindowDataset:
    paths = _load_valid_normal_paths(
        dataset_root=dataset_root,
        validator_csv=validator_csv,
        participants=participants,
    )

    dataset, _reports = (
        FeatureV2WindowDataset.from_paths(
            paths
        )
    )

    actual = {
        sample.participant_id
        for sample in dataset
    }

    expected = set(participants)

    if actual != expected:
        raise ValueError(
            "Normal role participant mismatch: "
            f"expected={sorted(expected)}, "
            f"actual={sorted(actual)}"
        )

    bad_labels = sorted({
        sample.label
        for sample in dataset
        if not _normal_label(sample.label)
    })

    if bad_labels:
        raise ValueError(
            "Normal role contains non-normal "
            f"labels: {bad_labels}"
        )

    return dataset


def _assert_role_disjoint(
    train: Sequence[str],
    calibration: Sequence[str],
    test: Sequence[str],
) -> None:
    a = set(train)
    b = set(calibration)
    c = set(test)

    if a & b or a & c or b & c:
        raise ValueError(
            "Participant leakage across "
            "Train/Calibration/Test"
        )


def _balance_normal_train(
    dataset: FeatureV2WindowDataset,
    *,
    seed: int,
) -> tuple[
    FeatureV2WindowDataset,
    dict[str, Any],
]:
    result = balanced_subsample(
        dataset,
        config=BalancedSamplingConfig(
            enabled=True,
            window_stride=5,
            balance_mode="equal",
            target_windows_per_group=None,
            max_windows_per_group=3000,
            seed=seed,
        ),
    )

    return (
        result.dataset,
        result.report,
    )


def _resolve_attack_window_paths(
    root: Path,
) -> list[Path]:
    root = root.resolve()

    if root.is_file():
        if root.name != "window.csv":
            raise ValueError(
                "Attack file must be window.csv"
            )
        return [root]

    if not root.is_dir():
        raise FileNotFoundError(root)

    paths = sorted(
        p.resolve()
        for p in root.rglob("window.csv")
        if p.is_file()
    )

    if not paths:
        raise FileNotFoundError(
            f"No attack window.csv under {root}"
        )

    return paths


def _load_attack_bank(
    root: Path,
) -> FeatureV2WindowDataset:
    dataset, _ = (
        FeatureV2WindowDataset.from_paths(
            _resolve_attack_window_paths(root)
        )
    )

    bad_labels = sorted({
        sample.label
        for sample in dataset
        if not _attack_label(sample.label)
    })

    if bad_labels:
        raise ValueError(
            "Attack bank contains non-attack "
            f"labels: {bad_labels}"
        )

    return dataset


def _cap_attack_by_method(
    dataset: FeatureV2WindowDataset,
    *,
    maximum_per_method: int,
    seed: int,
) -> FeatureV2WindowDataset:
    """Balance Constant/Gaussian/Empirical using scenario names.

    Baseline generator writes scenarios as:
        journal_constant
        journal_gaussian
        journal_empirical
    """

    grouped: dict[str, list[int]] = {}

    for index, sample in enumerate(
        dataset
    ):
        grouped.setdefault(
            sample.scenario,
            [],
        ).append(index)

    if len(grouped) < 3:
        raise ValueError(
            "Expected at least three attack "
            f"methods; got {sorted(grouped)}"
        )

    target = min(
        min(len(v) for v in grouped.values()),
        maximum_per_method,
    )

    if target <= 0:
        raise ValueError(
            "Attack balancing target is zero"
        )

    chosen: list[int] = []

    for method, indices in sorted(
        grouped.items()
    ):
        ranked = sorted(
            indices,
            key=lambda i: hashlib.sha256(
                (
                    f"{seed}::{method}::"
                    f"{dataset[i].session_id}::"
                    f"{dataset[i].window_id}::{i}"
                ).encode("utf-8")
            ).hexdigest(),
        )

        chosen.extend(
            ranked[:target]
        )

    return dataset.subset(
        sorted(chosen)
    )


def _fit_normalizer(
    train_normal: FeatureV2WindowDataset,
) -> FeatureNormalizerV2:
    normalizer = FeatureNormalizerV2()

    normalizer.fit(
        train_normal.sequence_array,
        train_normal.context_array,
    )

    return normalizer


def _full_features(
    dataset: FeatureV2WindowDataset,
    normalizer: FeatureNormalizerV2,
) -> np.ndarray:
    seq, ctx = normalizer.transform(
        dataset.sequence_array,
        dataset.context_array,
    )

    return np.concatenate(
        [
            seq.reshape(
                len(dataset),
                -1,
            ),
            ctx,
        ],
        axis=1,
    ).astype(
        np.float32,
        copy=False,
    )


def _context_indices(
    names: Iterable[str],
) -> np.ndarray:
    mapping = {
        name: i
        for i, name in enumerate(
            WINDOW_CONTEXT_FEATURES
        )
    }

    return np.asarray(
        [mapping[name] for name in names],
        dtype=np.int64,
    )


class SimpleTimingDetector:
    """Normal-only robust distance over seven timing context features."""

    def __init__(self) -> None:
        self.indices = _context_indices(
            SIMPLE_TIMING_CONTEXT_FEATURES
        )
        self.center: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(
        self,
        dataset: FeatureV2WindowDataset,
    ) -> "SimpleTimingDetector":
        x = dataset.context_array[
            :,
            self.indices,
        ].astype(
            np.float64,
            copy=False,
        )

        center = np.median(
            x,
            axis=0,
        )

        q1 = np.quantile(
            x,
            0.25,
            axis=0,
        )

        q3 = np.quantile(
            x,
            0.75,
            axis=0,
        )

        scale = q3 - q1
        scale[scale < 1e-9] = 1.0

        self.center = center
        self.scale = scale

        return self

    def score(
        self,
        dataset: FeatureV2WindowDataset,
    ) -> np.ndarray:
        if (
            self.center is None
            or self.scale is None
        ):
            raise RuntimeError(
                "SimpleTimingDetector not fitted"
            )

        x = dataset.context_array[
            :,
            self.indices,
        ].astype(
            np.float64,
            copy=False,
        )

        z = np.abs(
            (x - self.center)
            / self.scale
        )

        # Mean robust deviation prevents one feature
        # from completely dominating the score.
        score = np.mean(
            z,
            axis=1,
        )

        if not np.isfinite(score).all():
            raise ValueError(
                "Simple Timing produced "
                "non-finite scores"
            )

        return score.astype(
            np.float64
        )


def _fit_rf(
    *,
    train_normal: FeatureV2WindowDataset,
    train_attack: FeatureV2WindowDataset,
    normalizer: FeatureNormalizerV2,
    seed: int,
) -> RandomForestClassifier:
    x_normal = _full_features(
        train_normal,
        normalizer,
    )

    x_attack = _full_features(
        train_attack,
        normalizer,
    )

    x = np.concatenate(
        [x_normal, x_attack],
        axis=0,
    )

    y = np.concatenate([
        np.zeros(
            len(x_normal),
            dtype=np.int64,
        ),
        np.ones(
            len(x_attack),
            dtype=np.int64,
        ),
    ])

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )

    model.fit(
        x,
        y,
    )

    return model


def _rf_score(
    model: RandomForestClassifier,
    dataset: FeatureV2WindowDataset,
    normalizer: FeatureNormalizerV2,
) -> np.ndarray:
    x = _full_features(
        dataset,
        normalizer,
    )

    classes = list(
        model.classes_
    )

    attack_index = classes.index(1)

    return model.predict_proba(
        x
    )[:, attack_index].astype(
        np.float64
    )



def _fit_xgb(
    *,
    train_normal: FeatureV2WindowDataset,
    train_attack: FeatureV2WindowDataset,
    normalizer: FeatureNormalizerV2,
    seed: int,
) -> XGBClassifier:
    """Supervised XGBoost baseline.

    Uses exactly the same normal and synthetic-attack training
    windows and the same 612-dimensional representation as RF.
    Hyperparameters are fixed before evaluation.
    """

    x_normal = _full_features(
        train_normal,
        normalizer,
    )

    x_attack = _full_features(
        train_attack,
        normalizer,
    )

    x = np.concatenate(
        [x_normal, x_attack],
        axis=0,
    )

    y = np.concatenate([
        np.zeros(
            len(x_normal),
            dtype=np.int64,
        ),
        np.ones(
            len(x_attack),
            dtype=np.int64,
        ),
    ])

    scale_pos_weight = (
        len(x_normal)
        / max(len(x_attack), 1)
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1.0,
        reg_alpha=0.0,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        n_jobs=-1,
    )

    model.fit(
        x,
        y,
        verbose=False,
    )

    return model


def _xgb_score(
    model: XGBClassifier,
    dataset: FeatureV2WindowDataset,
    normalizer: FeatureNormalizerV2,
) -> np.ndarray:
    x = _full_features(
        dataset,
        normalizer,
    )

    probability = model.predict_proba(
        x
    )[:, 1]

    probability = np.asarray(
        probability,
        dtype=np.float64,
    )

    if not np.isfinite(
        probability
    ).all():
        raise ValueError(
            "XGBoost produced non-finite scores"
        )

    return probability


def _evaluate_scores(
    *,
    normal_scores: np.ndarray,
    attack_scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    normal_scores = np.asarray(
        normal_scores,
        dtype=np.float64,
    )

    attack_scores = np.asarray(
        attack_scores,
        dtype=np.float64,
    )

    fpr = float(
        np.mean(
            normal_scores > threshold
        )
    )

    detection_rate = float(
        np.mean(
            attack_scores > threshold
        )
    )

    return {
        "normal_windows":
            int(len(normal_scores)),
        "attack_windows":
            int(len(attack_scores)),
        "normal_fpr":
            fpr,
        "attack_detection_rate":
            detection_rate,
        "attack_bypass_rate":
            1.0 - detection_rate,
    }


def run_smoke(
    *,
    dataset_root: Path,
    validator_csv: Path,
    train_participants: Sequence[str],
    calibration_participants: Sequence[str],
    test_participants: Sequence[str],
    attack_train_root: Path,
    attack_eval_root: Path,
    output_dir: Path,
    seed: int,
) -> dict[str, Any]:
    _assert_role_disjoint(
        train_participants,
        calibration_participants,
        test_participants,
    )

    output_dir = output_dir.resolve()

    if output_dir.exists():
        raise FileExistsError(
            output_dir
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    train_raw = _load_normal_role(
        dataset_root=dataset_root,
        validator_csv=validator_csv,
        participants=train_participants,
    )

    calibration = _load_normal_role(
        dataset_root=dataset_root,
        validator_csv=validator_csv,
        participants=calibration_participants,
    )

    test = _load_normal_role(
        dataset_root=dataset_root,
        validator_csv=validator_csv,
        participants=test_participants,
    )

    train, balance_report = (
        _balance_normal_train(
            train_raw,
            seed=seed,
        )
    )

    attack_train_raw = (
        _load_attack_bank(
            attack_train_root
        )
    )

    attack_eval = _load_attack_bank(
        attack_eval_root
    )

    attack_train = (
        _cap_attack_by_method(
            attack_train_raw,
            maximum_per_method=3000,
            seed=seed,
        )
    )

    # Ensure independently generated attack banks.
    train_attack_sessions = {
        s.session_id
        for s in attack_train_raw
    }

    eval_attack_sessions = {
        s.session_id
        for s in attack_eval
    }

    # Candidate names may repeat across independently generated
    # banks, so source paths must differ and bank roots must differ.
    if (
        attack_train_root.resolve()
        == attack_eval_root.resolve()
    ):
        raise ValueError(
            "Training and evaluation attack "
            "banks must be different roots"
        )

    normalizer = _fit_normalizer(
        train
    )

    # --------------------------------------------------------
    # Simple Timing
    # --------------------------------------------------------

    timing = (
        SimpleTimingDetector()
        .fit(train)
    )

    timing_cal = timing.score(
        calibration
    )

    timing_threshold = (
        quantile_threshold(
            timing_cal,
            target_fpr=TARGET_FPR,
        )
    )

    timing_cal_fpr = (
        empirical_fpr(
            timing_cal,
            timing_threshold,
        )
    )

    timing_test = timing.score(test)
    timing_attack = timing.score(
        attack_eval
    )

    timing_metrics = (
        _evaluate_scores(
            normal_scores=timing_test,
            attack_scores=timing_attack,
            threshold=timing_threshold,
        )
    )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    rf = _fit_rf(
        train_normal=train,
        train_attack=attack_train,
        normalizer=normalizer,
        seed=seed,
    )

    rf_cal = _rf_score(
        rf,
        calibration,
        normalizer,
    )

    rf_threshold = (
        quantile_threshold(
            rf_cal,
            target_fpr=TARGET_FPR,
        )
    )

    rf_cal_fpr = empirical_fpr(
        rf_cal,
        rf_threshold,
    )

    rf_test = _rf_score(
        rf,
        test,
        normalizer,
    )

    rf_attack = _rf_score(
        rf,
        attack_eval,
        normalizer,
    )

    rf_metrics = _evaluate_scores(
        normal_scores=rf_test,
        attack_scores=rf_attack,
        threshold=rf_threshold,
    )

    # --------------------------------------------------------
    # XGBoost
    # --------------------------------------------------------

    xgb = _fit_xgb(
        train_normal=train,
        train_attack=attack_train,
        normalizer=normalizer,
        seed=seed,
    )

    xgb_cal = _xgb_score(
        xgb,
        calibration,
        normalizer,
    )

    xgb_threshold = quantile_threshold(
        xgb_cal,
        target_fpr=TARGET_FPR,
    )

    xgb_cal_fpr = empirical_fpr(
        xgb_cal,
        xgb_threshold,
    )

    xgb_test = _xgb_score(
        xgb,
        test,
        normalizer,
    )

    xgb_attack = _xgb_score(
        xgb,
        attack_eval,
        normalizer,
    )

    xgb_metrics = _evaluate_scores(
        normal_scores=xgb_test,
        attack_scores=xgb_attack,
        threshold=xgb_threshold,
    )

    summary = {
        "status": "PASS",
        "journal_extension_only": True,
        "frozen_v9_modified": False,

        "feature_schema_version":
            FEATURE_SCHEMA_VERSION,
        "schema_hash":
            EXPECTED_SCHEMA_SHA256,

        "participants": {
            "train":
                list(train_participants),
            "calibration":
                list(
                    calibration_participants
                ),
            "test":
                list(test_participants),
        },

        "leakage": {
            "participant_roles_disjoint":
                True,
            "normalizer_source":
                "train_normal_only",
            "simple_timing_fit_source":
                "train_normal_only",
            "rf_normal_source":
                "train_normal_only",
            "xgb_normal_source":
                "train_normal_only",
            "xgb_attack_source":
                str(
                    attack_train_root.resolve()
                ),
            "rf_attack_source":
                str(
                    attack_train_root.resolve()
                ),
            "evaluation_attack_source":
                str(
                    attack_eval_root.resolve()
                ),
            "attack_bank_roots_distinct":
                True,
            "threshold_source":
                "calibration_normal_only",
            "test_used_for_training":
                False,
            "test_used_for_threshold":
                False,
        },

        "normal_windows": {
            "train_before_balance":
                len(train_raw),
            "train_after_balance":
                len(train),
            "calibration":
                len(calibration),
            "test":
                len(test),
        },

        "attack_windows": {
            "train_before_balance":
                len(attack_train_raw),
            "train_after_balance":
                len(attack_train),
            "evaluation":
                len(attack_eval),
        },

        "normal_balance":
            balance_report,

        "simple_timing": {
            "features":
                list(
                    SIMPLE_TIMING_CONTEXT_FEATURES
                ),
            "threshold":
                timing_threshold,
            "calibration_fpr":
                timing_cal_fpr,
            "test":
                timing_metrics,
        },

        "random_forest": {
            "input_dimension":
                (
                    50
                    * len(
                        SEQUENCE_FEATURES
                    )
                    + len(
                        WINDOW_CONTEXT_FEATURES
                    )
                ),
            "hyperparameters":
                rf.get_params(),
            "threshold":
                rf_threshold,
            "calibration_fpr":
                rf_cal_fpr,
            "test":
                rf_metrics,
        },

        "xgboost": {
            "version":
                "3.2.0",
            "input_dimension":
                (
                    50
                    * len(
                        SEQUENCE_FEATURES
                    )
                    + len(
                        WINDOW_CONTEXT_FEATURES
                    )
                ),
            "hyperparameters": {
                "n_estimators": 300,
                "max_depth": 6,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 1.0,
                "reg_alpha": 0.0,
                "reg_lambda": 1.0,
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "tree_method": "hist",
                "scale_pos_weight":
                    float(
                        len(train)
                        / max(len(attack_train), 1)
                    ),
                "random_state":
                    seed,
                "n_jobs": -1,
            },
            "threshold":
                xgb_threshold,
            "calibration_fpr":
                xgb_cal_fpr,
            "test":
                xgb_metrics,
        },

        "attack_session_counts": {
            "train":
                len(
                    train_attack_sessions
                ),
            "evaluation":
                len(
                    eval_attack_sessions
                ),
        },
    }

    output_path = (
        output_dir
        / "detector_smoke_summary.json"
    )

    output_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--validator-csv",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--train-participants",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--calibration-participants",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--test-participants",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--attack-train-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--attack-eval-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    args = parser.parse_args()

    run_smoke(
        dataset_root=args.dataset_root,
        validator_csv=args.validator_csv,
        train_participants=args.train_participants,
        calibration_participants=args.calibration_participants,
        test_participants=args.test_participants,
        attack_train_root=args.attack_train_root,
        attack_eval_root=args.attack_eval_root,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
