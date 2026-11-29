from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from src.data_v2.window_dataset import FeatureV2WindowDataset
from src.coevolution_v9.bundle import load_defender_bundle

from . import detector_baselines as db


@dataclass(frozen=True)
class DecisionResult:
    decision_score: np.ndarray
    predicted_attack: np.ndarray


class DetectorAdapter:
    name: str

    def score_dataset(
        self,
        dataset: FeatureV2WindowDataset,
    ) -> DecisionResult:
        raise NotImplementedError


class ThresholdDetectorAdapter(DetectorAdapter):
    def __init__(
        self,
        *,
        name: str,
        threshold: float,
        scorer: Callable[
            [FeatureV2WindowDataset],
            np.ndarray,
        ],
    ) -> None:
        self.name = name
        self.threshold = float(threshold)
        self._scorer = scorer

    def score_dataset(
        self,
        dataset: FeatureV2WindowDataset,
    ) -> DecisionResult:
        score = np.asarray(
            self._scorer(dataset),
            dtype=np.float64,
        )

        if score.ndim != 1:
            raise ValueError(
                f"{self.name}: expected 1-D scores, "
                f"got {score.shape}"
            )

        if len(score) != len(dataset):
            raise ValueError(
                f"{self.name}: score count mismatch"
            )

        if not np.isfinite(score).all():
            raise ValueError(
                f"{self.name}: non-finite score"
            )

        predicted = (
            score > self.threshold
        ).astype(np.int64)

        return DecisionResult(
            decision_score=score,
            predicted_attack=predicted,
        )


class ReConD0Adapter(DetectorAdapter):
    def __init__(
        self,
        *,
        run_dir: Path,
        device: str,
        batch_size: int = 256,
    ) -> None:
        self.name = "recon_d0"
        self.run_dir = run_dir.resolve()
        self.device = device
        self.batch_size = int(batch_size)

        required = (
            "best_model.pt",
            "normalizer.json",
            "calibration.json",
            "split_manifest.json",
            "config.json",
        )

        for filename in required:
            path = self.run_dir / filename
            if not path.is_file():
                raise FileNotFoundError(path)

        self.bundle = load_defender_bundle(
            self.run_dir,
            map_location="cpu",
        )

        self.threshold = float(
            self.bundle._decision_threshold()
        )

    def score_dataset(
        self,
        dataset: FeatureV2WindowDataset,
    ) -> DecisionResult:
        scores = self.bundle.score_dataset(
            dataset,
            device=self.device,
            batch_size=self.batch_size,
        )

        return DecisionResult(
            decision_score=np.asarray(
                scores.decision_score,
                dtype=np.float64,
            ),
            predicted_attack=np.asarray(
                scores.predicted_attack,
                dtype=np.int64,
            ),
        )


def _fpr(
    result: DecisionResult,
) -> float:
    if len(result.predicted_attack) == 0:
        raise ValueError("Cannot compute FPR on empty set")

    return float(
        np.mean(result.predicted_attack)
    )


def build_detector_suite(
    *,
    dataset_root: Path,
    validator_csv: Path,
    train_participants: Sequence[str],
    calibration_participants: Sequence[str],
    test_participants: Sequence[str],
    attack_train_root: Path,
    recon_d0_dir: Path,
    balance_seed: int,
    rf_seed: int,
    xgb_seed: int,
    recon_device: str,
) -> tuple[
    dict[str, DetectorAdapter],
    dict[str, Any],
]:
    db._assert_role_disjoint(
        train_participants,
        calibration_participants,
        test_participants,
    )

    train_raw = db._load_normal_role(
        dataset_root=dataset_root,
        validator_csv=validator_csv,
        participants=train_participants,
    )

    calibration = db._load_normal_role(
        dataset_root=dataset_root,
        validator_csv=validator_csv,
        participants=calibration_participants,
    )

    test = db._load_normal_role(
        dataset_root=dataset_root,
        validator_csv=validator_csv,
        participants=test_participants,
    )

    train, balance_report = (
        db._balance_normal_train(
            train_raw,
            seed=balance_seed,
        )
    )

    attack_train_raw = db._load_attack_bank(
        attack_train_root
    )

    attack_train = db._cap_attack_by_method(
        attack_train_raw,
        maximum_per_method=3000,
        seed=balance_seed,
    )

    normalizer = db._fit_normalizer(train)

    # --------------------------------------------------------
    # Simple Timing
    # --------------------------------------------------------

    timing = (
        db.SimpleTimingDetector()
        .fit(train)
    )

    timing_cal_score = timing.score(
        calibration
    )

    timing_threshold = db.quantile_threshold(
        timing_cal_score,
        target_fpr=db.TARGET_FPR,
    )

    timing_adapter = ThresholdDetectorAdapter(
        name="simple_timing",
        threshold=timing_threshold,
        scorer=timing.score,
    )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    rf = db._fit_rf(
        train_normal=train,
        train_attack=attack_train,
        normalizer=normalizer,
        seed=rf_seed,
    )

    rf_cal_score = db._rf_score(
        rf,
        calibration,
        normalizer,
    )

    rf_threshold = db.quantile_threshold(
        rf_cal_score,
        target_fpr=db.TARGET_FPR,
    )

    rf_adapter = ThresholdDetectorAdapter(
        name="random_forest",
        threshold=rf_threshold,
        scorer=lambda dataset: db._rf_score(
            rf,
            dataset,
            normalizer,
        ),
    )

    # --------------------------------------------------------
    # XGBoost
    # --------------------------------------------------------

    xgb = db._fit_xgb(
        train_normal=train,
        train_attack=attack_train,
        normalizer=normalizer,
        seed=xgb_seed,
    )

    xgb_cal_score = db._xgb_score(
        xgb,
        calibration,
        normalizer,
    )

    xgb_threshold = db.quantile_threshold(
        xgb_cal_score,
        target_fpr=db.TARGET_FPR,
    )

    xgb_adapter = ThresholdDetectorAdapter(
        name="xgboost",
        threshold=xgb_threshold,
        scorer=lambda dataset: db._xgb_score(
            xgb,
            dataset,
            normalizer,
        ),
    )

    # --------------------------------------------------------
    # Frozen ReCon D0
    # --------------------------------------------------------

    recon_adapter = ReConD0Adapter(
        run_dir=recon_d0_dir,
        device=recon_device,
    )

    adapters: dict[str, DetectorAdapter] = {
        "simple_timing": timing_adapter,
        "random_forest": rf_adapter,
        "xgboost": xgb_adapter,
        "recon_d0": recon_adapter,
    }

    metadata: dict[str, Any] = {
        "participants": {
            "train": list(train_participants),
            "calibration":
                list(calibration_participants),
            "test": list(test_participants),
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
        "attack_training_windows": {
            "before_balance":
                len(attack_train_raw),
            "after_balance":
                len(attack_train),
        },
        "normal_balance":
            balance_report,
        "seeds": {
            "balance":
                int(balance_seed),
            "random_forest":
                int(rf_seed),
            "xgboost":
                int(xgb_seed),
        },
        "detectors": {},
    }

    calibration_results = {
        name:
            adapter.score_dataset(
                calibration
            )
        for name, adapter in adapters.items()
    }

    test_results = {
        name:
            adapter.score_dataset(test)
        for name, adapter in adapters.items()
    }

    for name, adapter in adapters.items():
        threshold = getattr(
            adapter,
            "threshold",
            None,
        )

        metadata["detectors"][name] = {
            "threshold":
                (
                    float(threshold)
                    if threshold is not None
                    else None
                ),
            "calibration_fpr":
                _fpr(
                    calibration_results[name]
                ),
            "test_normal_fpr":
                _fpr(
                    test_results[name]
                ),
            "calibration_windows":
                len(calibration),
            "test_normal_windows":
                len(test),
        }

    metadata["leakage_contract"] = {
        "normalizer_source":
            "train_normal_only",
        "simple_timing_fit_source":
            "train_normal_only",
        "rf_normal_source":
            "train_normal_only",
        "xgb_normal_source":
            "train_normal_only",
        "rf_xgb_attack_source":
            str(attack_train_root.resolve()),
        "threshold_source":
            "calibration_normal_only",
        "test_used_for_training":
            False,
        "test_used_for_threshold":
            False,
    }

    return adapters, metadata


def score_attack_root(
    *,
    adapter: DetectorAdapter,
    attack_root: Path,
) -> dict[str, Any]:
    dataset = db._load_attack_bank(
        attack_root
    )

    result = adapter.score_dataset(
        dataset
    )

    if len(dataset) == 0:
        raise ValueError(
            f"Empty attack dataset: {attack_root}"
        )

    detection_rate = float(
        np.mean(result.predicted_attack)
    )

    sessions = {
        sample.session_id
        for sample in dataset
    }

    return {
        "attack_root":
            str(attack_root.resolve()),
        "attack_windows":
            len(dataset),
        "attack_sessions":
            len(sessions),
        "attack_detection_rate":
            detection_rate,
        "attack_bypass_rate":
            1.0 - detection_rate,
        "mean_decision_score":
            float(
                np.mean(
                    result.decision_score
                )
            ),
        "minimum_decision_score":
            float(
                np.min(
                    result.decision_score
                )
            ),
        "maximum_decision_score":
            float(
                np.max(
                    result.decision_score
                )
            ),
    }
