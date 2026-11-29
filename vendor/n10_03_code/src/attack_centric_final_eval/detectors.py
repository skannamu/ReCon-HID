from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from src.coevolution_v9.bundle import load_defender_bundle
from src.data_v2.window_dataset import FeatureV2WindowDataset
from src.journal_extension import detector_baselines as db


EXPECTED_STATIC_SCENARIOS = {
    "journal_constant",
    "journal_gaussian",
    "journal_empirical",
}


@dataclass(frozen=True)
class DecisionResult:
    decision_score: np.ndarray
    predicted_attack: np.ndarray


class DetectorAdapter:
    name: str
    threshold: float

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
        self.name = str(name)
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
                f"{self.name}: score must be 1-D, "
                f"got shape={score.shape}"
            )

        if len(score) != len(dataset):
            raise ValueError(
                f"{self.name}: score count mismatch "
                f"{len(score)} != {len(dataset)}"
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


class ReConFrozenAdapter(DetectorAdapter):
    def __init__(
        self,
        *,
        name: str,
        run_dir: Path,
        device: str,
        batch_size: int = 256,
    ) -> None:
        self.name = str(name)
        self.run_dir = run_dir.resolve()
        self.device = str(device)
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
        result = self.bundle.score_dataset(
            dataset,
            device=self.device,
            batch_size=self.batch_size,
        )

        score = np.asarray(
            result.decision_score,
            dtype=np.float64,
        )

        predicted = np.asarray(
            result.predicted_attack,
            dtype=np.int64,
        )

        if len(score) != len(dataset):
            raise ValueError(
                f"{self.name}: score count mismatch"
            )

        if not np.isfinite(score).all():
            raise ValueError(
                f"{self.name}: non-finite score"
            )

        return DecisionResult(
            decision_score=score,
            predicted_attack=predicted,
        )


@dataclass
class BuiltSuite:
    adapters: dict[str, DetectorAdapter]
    calibration: FeatureV2WindowDataset
    test: FeatureV2WindowDataset
    metadata: dict[str, Any]


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def _assert_recon_roles(
    *,
    run_dir: Path,
    train_participants: Sequence[str],
    calibration_participants: Sequence[str],
    test_participants: Sequence[str],
) -> None:
    manifest = _read_json(
        run_dir / "split_manifest.json"
    )

    expected = {
        "train_groups":
            sorted(str(x) for x in train_participants),
        "calibration_groups":
            sorted(str(x) for x in calibration_participants),
        "test_groups":
            sorted(str(x) for x in test_participants),
    }

    for key, value in expected.items():
        actual = sorted(
            str(x)
            for x in manifest.get(key, [])
        )

        if actual != value:
            raise ValueError(
                f"{run_dir}: {key} mismatch: "
                f"expected={value}, actual={actual}"
            )


def _fit_isolation_forest(
    *,
    train_normal: FeatureV2WindowDataset,
    normalizer,
    seed: int,
    params: dict[str, Any],
) -> IsolationForest:
    x = db._full_features(
        train_normal,
        normalizer,
    )

    if x.shape[1] != 612:
        raise ValueError(
            f"Isolation Forest expected 612 features, "
            f"got {x.shape}"
        )

    model = IsolationForest(
        n_estimators=int(params["n_estimators"]),
        max_samples=params["max_samples"],
        contamination=params["contamination"],
        max_features=float(params["max_features"]),
        bootstrap=bool(params["bootstrap"]),
        random_state=int(seed),
        n_jobs=-1,
    )

    model.fit(x)
    return model


def _isolation_forest_score(
    model: IsolationForest,
    dataset: FeatureV2WindowDataset,
    normalizer,
) -> np.ndarray:
    x = db._full_features(
        dataset,
        normalizer,
    )

    # sklearn score_samples: higher = more normal.
    # ReCon common contract: higher = more attack-like.
    score = -model.score_samples(x)

    score = np.asarray(
        score,
        dtype=np.float64,
    )

    if not np.isfinite(score).all():
        raise ValueError(
            "Isolation Forest produced non-finite scores"
        )

    return score


def _fit_one_class_svm(
    *,
    train_normal: FeatureV2WindowDataset,
    normalizer,
    params: dict[str, Any],
) -> OneClassSVM:
    x = db._full_features(
        train_normal,
        normalizer,
    )

    if x.shape[1] != 612:
        raise ValueError(
            f"One-Class SVM expected 612 features, "
            f"got {x.shape}"
        )

    model = OneClassSVM(
        kernel=str(params["kernel"]),
        gamma=params["gamma"],
        nu=float(params["nu"]),
        tol=float(params["tol"]),
        shrinking=bool(params["shrinking"]),
    )

    model.fit(x)
    return model


def _one_class_svm_score(
    model: OneClassSVM,
    dataset: FeatureV2WindowDataset,
    normalizer,
) -> np.ndarray:
    x = db._full_features(
        dataset,
        normalizer,
    )

    # sklearn score_samples: higher = more normal.
    # Negate so all detectors share higher=more attack-like.
    score = -model.score_samples(x)

    score = np.asarray(
        score,
        dtype=np.float64,
    )

    if not np.isfinite(score).all():
        raise ValueError(
            "One-Class SVM produced non-finite scores"
        )

    return score


def _fpr(
    result: DecisionResult,
) -> float:
    if len(result.predicted_attack) == 0:
        raise ValueError(
            "Cannot compute FPR on an empty dataset"
        )

    return float(
        np.mean(result.predicted_attack)
    )


def build_attack_centric_suite(
    *,
    dataset_root: Path,
    validator_csv: Path,
    train_participants: Sequence[str],
    calibration_participants: Sequence[str],
    test_participants: Sequence[str],
    attack_train_root: Path,
    recon_d0_dir: Path,
    recon_dfinal_dir: Path,
    balance_seed: int,
    rf_seed: int,
    xgb_seed: int,
    if_seed: int,
    isolation_forest_params: dict[str, Any],
    one_class_svm_params: dict[str, Any],
    recon_device: str,
) -> BuiltSuite:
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

    scenarios = {
        str(sample.scenario)
        for sample in attack_train_raw
    }

    if scenarios != EXPECTED_STATIC_SCENARIOS:
        raise ValueError(
            "RF/XGB training attack bank must contain "
            "exactly Constant/Gaussian/Empirical scenarios: "
            f"expected={sorted(EXPECTED_STATIC_SCENARIOS)}, "
            f"actual={sorted(scenarios)}"
        )

    attack_train = db._cap_attack_by_method(
        attack_train_raw,
        maximum_per_method=3000,
        seed=balance_seed,
    )

    normalizer = db._fit_normalizer(
        train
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

    rf_cal = db._rf_score(
        rf,
        calibration,
        normalizer,
    )

    rf_threshold = db.quantile_threshold(
        rf_cal,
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

    xgb_cal = db._xgb_score(
        xgb,
        calibration,
        normalizer,
    )

    xgb_threshold = db.quantile_threshold(
        xgb_cal,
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
    # Isolation Forest
    # --------------------------------------------------------

    isolation_forest = _fit_isolation_forest(
        train_normal=train,
        normalizer=normalizer,
        seed=if_seed,
        params=isolation_forest_params,
    )

    if_cal = _isolation_forest_score(
        isolation_forest,
        calibration,
        normalizer,
    )

    if_threshold = db.quantile_threshold(
        if_cal,
        target_fpr=db.TARGET_FPR,
    )

    if_adapter = ThresholdDetectorAdapter(
        name="isolation_forest",
        threshold=if_threshold,
        scorer=lambda dataset:
            _isolation_forest_score(
                isolation_forest,
                dataset,
                normalizer,
            ),
    )

    # --------------------------------------------------------
    # One-Class SVM
    # --------------------------------------------------------

    one_class_svm = _fit_one_class_svm(
        train_normal=train,
        normalizer=normalizer,
        params=one_class_svm_params,
    )

    oc_cal = _one_class_svm_score(
        one_class_svm,
        calibration,
        normalizer,
    )

    oc_threshold = db.quantile_threshold(
        oc_cal,
        target_fpr=db.TARGET_FPR,
    )

    oc_adapter = ThresholdDetectorAdapter(
        name="one_class_svm",
        threshold=oc_threshold,
        scorer=lambda dataset:
            _one_class_svm_score(
                one_class_svm,
                dataset,
                normalizer,
            ),
    )

    # --------------------------------------------------------
    # ReCon references
    # --------------------------------------------------------

    _assert_recon_roles(
        run_dir=recon_d0_dir,
        train_participants=train_participants,
        calibration_participants=calibration_participants,
        test_participants=test_participants,
    )

    _assert_recon_roles(
        run_dir=recon_dfinal_dir,
        train_participants=train_participants,
        calibration_participants=calibration_participants,
        test_participants=test_participants,
    )

    d0_adapter = ReConFrozenAdapter(
        name="recon_d0",
        run_dir=recon_d0_dir,
        device=recon_device,
    )

    dfinal_adapter = ReConFrozenAdapter(
        name="recon_d_final",
        run_dir=recon_dfinal_dir,
        device=recon_device,
    )

    adapters: dict[str, DetectorAdapter] = {
        "random_forest": rf_adapter,
        "xgboost": xgb_adapter,
        "isolation_forest": if_adapter,
        "one_class_svm": oc_adapter,
        "recon_d0": d0_adapter,
        "recon_d_final": dfinal_adapter,
    }

    calibration_results = {
        name: adapter.score_dataset(calibration)
        for name, adapter in adapters.items()
    }

    test_results = {
        name: adapter.score_dataset(test)
        for name, adapter in adapters.items()
    }

    detector_metadata: dict[str, Any] = {}

    for name, adapter in adapters.items():
        detector_metadata[name] = {
            "threshold":
                float(adapter.threshold),
            "calibration_fpr":
                _fpr(calibration_results[name]),
            "test_normal_window_fpr":
                _fpr(test_results[name]),
        }

    metadata = {
        "participants": {
            "train":
                list(train_participants),
            "calibration":
                list(calibration_participants),
            "test":
                list(test_participants),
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
            "scenarios":
                sorted(scenarios),
        },
        "normal_balance":
            balance_report,
        "detectors":
            detector_metadata,
        "leakage_contract": {
            "normalizer_source":
                "train_normal_only",
            "rf_xgb_attack_source":
                str(
                    attack_train_root.resolve()
                ),
            "isolation_forest_fit_source":
                "train_normal_only",
            "one_class_svm_fit_source":
                "train_normal_only",
            "threshold_source":
                "calibration_normal_only",
            "test_used_for_training":
                False,
            "test_used_for_threshold":
                False,
            "A_final_used_for_training":
                False,
            "A_final_used_for_threshold":
                False,
        },
    }

    return BuiltSuite(
        adapters=adapters,
        calibration=calibration,
        test=test,
        metadata=metadata,
    )
