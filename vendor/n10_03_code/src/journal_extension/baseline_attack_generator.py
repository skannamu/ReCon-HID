"""Non-adaptive attack baselines for the ReCon-HID journal extension.

Baselines
---------
constant:
    Fixed 18 ms press interval and 6 ms hold time.

gaussian:
    Chooses one Train participant x scenario stratum, then samples
    timing and behavioral rates from that stratum's Train-only
    Gaussian profile.

empirical:
    Chooses one Train participant x scenario stratum, then samples
    aligned real state-level transitions from that Train-only
    empirical pool.

All attacks:
- operate in raw keyboard-event space;
- never mutate learned model features directly;
- never query a defender;
- pass through the same FeatureExtractorV2 and WindowBuilder as ReCon-HID;
- are isolated from the frozen Stable-v9 protocol.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.features.extractor import FeatureExtractorV2
from src.features.models import RawKeyEvent
from src.features.schema import (
    EXPECTED_SCHEMA_SHA256,
    FEATURE_SCHEMA_VERSION,
)
from src.features.validators import (
    validate_raw_events,
    validate_states,
    validate_windows,
)
from src.features.window_builder import (
    WindowBuilder,
    write_windows_csv,
)


GENERATOR_VERSION = "journal_extension_baseline_generator_v1"

SUPPORTED_METHODS = (
    "constant",
    "gaussian",
    "empirical",
)

KEY_ALPHABET = (
    list(range(65, 91))
    + list(range(48, 58))
    + [32, 13]
)

CONSTANT_INTERVAL_MS = 18.0
CONSTANT_HOLD_MS = 6.0
ACTIVE_MAX_MS = 500.0


@dataclass(frozen=True)
class TransitionSample:
    interval_ms: float
    hold_ms: float
    correction: int = 0
    shortcut: int = 0
    repeat: int = 0
    overlap: int = 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _load_profile(path: Path) -> dict[str, Any]:
    path = path.resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        profile = json.load(handle)

    required = {
        "profile_version",
        "source",
        "strata",
        "gaussian_by_stratum",
        "empirical_pool",
    }

    missing = required - set(profile)

    if missing:
        raise ValueError(
            f"Normal profile missing fields: {sorted(missing)}"
        )

    if not profile["source"].get("opened_participants"):
        raise ValueError(
            "Normal profile contains no Train participants"
        )

    return profile


def _resolve_empirical_pool(
    profile_path: Path,
    profile: dict[str, Any],
) -> Path:
    pool = Path(profile["empirical_pool"]["path"])

    if not pool.is_absolute():
        pool = profile_path.parent / pool

    pool = pool.resolve()

    if not pool.is_file():
        raise FileNotFoundError(pool)

    expected_hash = profile["empirical_pool"].get("sha256")

    if expected_hash and _sha256(pool) != expected_hash:
        raise ValueError(
            "Empirical pool hash does not match normal profile"
        )

    return pool


def _make_event(
    *,
    session_id: str,
    timestamp_ns: int,
    vkey: int,
    action: str,
) -> RawKeyEvent:
    return RawKeyEvent(
        session_id=session_id,
        raw_event_index=-1,
        timestamp_ns=int(timestamp_ns),
        device_id_session_local="journal_baseline_kbd_001",
        make_code=int(vkey),
        extended_flag=0,
        vkey=int(vkey),
        message=0,
        action=action,
    )


def _sample_clipped_normal(
    rng: np.random.Generator,
    *,
    mean: float,
    std: float,
    minimum: float,
    maximum: float | None = None,
) -> float:
    """Draw once from a Gaussian and enforce physical bounds.

    This intentionally uses clipping rather than repeated rejection.
    Repeated positive-only rejection changes the realized mean
    substantially when the fitted standard deviation is large.
    """

    mean = float(mean)
    std = max(0.0, float(std))

    if std == 0.0:
        value = mean
    else:
        value = float(
            rng.normal(mean, std)
        )

    value = max(
        float(minimum),
        value,
    )

    if maximum is not None:
        value = min(
            value,
            np.nextafter(
                float(maximum),
                float("-inf"),
            ),
        )

    return float(value)



def _gaussian_sample(
    *,
    profile: dict[str, Any],
    stratum: str,
    rng: np.random.Generator,
) -> TransitionSample:
    stats = profile["gaussian_by_stratum"][stratum]

    pause = (
        rng.random()
        < float(stats["pause_probability"])
    )

    if pause:
        pause_stats = stats["pause_interval_ms"]

        interval_ms = _sample_clipped_normal(
            rng,
            mean=pause_stats["mean"],
            std=pause_stats["std"],
            minimum=ACTIVE_MAX_MS,
            maximum=None,
        )
    else:
        active_stats = stats[
            "active_press_interval_ms"
        ]

        interval_ms = _sample_clipped_normal(
            rng,
            mean=active_stats["mean"],
            std=active_stats["std"],
            minimum=4.0,
            maximum=ACTIVE_MAX_MS,
        )

    hold_stats = stats["hold_ms"]

    hold_ms = _sample_clipped_normal(
        rng,
        mean=hold_stats["mean"],
        std=hold_stats["std"],
        minimum=2.0,
        maximum=None,
    )

    correction = int(
        rng.random()
        < float(stats["correction_probability"])
    )

    shortcut = int(
        not correction
        and rng.random()
        < float(stats["shortcut_probability"])
    )

    repeat = int(
        not shortcut
        and rng.random()
        < float(stats["repeat_probability"])
    )

    # The fitted overlap_probability is state-level:
    # a state is positive if it overlaps either its predecessor
    # or its successor. Generation, however, controls only the
    # forward relation to the next logical key.
    state_overlap_probability = float(
        np.clip(
            stats["overlap_probability"],
            0.0,
            1.0,
        )
    )

    forward_overlap_probability = (
        1.0
        - np.sqrt(
            max(
                0.0,
                1.0 - state_overlap_probability,
            )
        )
    )

    active_probability = max(
        1e-9,
        1.0 - float(stats["pause_probability"]),
    )

    forward_overlap_given_active = min(
        1.0,
        forward_overlap_probability
        / active_probability,
    )

    overlap = int(
        not shortcut
        and not pause
        and rng.random()
        < forward_overlap_given_active
    )

    return TransitionSample(
        interval_ms=interval_ms,
        hold_ms=hold_ms,
        correction=correction,
        shortcut=shortcut,
        repeat=repeat,
        overlap=overlap,
    )


def _constant_sample() -> TransitionSample:
    return TransitionSample(
        interval_ms=CONSTANT_INTERVAL_MS,
        hold_ms=CONSTANT_HOLD_MS,
        correction=0,
        shortcut=0,
        repeat=0,
        overlap=0,
    )


def _load_empirical(
    *,
    profile: dict[str, Any],
    pool_path: Path,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    raw = np.load(
        pool_path,
        allow_pickle=False,
    )

    required = {
        "press_interval_ms",
        "hold_ms",
        "correction_flag",
        "shortcut_flag",
        "repeat_flag",
        "overlap_flag",
        "stratum_index",
    }

    missing = required - set(raw.files)

    if missing:
        raise ValueError(
            f"Empirical pool missing arrays: "
            f"{sorted(missing)}"
        )

    arrays = {
        name: np.asarray(raw[name])
        for name in required
    }

    lengths = {
        len(value)
        for value in arrays.values()
    }

    if len(lengths) != 1:
        raise ValueError(
            "Empirical pool arrays have inconsistent lengths"
        )

    stratum_name_by_index = {
        int(entry["index"]): str(entry["name"])
        for entry in profile["strata"]
    }

    indices_by_stratum: dict[str, np.ndarray] = {}

    stratum_index = arrays["stratum_index"]

    for index, name in sorted(
        stratum_name_by_index.items()
    ):
        indices = np.flatnonzero(
            stratum_index == index
        )

        if len(indices) == 0:
            raise ValueError(
                f"Empirical stratum has zero transitions: "
                f"{name}"
            )

        indices_by_stratum[name] = indices

    return arrays, indices_by_stratum


def _empirical_sample(
    *,
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    rng: np.random.Generator,
) -> TransitionSample:
    index = int(
        rng.choice(indices)
    )

    interval_ms = max(
        4.0,
        float(
            arrays["press_interval_ms"][index]
        ),
    )

    hold_ms = max(
        2.0,
        float(
            arrays["hold_ms"][index]
        ),
    )

    correction = int(
        arrays["correction_flag"][index] > 0
    )

    shortcut = int(
        not correction
        and arrays["shortcut_flag"][index] > 0
    )

    repeat = int(
        not shortcut
        and arrays["repeat_flag"][index] > 0
    )

    overlap = int(
        not shortcut
        and arrays["overlap_flag"][index] > 0
    )

    return TransitionSample(
        interval_ms=interval_ms,
        hold_ms=hold_ms,
        correction=correction,
        shortcut=shortcut,
        repeat=repeat,
        overlap=overlap,
    )


def _choose_vkey(
    *,
    rng: np.random.Generator,
    correction: bool,
    active_until_ns: dict[int, int],
    cursor_ns: int,
    recent_keys: list[int],
) -> int:
    if (
        correction
        and active_until_ns.get(8, 0)
        <= cursor_ns
    ):
        return 8

    choices = [
        key
        for key in KEY_ALPHABET
        if key not in recent_keys[-4:]
        and active_until_ns.get(key, 0)
        <= cursor_ns
    ]

    if not choices:
        choices = [
            key
            for key in KEY_ALPHABET
            if active_until_ns.get(key, 0)
            <= cursor_ns
        ]

    if not choices:
        raise RuntimeError(
            "No inactive generic key is available at the "
            "current cursor timestamp; refusing to emit a "
            "duplicate key-down event"
        )

    return int(
        rng.choice(choices)
    )


def _generate_events(
    *,
    method: str,
    session_id: str,
    logical_keystrokes: int,
    seed: int,
    profile: dict[str, Any],
    stratum: str | None,
    empirical_arrays: dict[str, np.ndarray] | None,
    empirical_indices: dict[str, np.ndarray] | None,
) -> tuple[RawKeyEvent, ...]:
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported method={method}"
        )

    if logical_keystrokes < 52:
        raise ValueError(
            "At least 52 logical keystrokes are required "
            "to reliably produce 50-key windows"
        )

    rng = np.random.default_rng(seed)

    events: list[RawKeyEvent] = []
    cursor_ns = 1_000_000_000

    active_until_ns: dict[int, int] = {}
    recent_keys: list[int] = []

    for _ in range(logical_keystrokes):
        if method == "constant":
            sample = _constant_sample()

        elif method == "gaussian":
            if stratum is None:
                raise ValueError(
                    "Gaussian baseline requires a stratum"
                )

            sample = _gaussian_sample(
                profile=profile,
                stratum=stratum,
                rng=rng,
            )

        else:
            if (
                stratum is None
                or empirical_arrays is None
                or empirical_indices is None
            ):
                raise ValueError(
                    "Empirical baseline is not initialized"
                )

            sample = _empirical_sample(
                arrays=empirical_arrays,
                indices=empirical_indices[stratum],
                rng=rng,
            )

        interval_ms = max(
            4.0,
            float(sample.interval_ms),
        )

        hold_ms = max(
            2.0,
            float(sample.hold_ms),
        )

        # Shortcut chords must finish before the next logical
        # action so Ctrl does not leak into later keystrokes.
        if sample.shortcut:
            hold_ms = min(
                hold_ms,
                max(
                    2.0,
                    interval_ms - 2.0,
                ),
            )

        elif method == "gaussian":
            # Gaussian overlap is a controlled forward relation.
            # It is never forced across a pause.
            if sample.overlap:
                hold_ms = max(
                    hold_ms,
                    interval_ms * 1.05,
                )
            elif hold_ms >= interval_ms:
                hold_ms = max(
                    2.0,
                    interval_ms * 0.95,
                )

        # Empirical requires no overlap rewrite:
        # its hold_i and next press interval were sampled as an
        # aligned real transition from Train-normal data.

        active_until_ns = {
            key: release_ns
            for key, release_ns
            in active_until_ns.items()
            if release_ns > cursor_ns
        }

        vkey = _choose_vkey(
            rng=rng,
            correction=bool(sample.correction),
            active_until_ns=active_until_ns,
            cursor_ns=cursor_ns,
            recent_keys=recent_keys,
        )

        press_ns = int(cursor_ns)
        hold_ns = max(
            2_000_000,
            int(hold_ms * 1_000_000),
        )

        target_up = (
            press_ns
            + hold_ns
        )

        if (
            sample.shortcut
            and vkey not in {8, 13, 32}
        ):
            ctrl_vkey = 162

            modifier_down = max(
                0,
                press_ns - 1_000_000,
            )

            # By construction hold_ms <= interval_ms - 2,
            # so this finishes before the next logical press.
            modifier_up = (
                target_up
                + 1_000_000
            )

            events.extend([
                _make_event(
                    session_id=session_id,
                    timestamp_ns=modifier_down,
                    vkey=ctrl_vkey,
                    action="down",
                ),
                _make_event(
                    session_id=session_id,
                    timestamp_ns=press_ns,
                    vkey=vkey,
                    action="down",
                ),
                _make_event(
                    session_id=session_id,
                    timestamp_ns=target_up,
                    vkey=vkey,
                    action="up",
                ),
                _make_event(
                    session_id=session_id,
                    timestamp_ns=modifier_up,
                    vkey=ctrl_vkey,
                    action="up",
                ),
            ])

            active_until_ns[vkey] = target_up
            active_until_ns[ctrl_vkey] = modifier_up

        else:
            events.append(
                _make_event(
                    session_id=session_id,
                    timestamp_ns=press_ns,
                    vkey=vkey,
                    action="down",
                )
            )

            if sample.repeat:
                repeat_time = (
                    press_ns
                    + max(
                        1_000_000,
                        hold_ns // 2,
                    )
                )

                if repeat_time < target_up:
                    events.append(
                        _make_event(
                            session_id=session_id,
                            timestamp_ns=repeat_time,
                            vkey=vkey,
                            action="down",
                        )
                    )

            events.append(
                _make_event(
                    session_id=session_id,
                    timestamp_ns=target_up,
                    vkey=vkey,
                    action="up",
                )
            )

            active_until_ns[vkey] = target_up

        recent_keys.append(vkey)

        cursor_ns += int(
            interval_ms * 1_000_000
        )

    ordered = sorted(
        events,
        key=lambda event: (
            event.timestamp_ns,
            0 if event.action == "up" else 1,
            event.vkey,
        ),
    )

    return tuple(
        replace(
            event,
            raw_event_index=index,
        )
        for index, event
        in enumerate(ordered)
    )


def _write_raw_csv(
    events: Iterable[RawKeyEvent],
    path: Path,
) -> Path:
    fieldnames = list(
        RawKeyEvent.__dataclass_fields__
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for event in events:
            writer.writerow(
                asdict(event)
            )

    return path


def _write_state_csv(
    states: Iterable[Any],
    path: Path,
) -> Path:
    rows = []

    for state in states:
        row = state.to_dict()
        row["quality_flags"] = json.dumps(
            row.get(
                "quality_flags",
                [],
            )
        )
        rows.append(row)

    if not rows:
        raise ValueError(
            "Cannot write zero attack states"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    return path


def _balanced_strata(
    *,
    strata: list[str],
    count: int,
    seed: int,
) -> list[str]:
    if not strata:
        raise ValueError(
            "No Train strata are available"
        )

    rng = np.random.default_rng(seed)

    order = list(strata)
    rng.shuffle(order)

    return [
        order[index % len(order)]
        for index in range(count)
    ]


def _generate_candidate(
    *,
    output_root: Path,
    method: str,
    candidate_index: int,
    logical_keystrokes: int,
    seed: int,
    profile_path: Path,
    profile: dict[str, Any],
    stratum: str | None,
    empirical_arrays: dict[str, np.ndarray] | None,
    empirical_indices: dict[str, np.ndarray] | None,
) -> dict[str, Any]:
    candidate_id = (
        f"{method}_c{candidate_index:04d}"
    )

    session_dir = (
        output_root
        / method
        / "candidate_pool"
        / candidate_id
    )

    raw_path = (
        session_dir
        / "raw"
        / "raw.csv"
    )

    state_path = (
        session_dir
        / "state"
        / "state.csv"
    )

    window_path = (
        session_dir
        / "window"
        / "window.csv"
    )

    events = _generate_events(
        method=method,
        session_id=candidate_id,
        logical_keystrokes=logical_keystrokes,
        seed=seed,
        profile=profile,
        stratum=stratum,
        empirical_arrays=empirical_arrays,
        empirical_indices=empirical_indices,
    )

    extractor = FeatureExtractorV2()

    result = extractor.extract_states(
        events,
        participant_id="attack_synthetic",
        scenario=f"journal_{method}",
        input_source=(
            "raw_synthetic_hid_"
            "journal_baseline"
        ),
        label="attack",
    )

    windows = WindowBuilder().build(
        result.states
    )

    raw_report = validate_raw_events(
        events
    )

    state_report = validate_states(
        result.states
    )

    window_report = validate_windows(
        windows
    )

    if not raw_report.ok:
        raise ValueError(
            f"{candidate_id}: raw validation failed: "
            f"{raw_report.issues}"
        )

    if not state_report.ok:
        raise ValueError(
            f"{candidate_id}: state validation failed: "
            f"{state_report.issues}"
        )

    if not window_report.ok:
        raise ValueError(
            f"{candidate_id}: window validation failed: "
            f"{window_report.issues}"
        )

    if not windows:
        raise ValueError(
            f"{candidate_id}: generated zero model windows"
        )

    _write_raw_csv(
        events,
        raw_path,
    )

    _write_state_csv(
        result.states,
        state_path,
    )

    write_windows_csv(
        windows,
        window_path,
    )

    metadata = {
        "generator_version": GENERATOR_VERSION,
        "candidate_id": candidate_id,
        "method": method,
        "defender_feedback_used": False,
        "adaptive_search_used": False,
        "generation_level": "raw_event",
        "feature_direct_mutation": False,
        "feature_schema_version": (
            FEATURE_SCHEMA_VERSION
        ),
        "schema_hash": (
            EXPECTED_SCHEMA_SHA256
        ),
        "seed": int(seed),
        "logical_keystrokes": (
            int(logical_keystrokes)
        ),
        "train_stratum": stratum,
        "normal_profile_path": (
            str(profile_path)
            if method != "constant"
            else None
        ),
        "normal_profile_sha256": (
            _sha256(profile_path)
            if method != "constant"
            else None
        ),
        "raw_event_count": len(events),
        "state_count": len(
            result.states
        ),
        "window_count": len(
            windows
        ),
        "quality_event_count": len(
            result.quality_events
        ),
        "raw_validation_ok": (
            bool(raw_report.ok)
        ),
        "state_validation_ok": (
            bool(state_report.ok)
        ),
        "window_validation_ok": (
            bool(window_report.ok)
        ),
        "raw_path": str(raw_path),
        "state_path": str(state_path),
        "window_path": str(window_path),
    }

    metadata_path = (
        session_dir
        / "metadata.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    metadata["raw_sha256"] = (
        _sha256(raw_path)
    )
    metadata["state_sha256"] = (
        _sha256(state_path)
    )
    metadata["window_sha256"] = (
        _sha256(window_path)
    )
    metadata["metadata_path"] = (
        str(metadata_path)
    )

    return metadata


def generate_baselines(
    *,
    profile_path: Path,
    output_dir: Path,
    methods: tuple[str, ...],
    candidates_per_method: int,
    logical_keystrokes: int,
    seed: int,
) -> dict[str, Any]:
    profile_path = profile_path.resolve()
    output_dir = output_dir.resolve()

    unknown = set(methods) - set(
        SUPPORTED_METHODS
    )

    if unknown:
        raise ValueError(
            f"Unknown methods: {sorted(unknown)}"
        )

    if len(set(methods)) != len(methods):
        raise ValueError(
            "Duplicate methods requested"
        )

    if candidates_per_method <= 0:
        raise ValueError(
            "candidates_per_method must be positive"
        )

    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists: {output_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    profile = _load_profile(
        profile_path
    )

    strata = sorted(
        profile["gaussian_by_stratum"]
    )

    pool_path = _resolve_empirical_pool(
        profile_path,
        profile,
    )

    empirical_arrays, empirical_indices = (
        _load_empirical(
            profile=profile,
            pool_path=pool_path,
        )
    )

    rows: list[dict[str, Any]] = []

    for method_index, method in enumerate(
        methods
    ):
        if method in {
            "gaussian",
            "empirical",
        }:
            assignments = _balanced_strata(
                strata=strata,
                count=candidates_per_method,
                seed=(
                    seed
                    + method_index * 100_003
                ),
            )
        else:
            assignments = [
                None
                for _ in range(
                    candidates_per_method
                )
            ]

        for candidate_index in range(
            candidates_per_method
        ):
            candidate_seed = (
                seed
                + method_index * 1_000_003
                + candidate_index * 10_007
            )

            row = _generate_candidate(
                output_root=output_dir,
                method=method,
                candidate_index=candidate_index,
                logical_keystrokes=(
                    logical_keystrokes
                ),
                seed=candidate_seed,
                profile_path=profile_path,
                profile=profile,
                stratum=assignments[
                    candidate_index
                ],
                empirical_arrays=(
                    empirical_arrays
                ),
                empirical_indices=(
                    empirical_indices
                ),
            )

            rows.append(row)

    manifest_path = (
        output_dir
        / "baseline_manifest.jsonl"
    )

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {
        "status": "PASS",
        "generator_version": (
            GENERATOR_VERSION
        ),
        "journal_extension_only": True,
        "frozen_v9_modified": False,
        "defender_feedback_used": False,
        "profile_path": str(
            profile_path
        ),
        "profile_sha256": _sha256(
            profile_path
        ),
        "empirical_pool_path": str(
            pool_path
        ),
        "empirical_pool_sha256": (
            _sha256(pool_path)
        ),
        "methods": list(methods),
        "candidates_per_method": (
            candidates_per_method
        ),
        "logical_keystrokes": (
            logical_keystrokes
        ),
        "seed": seed,
        "candidate_count": len(rows),
        "all_raw_valid": all(
            row["raw_validation_ok"]
            for row in rows
        ),
        "all_state_valid": all(
            row["state_validation_ok"]
            for row in rows
        ),
        "all_window_valid": all(
            row["window_validation_ok"]
            for row in rows
        ),
        "candidate_counts": {
            method: sum(
                row["method"] == method
                for row in rows
            )
            for method in methods
        },
        "manifest_path": str(
            manifest_path
        ),
    }

    summary_path = (
        output_dir
        / "summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--profile",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--methods",
        nargs="+",
        choices=SUPPORTED_METHODS,
        default=list(
            SUPPORTED_METHODS
        ),
    )

    parser.add_argument(
        "--candidates-per-method",
        type=int,
        default=24,
    )

    parser.add_argument(
        "--keystrokes",
        type=int,
        default=84,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260901,
    )

    args = parser.parse_args()

    generate_baselines(
        profile_path=args.profile,
        output_dir=args.output_dir,
        methods=tuple(args.methods),
        candidates_per_method=(
            args.candidates_per_method
        ),
        logical_keystrokes=(
            args.keystrokes
        ),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
