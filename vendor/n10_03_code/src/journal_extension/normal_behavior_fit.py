"""Fit Train-only normal-behavior profiles for journal-extension baselines.

Important contracts
-------------------
1. Only explicitly supplied Train participants are allowed to contribute
   behavioral measurements.
2. Only sessions marked PASS and valid-for-training by the frozen validator
   are opened.
3. State-level rows are used instead of stride-1 windows, avoiding repeated
   measurement of the same physical keystroke.
4. Gaussian summary statistics are balanced across participant x scenario
   strata so that a participant with more collected keystrokes does not
   automatically dominate the fitted population profile.
5. This module does not modify the frozen Stable-v9 protocol.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


PROFILE_VERSION = "journal_extension_normal_behavior_profile_v1"
PAUSE_THRESHOLD_MS = 500.0


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {
        "1", "true", "yes", "y", "pass"
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_float(value: Any) -> float | None:
    text = str(value).strip()
    if not text:
        return None

    try:
        number = float(text)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(number):
        return None

    return number


def _find_state_csv(session_dir: Path) -> Path:
    preferred = (
        session_dir / "state" / "state.csv",
        session_dir / "state.csv",
    )

    for path in preferred:
        if path.is_file():
            return path

    matches = sorted(session_dir.rglob("state.csv"))

    if len(matches) == 1:
        return matches[0]

    if not matches:
        raise FileNotFoundError(
            f"No state.csv found under validated session: {session_dir}"
        )

    raise RuntimeError(
        f"Multiple state.csv files found under {session_dir}: {matches}"
    )


def _balanced_moments(
    values_by_stratum: dict[str, list[float]],
) -> dict[str, float | int]:
    usable = {
        key: np.asarray(values, dtype=np.float64)
        for key, values in values_by_stratum.items()
        if values
    }

    if not usable:
        raise ValueError("No values available for balanced moment estimation")

    stratum_means = np.asarray(
        [float(np.mean(values)) for values in usable.values()],
        dtype=np.float64,
    )

    stratum_second_moments = np.asarray(
        [float(np.mean(values ** 2)) for values in usable.values()],
        dtype=np.float64,
    )

    mean = float(np.mean(stratum_means))
    second = float(np.mean(stratum_second_moments))
    variance = max(0.0, second - mean * mean)

    return {
        "mean": mean,
        "std": float(math.sqrt(variance)),
        "stratum_count": len(usable),
        "raw_sample_count": int(sum(len(values) for values in usable.values())),
    }


def _balanced_rate(
    numerator_by_stratum: dict[str, int],
    denominator_by_stratum: dict[str, int],
) -> float:
    rates: list[float] = []

    for stratum in sorted(denominator_by_stratum):
        denominator = int(denominator_by_stratum[stratum])
        if denominator <= 0:
            continue

        rates.append(
            int(numerator_by_stratum.get(stratum, 0)) / denominator
        )

    if not rates:
        return 0.0

    return float(np.mean(np.asarray(rates, dtype=np.float64)))


def fit_profile(
    *,
    dataset_root: Path,
    validator_csv: Path,
    train_participants: tuple[str, ...],
    output_dir: Path,
) -> dict[str, Any]:
    dataset_root = dataset_root.resolve()
    validator_csv = validator_csv.resolve()
    output_dir = output_dir.resolve()

    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)

    if not validator_csv.is_file():
        raise FileNotFoundError(validator_csv)

    if not train_participants:
        raise ValueError("At least one Train participant is required")

    if len(set(train_participants)) != len(train_participants):
        raise ValueError("Duplicate Train participants were supplied")

    output_dir.mkdir(parents=True, exist_ok=False)

    selected_sessions: list[dict[str, str]] = []

    with validator_csv.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)

        required = {
            "status",
            "is_valid_for_training",
            "participant_id",
            "session_id",
            "scenario",
            "session_dir",
        }

        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"Validator CSV missing required columns: {sorted(missing)}"
            )

        for row in reader:
            participant = str(row["participant_id"]).strip()

            if participant not in train_participants:
                continue

            status = str(
                row["status"]
            ).strip().upper()

            if status not in {"PASS", "WARN"}:
                continue

            if not _truthy(row["is_valid_for_training"]):
                continue

            selected_sessions.append({
                "participant_id": participant,
                "session_id": str(row["session_id"]).strip(),
                "scenario": str(row["scenario"]).strip(),
                "session_dir": str(row["session_dir"]).strip(),
            })

    observed_train = {
        row["participant_id"]
        for row in selected_sessions
    }

    missing_train = sorted(
        set(train_participants) - observed_train
    )

    if missing_train:
        raise ValueError(
            "Train participants have no training-eligible validated sessions: "
            f"{missing_train}"
        )

    if not selected_sessions:
        raise ValueError("No validated Train sessions were selected")

    # State-level measurements grouped by participant x scenario.
    active_intervals: dict[str, list[float]] = {}
    pause_intervals: dict[str, list[float]] = {}
    hold_times: dict[str, list[float]] = {}

    transition_count: dict[str, int] = {}
    pause_count: dict[str, int] = {}

    state_count: dict[str, int] = {}
    non_modifier_count: dict[str, int] = {}
    correction_count: dict[str, int] = {}
    shortcut_count: dict[str, int] = {}
    repeat_count: dict[str, int] = {}
    overlap_count: dict[str, int] = {}

    state_file_records: list[dict[str, Any]] = []

    empirical_press_interval_ms: list[float] = []
    empirical_hold_ms: list[float] = []
    empirical_correction: list[int] = []
    empirical_shortcut: list[int] = []
    empirical_repeat: list[int] = []
    empirical_overlap: list[int] = []
    empirical_stratum_index: list[int] = []

    stratum_names = sorted({
        f"{row['participant_id']}::{row['scenario']}"
        for row in selected_sessions
    })

    stratum_to_index = {
        name: index
        for index, name in enumerate(stratum_names)
    }

    for session in sorted(
        selected_sessions,
        key=lambda row: (
            row["participant_id"],
            row["scenario"],
            row["session_id"],
        ),
    ):
        participant = session["participant_id"]
        scenario = session["scenario"]
        stratum = f"{participant}::{scenario}"

        session_dir = Path(session["session_dir"]).resolve()

        # Safety: every opened behavioral file must belong to the declared
        # native dataset root.
        try:
            session_dir.relative_to(dataset_root)
        except ValueError as exc:
            raise ValueError(
                f"Validated session escapes dataset root: {session_dir}"
            ) from exc

        state_path = _find_state_csv(session_dir)

        active_intervals.setdefault(stratum, [])
        pause_intervals.setdefault(stratum, [])
        hold_times.setdefault(stratum, [])

        transition_count.setdefault(stratum, 0)
        pause_count.setdefault(stratum, 0)

        state_count.setdefault(stratum, 0)
        non_modifier_count.setdefault(stratum, 0)
        correction_count.setdefault(stratum, 0)
        shortcut_count.setdefault(stratum, 0)
        repeat_count.setdefault(stratum, 0)
        overlap_count.setdefault(stratum, 0)

        rows_read = 0
        transitions_read = 0

        # Empirical generative transitions must be temporally aligned:
        # current key i contributes hold/behavior,
        # while state i+1 contributes the interval from press_i to press_{i+1}.
        session_empirical_rows: list[dict[str, Any]] = []

        with state_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as handle:
            reader = csv.DictReader(handle)

            required_state = {
                "hold_time_s",
                "press_interval_s",
                "key_category",
                "correction_key_flag",
                "command_shortcut_flag",
                "repeat_flag",
                "overlap_fraction",
            }

            missing = required_state - set(reader.fieldnames or ())
            if missing:
                raise ValueError(
                    f"{state_path}: missing state columns "
                    f"{sorted(missing)}"
                )

            for row in reader:
                hold_s = _safe_float(row["hold_time_s"])
                press_s = _safe_float(row["press_interval_s"])

                if hold_s is None or hold_s <= 0:
                    continue

                hold_ms = hold_s * 1000.0
                key_category = str(
                    row["key_category"]
                ).strip().upper()

                correction = int(
                    (_safe_float(row["correction_key_flag"]) or 0.0) > 0
                )
                shortcut = int(
                    (_safe_float(row["command_shortcut_flag"]) or 0.0) > 0
                )
                repeat = int(
                    (_safe_float(row["repeat_flag"]) or 0.0) > 0
                )
                overlap = int(
                    (_safe_float(row["overlap_fraction"]) or 0.0) > 0
                )

                rows_read += 1
                state_count[stratum] += 1

                if key_category != "MODIFIER":
                    non_modifier_count[stratum] += 1

                hold_times[stratum].append(hold_ms)

                correction_count[stratum] += correction
                shortcut_count[stratum] += shortcut
                repeat_count[stratum] += repeat
                overlap_count[stratum] += overlap

                session_empirical_rows.append({
                    "hold_ms": hold_ms,
                    "press_s": press_s,
                    "correction": correction,
                    "shortcut": shortcut,
                    "repeat": repeat,
                })

                # The first canonical state of a session has no predecessor,
                # hence no press interval. It is excluded from transition
                # fitting and from the aligned empirical transition pool.
                if press_s is None or press_s <= 0:
                    continue

                interval_ms = press_s * 1000.0

                transitions_read += 1
                transition_count[stratum] += 1

                if interval_ms >= PAUSE_THRESHOLD_MS:
                    pause_count[stratum] += 1
                    pause_intervals[stratum].append(interval_ms)
                else:
                    active_intervals[stratum].append(interval_ms)

        # Build correctly aligned generative transitions:
        #
        #   current state i:
        #       hold / correction / shortcut / repeat
        #
        #   following state i+1:
        #       press_interval_s =
        #       press(i+1) - press(i)
        #
        # The final state of each session has no following interval and
        # therefore cannot define a complete generative transition.
        for current, following in zip(
            session_empirical_rows[:-1],
            session_empirical_rows[1:],
        ):
            next_press_s = following["press_s"]

            if next_press_s is None or next_press_s <= 0:
                continue

            next_interval_ms = float(next_press_s) * 1000.0
            current_hold_ms = float(current["hold_ms"])

            empirical_press_interval_ms.append(next_interval_ms)
            empirical_hold_ms.append(current_hold_ms)
            empirical_correction.append(int(current["correction"]))
            empirical_shortcut.append(int(current["shortcut"]))
            empirical_repeat.append(int(current["repeat"]))

            # For generation, overlap with the following logical key is
            # determined directly from the physically meaningful pair.
            empirical_overlap.append(
                int(current_hold_ms > next_interval_ms)
            )

            empirical_stratum_index.append(
                stratum_to_index[stratum]
            )

        state_file_records.append({
            "participant_id": participant,
            "scenario": scenario,
            "session_id": session["session_id"],
            "state_path": str(state_path),
            "state_sha256": _sha256(state_path),
            "usable_state_rows": rows_read,
            "usable_transition_rows": transitions_read,
        })

    if not empirical_press_interval_ms:
        raise ValueError("Empirical transition pool is empty")

    active_summary = _balanced_moments(active_intervals)
    hold_summary = _balanced_moments(hold_times)

    nonempty_pause = {
        key: values
        for key, values in pause_intervals.items()
        if values
    }

    if nonempty_pause:
        pause_summary = _balanced_moments(nonempty_pause)
    else:
        pause_summary = {
            "mean": PAUSE_THRESHOLD_MS,
            "std": 0.0,
            "stratum_count": 0,
            "raw_sample_count": 0,
        }

    gaussian_by_stratum: dict[str, dict[str, Any]] = {}

    for stratum in stratum_names:
        active_values = active_intervals.get(stratum, [])
        hold_values = hold_times.get(stratum, [])
        pause_values = pause_intervals.get(stratum, [])

        if not active_values:
            raise ValueError(
                f"No active press intervals for stratum {stratum}"
            )

        if not hold_values:
            raise ValueError(
                f"No hold times for stratum {stratum}"
            )

        active_arr = np.asarray(active_values, dtype=np.float64)
        hold_arr = np.asarray(hold_values, dtype=np.float64)

        if pause_values:
            pause_arr = np.asarray(
                pause_values,
                dtype=np.float64,
            )
            pause_stats = {
                "mean": float(np.mean(pause_arr)),
                "std": float(np.std(pause_arr)),
                "sample_count": int(len(pause_arr)),
            }
        else:
            pause_stats = {
                "mean": PAUSE_THRESHOLD_MS,
                "std": 0.0,
                "sample_count": 0,
            }

        gaussian_by_stratum[stratum] = {
            "active_press_interval_ms": {
                "mean": float(np.mean(active_arr)),
                "std": float(np.std(active_arr)),
                "sample_count": int(len(active_arr)),
            },
            "hold_ms": {
                "mean": float(np.mean(hold_arr)),
                "std": float(np.std(hold_arr)),
                "sample_count": int(len(hold_arr)),
            },
            "pause_interval_ms": pause_stats,
            "pause_probability": (
                float(pause_count[stratum])
                / float(transition_count[stratum])
                if transition_count[stratum] > 0
                else 0.0
            ),
            "correction_probability": (
                float(correction_count[stratum])
                / float(state_count[stratum])
                if state_count[stratum] > 0
                else 0.0
            ),
            "shortcut_probability": (
                float(shortcut_count[stratum])
                / float(non_modifier_count[stratum])
                if non_modifier_count[stratum] > 0
                else 0.0
            ),
            "repeat_probability": (
                float(repeat_count[stratum])
                / float(state_count[stratum])
                if state_count[stratum] > 0
                else 0.0
            ),
            "overlap_probability": (
                float(overlap_count[stratum])
                / float(state_count[stratum])
                if state_count[stratum] > 0
                else 0.0
            ),
        }

    behavior_rates = {
        "pause_probability": _balanced_rate(
            pause_count,
            transition_count,
        ),
        "correction_probability": _balanced_rate(
            correction_count,
            state_count,
        ),
        "shortcut_probability": _balanced_rate(
            shortcut_count,
            non_modifier_count,
        ),
        "repeat_probability": _balanced_rate(
            repeat_count,
            state_count,
        ),
        "overlap_probability": _balanced_rate(
            overlap_count,
            state_count,
        ),
    }

    pool_path = output_dir / "empirical_pool.npz"

    np.savez_compressed(
        pool_path,
        press_interval_ms=np.asarray(
            empirical_press_interval_ms,
            dtype=np.float32,
        ),
        hold_ms=np.asarray(
            empirical_hold_ms,
            dtype=np.float32,
        ),
        correction_flag=np.asarray(
            empirical_correction,
            dtype=np.uint8,
        ),
        shortcut_flag=np.asarray(
            empirical_shortcut,
            dtype=np.uint8,
        ),
        repeat_flag=np.asarray(
            empirical_repeat,
            dtype=np.uint8,
        ),
        overlap_flag=np.asarray(
            empirical_overlap,
            dtype=np.uint8,
        ),
        stratum_index=np.asarray(
            empirical_stratum_index,
            dtype=np.int32,
        ),
    )

    profile = {
        "profile_version": PROFILE_VERSION,
        "fit_contract": {
            "train_only": True,
            "state_level_not_window_level": True,
            "participant_scenario_balanced_statistics": True,
            "empirical_transition_alignment": (
                "current_state_hold_and_behavior_plus_next_state_press_interval"
            ),
            "pause_threshold_ms": PAUSE_THRESHOLD_MS,
        },
        "source": {
            "dataset_root": str(dataset_root),
            "validator_csv": str(validator_csv),
            "train_participants": list(train_participants),
            "opened_participants": sorted(observed_train),
            "validated_session_count": len(selected_sessions),
            "state_file_count": len(state_file_records),
        },
        "strata": [
            {
                "index": stratum_to_index[name],
                "name": name,
            }
            for name in stratum_names
        ],
        "gaussian": {
            "active_press_interval_ms": active_summary,
            "hold_ms": hold_summary,
            "pause_interval_ms": pause_summary,
        },
        "gaussian_by_stratum": gaussian_by_stratum,
        "behavior_rates": behavior_rates,
        "empirical_pool": {
            "path": str(pool_path),
            "sha256": _sha256(pool_path),
            "transition_count": len(
                empirical_press_interval_ms
            ),
            "sampling_contract": (
                "sample stratum uniformly, then sample a temporally aligned "
                "current-state/next-press transition uniformly within that "
                "participant-scenario stratum"
            ),
            "alignment_contract": (
                "hold and behavior flags are from state i; "
                "press interval is from state i+1 and therefore equals "
                "press(i+1)-press(i)"
            ),
        },
        "state_files": state_file_records,
    }

    profile_path = output_dir / "normal_behavior_profile.json"

    profile_path.write_text(
        json.dumps(
            profile,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    audit = {
        "status": "PASS",
        "profile_path": str(profile_path),
        "profile_sha256": _sha256(profile_path),
        "empirical_pool_path": str(pool_path),
        "empirical_pool_sha256": _sha256(pool_path),
        "train_participants_requested": list(train_participants),
        "participants_actually_opened": sorted(observed_train),
        "non_train_behavior_opened": False,
        "session_count": len(selected_sessions),
        "stratum_count": len(stratum_names),
        "empirical_transition_count": len(
            empirical_press_interval_ms
        ),
    }

    audit_path = output_dir / "fit_audit.json"
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps({
        **audit,
        "gaussian": profile["gaussian"],
        "behavior_rates": behavior_rates,
    }, ensure_ascii=False, indent=2))

    return profile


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
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    fit_profile(
        dataset_root=args.dataset_root,
        validator_csv=args.validator_csv,
        train_participants=tuple(args.train_participants),
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
