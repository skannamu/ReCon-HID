"""Statistical validation for journal-extension attack baselines.

This validator compares the realized state-level behavior of generated
Constant, Gaussian, and Empirical attacks against their intended Train-only
targets.

It is diagnostic: mismatches are reported explicitly but do not silently
change generator parameters.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


PAUSE_THRESHOLD_MS = 500.0


def _safe_float(value: Any) -> float | None:
    text = str(value).strip()

    if not text:
        return None

    try:
        x = float(text)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(x):
        return None

    return x


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")

    x = np.asarray(values, dtype=np.float64)

    return (
        float(np.mean(x)),
        float(np.std(x)),
    )


def _summarize_state_paths(
    paths: list[Path],
) -> dict[str, float | int]:
    intervals: list[float] = []
    holds: list[float] = []

    correction: list[int] = []
    shortcut: list[int] = []
    repeat: list[int] = []
    overlap: list[int] = []

    shortcut_denominator = 0

    for path in paths:
        with path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as handle:
            reader = csv.DictReader(handle)

            required = {
                "press_interval_s",
                "hold_time_s",
                "key_category",
                "correction_key_flag",
                "command_shortcut_flag",
                "repeat_flag",
                "overlap_fraction",
            }

            missing = required - set(reader.fieldnames or ())

            if missing:
                raise ValueError(
                    f"{path}: missing columns {sorted(missing)}"
                )

            for row in reader:
                hold_s = _safe_float(row["hold_time_s"])

                if hold_s is not None and hold_s > 0:
                    holds.append(hold_s * 1000.0)

                press_s = _safe_float(
                    row["press_interval_s"]
                )

                if press_s is not None and press_s > 0:
                    intervals.append(
                        press_s * 1000.0
                    )

                correction.append(
                    int(
                        (_safe_float(
                            row["correction_key_flag"]
                        ) or 0.0) > 0
                    )
                )

                repeat.append(
                    int(
                        (_safe_float(
                            row["repeat_flag"]
                        ) or 0.0) > 0
                    )
                )

                overlap.append(
                    int(
                        (_safe_float(
                            row["overlap_fraction"]
                        ) or 0.0) > 0
                    )
                )

                key_category = str(
                    row["key_category"]
                ).strip().upper()

                if key_category != "MODIFIER":
                    shortcut_denominator += 1

                    shortcut.append(
                        int(
                            (_safe_float(
                                row["command_shortcut_flag"]
                            ) or 0.0) > 0
                        )
                    )

    active = [
        x
        for x in intervals
        if x < PAUSE_THRESHOLD_MS
    ]

    pauses = [
        x
        for x in intervals
        if x >= PAUSE_THRESHOLD_MS
    ]

    active_mean, active_std = _mean_std(active)
    hold_mean, hold_std = _mean_std(holds)
    pause_mean, pause_std = _mean_std(pauses)

    return {
        "state_count": len(holds),
        "transition_count": len(intervals),
        "active_count": len(active),
        "pause_count": len(pauses),

        "active_interval_mean_ms": active_mean,
        "active_interval_std_ms": active_std,

        "hold_mean_ms": hold_mean,
        "hold_std_ms": hold_std,

        "pause_probability": (
            len(pauses) / len(intervals)
            if intervals
            else 0.0
        ),

        "pause_mean_ms": pause_mean,
        "pause_std_ms": pause_std,

        "correction_probability": (
            float(np.mean(correction))
            if correction
            else 0.0
        ),

        "shortcut_probability": (
            float(np.mean(shortcut))
            if shortcut
            else 0.0
        ),

        "repeat_probability": (
            float(np.mean(repeat))
            if repeat
            else 0.0
        ),

        "overlap_probability": (
            float(np.mean(overlap))
            if overlap
            else 0.0
        ),

        "shortcut_denominator": (
            shortcut_denominator
        ),
    }


def _summarize_empirical_pool(
    profile: dict[str, Any],
) -> dict[str, dict[str, float | int]]:
    pool_path = Path(
        profile["empirical_pool"]["path"]
    ).resolve()

    raw = np.load(
        pool_path,
        allow_pickle=False,
    )

    intervals = np.asarray(
        raw["press_interval_ms"],
        dtype=np.float64,
    )

    holds = np.asarray(
        raw["hold_ms"],
        dtype=np.float64,
    )

    correction = np.asarray(
        raw["correction_flag"],
        dtype=np.float64,
    )

    shortcut = np.asarray(
        raw["shortcut_flag"],
        dtype=np.float64,
    )

    repeat = np.asarray(
        raw["repeat_flag"],
        dtype=np.float64,
    )

    overlap = np.asarray(
        raw["overlap_flag"],
        dtype=np.float64,
    )

    stratum_index = np.asarray(
        raw["stratum_index"],
        dtype=np.int64,
    )

    mapping = {
        int(x["index"]): str(x["name"])
        for x in profile["strata"]
    }

    out: dict[str, dict[str, float | int]] = {}

    for index, name in sorted(mapping.items()):
        mask = stratum_index == index

        i = intervals[mask]
        h = holds[mask]

        c = correction[mask]
        s = shortcut[mask]
        r = repeat[mask]
        o = overlap[mask]

        active = i[i < PAUSE_THRESHOLD_MS]
        pauses = i[i >= PAUSE_THRESHOLD_MS]

        out[name] = {
            "state_count": int(len(h)),
            "transition_count": int(len(i)),

            "active_interval_mean_ms": (
                float(np.mean(active))
                if len(active)
                else float("nan")
            ),

            "active_interval_std_ms": (
                float(np.std(active))
                if len(active)
                else float("nan")
            ),

            "hold_mean_ms": float(np.mean(h)),
            "hold_std_ms": float(np.std(h)),

            "pause_probability": (
                float(len(pauses) / len(i))
                if len(i)
                else 0.0
            ),

            "pause_mean_ms": (
                float(np.mean(pauses))
                if len(pauses)
                else float("nan")
            ),

            "pause_std_ms": (
                float(np.std(pauses))
                if len(pauses)
                else float("nan")
            ),

            "correction_probability": (
                float(np.mean(c))
                if len(c)
                else 0.0
            ),

            "shortcut_probability": (
                float(np.mean(s))
                if len(s)
                else 0.0
            ),

            "repeat_probability": (
                float(np.mean(r))
                if len(r)
                else 0.0
            ),

            "overlap_probability": (
                (
                    1.0
                    - (
                        1.0
                        - float(np.mean(o))
                    ) ** 2
                )
                if len(o)
                else 0.0
            ),
        }

    return out


def _gaussian_target(
    profile: dict[str, Any],
    stratum: str,
) -> dict[str, float]:
    x = profile["gaussian_by_stratum"][stratum]

    return {
        "active_interval_mean_ms":
            float(
                x["active_press_interval_ms"]["mean"]
            ),

        "active_interval_std_ms":
            float(
                x["active_press_interval_ms"]["std"]
            ),

        "hold_mean_ms":
            float(
                x["hold_ms"]["mean"]
            ),

        "hold_std_ms":
            float(
                x["hold_ms"]["std"]
            ),

        "pause_probability":
            float(
                x["pause_probability"]
            ),

        "pause_mean_ms":
            float(
                x["pause_interval_ms"]["mean"]
            ),

        "pause_std_ms":
            float(
                x["pause_interval_ms"]["std"]
            ),

        "correction_probability":
            float(
                x["correction_probability"]
            ),

        "shortcut_probability":
            float(
                x["shortcut_probability"]
            ),

        "repeat_probability":
            float(
                x["repeat_probability"]
            ),

        "overlap_probability":
            float(
                x["overlap_probability"]
            ),
    }


def _abs_error(a: float, b: float) -> float:
    if not math.isfinite(a) or not math.isfinite(b):
        return float("nan")

    return abs(a - b)


def _relative_error(
    observed: float,
    target: float,
) -> float:
    if (
        not math.isfinite(observed)
        or not math.isfinite(target)
    ):
        return float("nan")

    denominator = max(
        abs(target),
        1e-9,
    )

    return abs(
        observed - target
    ) / denominator


def _comparison_row(
    *,
    method: str,
    stratum: str,
    observed: dict[str, float | int],
    target: dict[str, float | int],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "method": method,
        "stratum": stratum,
        "state_count": observed["state_count"],
        "transition_count":
            observed["transition_count"],
    }

    for metric in (
        "active_interval_mean_ms",
        "active_interval_std_ms",
        "hold_mean_ms",
        "hold_std_ms",
        "pause_probability",
        "pause_mean_ms",
        "pause_std_ms",
        "correction_probability",
        "shortcut_probability",
        "repeat_probability",
        "overlap_probability",
    ):
        o = float(observed[metric])
        t = float(target[metric])

        row[f"observed_{metric}"] = o
        row[f"target_{metric}"] = t
        row[f"absolute_error_{metric}"] = (
            _abs_error(o, t)
        )
        row[f"relative_error_{metric}"] = (
            _relative_error(o, t)
        )

    return row


def validate(
    *,
    profile_path: Path,
    attack_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    profile_path = profile_path.resolve()
    attack_root = attack_root.resolve()
    output_dir = output_dir.resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    with profile_path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        profile = json.load(handle)

    manifest_path = (
        attack_root
        / "baseline_manifest.jsonl"
    )

    if not manifest_path.is_file():
        raise FileNotFoundError(
            manifest_path
        )

    rows = [
        json.loads(line)
        for line in manifest_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    grouped: dict[
        tuple[str, str],
        list[Path],
    ] = defaultdict(list)

    for row in rows:
        method = str(row["method"])

        if method == "constant":
            stratum = "constant"
        else:
            stratum = str(
                row["train_stratum"]
            )

        grouped[
            (method, stratum)
        ].append(
            Path(row["state_path"])
        )

    empirical_targets = (
        _summarize_empirical_pool(
            profile
        )
    )

    comparisons: list[dict[str, Any]] = []

    for (
        method,
        stratum,
    ), paths in sorted(grouped.items()):

        observed = _summarize_state_paths(
            paths
        )

        if method == "constant":
            target = {
                "active_interval_mean_ms": 18.0,
                "active_interval_std_ms": 0.0,

                "hold_mean_ms": 6.0,
                "hold_std_ms": 0.0,

                "pause_probability": 0.0,
                "pause_mean_ms": float("nan"),
                "pause_std_ms": float("nan"),

                "correction_probability": 0.0,
                "shortcut_probability": 0.0,
                "repeat_probability": 0.0,
                "overlap_probability": 0.0,
            }

        elif method == "gaussian":
            target = _gaussian_target(
                profile,
                stratum,
            )

        elif method == "empirical":
            target = empirical_targets[
                stratum
            ]

        else:
            raise ValueError(
                f"Unexpected method: {method}"
            )

        comparisons.append(
            _comparison_row(
                method=method,
                stratum=stratum,
                observed=observed,
                target=target,
            )
        )

    csv_path = (
        output_dir
        / "statistical_comparison.csv"
    )

    if comparisons:
        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(
                    comparisons[0]
                ),
            )

            writer.writeheader()
            writer.writerows(
                comparisons
            )

    # Pre-specified sanity tolerances.
    #
    # These are deliberately broad. Their role is to catch broken
    # generation logic, not to force stochastic samples to reproduce
    # Train statistics exactly.
    checks: list[dict[str, Any]] = []

    for row in comparisons:
        method = row["method"]

        if method == "constant":
            passed = (
                row[
                    "absolute_error_active_interval_mean_ms"
                ] <= 0.01
                and row[
                    "absolute_error_hold_mean_ms"
                ] <= 0.01
                and row[
                    "absolute_error_pause_probability"
                ] <= 1e-12
            )

            checks.append({
                "method": method,
                "stratum": row["stratum"],
                "check": "constant_exactness",
                "passed": bool(passed),
            })

            continue

        check_values = {
            "active_mean_relative_error":
                row[
                    "relative_error_active_interval_mean_ms"
                ] <= 0.25,

            "hold_mean_relative_error":
                row[
                    "relative_error_hold_mean_ms"
                ] <= 0.35,

            "pause_probability_absolute_error":
                row[
                    "absolute_error_pause_probability"
                ] <= 0.05,

            "correction_probability_absolute_error":
                row[
                    "absolute_error_correction_probability"
                ] <= 0.05,

            "shortcut_probability_absolute_error":
                row[
                    "absolute_error_shortcut_probability"
                ] <= 0.03,

            "repeat_probability_absolute_error":
                row[
                    "absolute_error_repeat_probability"
                ] <= 0.03,

            "overlap_probability_absolute_error":
                row[
                    "absolute_error_overlap_probability"
                ] <= 0.12,
        }

        for name, passed in check_values.items():
            checks.append({
                "method": method,
                "stratum": row["stratum"],
                "check": name,
                "passed": bool(passed),
            })

    failed = [
        x
        for x in checks
        if not x["passed"]
    ]

    summary = {
        "status": (
            "PASS"
            if not failed
            else "WARN"
        ),
        "purpose": (
            "journal_extension_generator_statistical_validation"
        ),
        "profile_path": str(
            profile_path
        ),
        "attack_root": str(
            attack_root
        ),
        "comparison_group_count": len(
            comparisons
        ),
        "check_count": len(checks),
        "failed_check_count": len(
            failed
        ),
        "failed_checks": failed,
        "comparison_csv": str(
            csv_path
        ),
    }

    summary_path = (
        output_dir
        / "validation_summary.json"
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

    print()
    print(
        "===== COMPACT COMPARISON ====="
    )

    for row in comparisons:
        print()
        print(
            row["method"],
            "|",
            row["stratum"],
            "| n=",
            row["transition_count"],
        )

        for metric in (
            "active_interval_mean_ms",
            "hold_mean_ms",
            "pause_probability",
            "correction_probability",
            "shortcut_probability",
            "repeat_probability",
            "overlap_probability",
        ):
            print(
                f"  {metric:32s}",
                f"obs={row[f'observed_{metric}']:.6f}",
                f"target={row[f'target_{metric}']:.6f}",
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
        "--attack-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    validate(
        profile_path=args.profile,
        attack_root=args.attack_root,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
