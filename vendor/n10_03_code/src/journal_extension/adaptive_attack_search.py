from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.coevolution_v9.common import (
    atomic_json,
    write_jsonl,
)
from src.coevolution_v9.raw_attack_generator import (
    RawAttackGenerationConfig,
    generate_raw_attack_pool,
)
from src.coevolution_v9.selection_strategies import (
    random_parent_entries,
)
from src.coevolution_v9.weakness_miner import (
    _select_parent_entries,
)

from . import detector_baselines as db
from .matrix_detector_adapter import (
    DetectorAdapter,
)


SearchMode = Literal["guided", "random"]


def _stable_int_seed(
    *parts: object,
) -> int:
    payload = "|".join(
        str(part)
        for part in parts
    ).encode("utf-8")

    digest = hashlib.sha256(
        payload
    ).digest()

    value = int.from_bytes(
        digest[:8],
        byteorder="big",
        signed=False,
    )

    value %= 2_147_483_647

    return value if value != 0 else 1


def derive_attack_seed(
    *,
    protocol_id: str,
    split_id: str,
    attack_method: str,
    phase: str,
    round_index: int,
) -> int:
    return _stable_int_seed(
        protocol_id,
        split_id,
        attack_method,
        phase,
        round_index,
    )


def _read_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open(
        encoding="utf-8"
    ) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(
                json.loads(line)
            )

    if not rows:
        raise ValueError(
            f"Empty JSONL: {path}"
        )

    return rows


def _score_candidate_pool(
    *,
    adapter: DetectorAdapter,
    candidate_root: Path,
    manifest_path: Path,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
]:
    entries = _read_jsonl(
        manifest_path
    )

    by_session = {
        str(entry["session_id"]):
            str(entry["candidate_id"])
        for entry in entries
    }

    family_by_candidate = {
        str(entry["candidate_id"]):
            str(entry["family"])
        for entry in entries
    }

    dataset = db._load_attack_bank(
        candidate_root
    )

    decision = adapter.score_dataset(
        dataset
    )

    if (
        len(decision.decision_score)
        != len(dataset)
    ):
        raise ValueError(
            "Decision score length mismatch"
        )

    prediction_rows: list[
        dict[str, Any]
    ] = []

    for index, sample in enumerate(
        dataset
    ):
        session_id = str(
            sample.session_id
        )

        if session_id not in by_session:
            raise ValueError(
                "Attack sample session is absent "
                "from generator manifest: "
                f"{session_id}"
            )

        candidate_id = (
            by_session[session_id]
        )

        prediction = int(
            decision.predicted_attack[
                index
            ]
        )

        prediction_rows.append({
            "global_index":
                index,
            "candidate_id":
                candidate_id,
            "family":
                family_by_candidate[
                    candidate_id
                ],
            "session_id":
                session_id,
            "window_id":
                int(sample.window_id),
            "decision_score":
                float(
                    decision.decision_score[
                        index
                    ]
                ),
            "predicted_attack":
                prediction,
            "is_bypass":
                int(prediction == 0),
        })

    bypass_rate = float(
        np.mean([
            int(row["is_bypass"])
            for row in prediction_rows
        ])
    )

    summary = {
        "candidate_sessions":
            len(entries),
        "attack_windows":
            len(prediction_rows),
        "bypass_windows":
            int(
                sum(
                    int(row["is_bypass"])
                    for row
                    in prediction_rows
                )
            ),
        "bypass_rate":
            bypass_rate,
        "mean_decision_score":
            float(
                np.mean([
                    float(
                        row[
                            "decision_score"
                        ]
                    )
                    for row
                    in prediction_rows
                ])
            ),
    }

    return prediction_rows, summary


def run_iterative_attack_search(
    *,
    protocol: dict[str, Any],
    split_id: str,
    output_dir: Path,
    method: Literal[
        "random_parent_search",
        "recon_adaptive",
    ],
    adapter: DetectorAdapter | None,
) -> dict[str, Any]:
    if method not in {
        "random_parent_search",
        "recon_adaptive",
    }:
        raise ValueError(method)

    mode: SearchMode = (
        "guided"
        if method == "recon_adaptive"
        else "random"
    )

    if (
        mode == "guided"
        and adapter is None
    ):
        raise ValueError(
            "Guided search requires "
            "a target detector"
        )

    config = (
        protocol["attack_baselines"][
            method
        ]
    )

    protocol_id = str(
        protocol["protocol_id"]
    )

    rounds = int(
        config["search_rounds"]
    )

    candidates = int(
        config[
            "candidate_sessions_per_round"
        ]
    )

    keys = int(
        config[
            "logical_keystrokes_per_session"
        ]
    )

    mutation = float(
        config["mutation_strength"]
    )

    max_parents = int(
        config["max_parent_sessions"]
    )

    families = tuple(
        str(x)
        for x in config[
            "required_initial_families"
        ]
    )

    if candidates != 24:
        raise ValueError(
            "Frozen protocol requires "
            "24 candidates/round"
        )

    if rounds != 5:
        raise ValueError(
            "Frozen protocol requires "
            "5 rounds"
        )

    if max_parents != 8:
        raise ValueError(
            "Frozen protocol requires "
            "8 parent sessions"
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

    parent_policy_path: Path | None = None
    round_records: list[
        dict[str, Any]
    ] = []

    for round_index in range(
        rounds
    ):
        round_dir = (
            output_dir
            / f"round_{round_index:02d}"
        )

        round_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        generation_seed = (
            derive_attack_seed(
                protocol_id=protocol_id,
                split_id=split_id,
                attack_method=method,
                phase="search_generation",
                round_index=round_index,
            )
        )

        generation = (
            generate_raw_attack_pool(
                output_root=(
                    round_dir
                    / "generation"
                ),
                round_name=(
                    f"A_search_"
                    f"{round_index:02d}"
                ),
                config=(
                    RawAttackGenerationConfig(
                        candidates=candidates,
                        keystrokes_per_candidate=keys,
                        seed=generation_seed,
                        generation=round_index,
                        mutation_strength=mutation,
                        parent_policy_path=(
                            str(
                                parent_policy_path
                            )
                            if parent_policy_path
                            is not None
                            else None
                        ),
                        families=families,
                    )
                ),
            )
        )

        manifest_path = Path(
            generation[
                "manifest_path"
            ]
        )

        entries = _read_jsonl(
            manifest_path
        )

        if len(entries) != candidates:
            raise ValueError(
                "Generated candidate budget "
                "mismatch"
            )

        score_summary: (
            dict[str, Any] | None
        ) = None

        if mode == "guided":
            assert adapter is not None

            prediction_rows, (
                score_summary
            ) = _score_candidate_pool(
                adapter=adapter,
                candidate_root=Path(
                    generation["root"]
                ),
                manifest_path=(
                    manifest_path
                ),
            )

            selected = (
                _select_parent_entries(
                    entries,
                    prediction_rows,
                    limit=max_parents,
                    preserve_family_coverage=False,
                )
            )

        else:
            parent_seed = (
                derive_attack_seed(
                    protocol_id=(
                        protocol_id
                    ),
                    split_id=split_id,
                    attack_method=method,
                    phase=(
                        "parent_selection"
                    ),
                    round_index=(
                        round_index
                    ),
                )
            )

            selected = (
                random_parent_entries(
                    entries,
                    limit=max_parents,
                    seed=parent_seed,
                    preserve_family_coverage=False,
                )
            )

        if len(selected) != max_parents:
            raise ValueError(
                "Parent budget mismatch: "
                f"{len(selected)} "
                f"!= {max_parents}"
            )

        parent_policy_path = (
            round_dir
            / "selected_parent_policies.jsonl"
        )

        write_jsonl(
            parent_policy_path,
            selected,
        )

        round_record = {
            "round_index":
                round_index,
            "generation_seed":
                generation_seed,
            "candidate_sessions":
                len(entries),
            "total_windows":
                int(
                    generation[
                        "total_windows"
                    ]
                ),
            "parent_session_count":
                len(selected),
            "parent_selection_mode":
                mode,
            "parent_selection_depends_on_defender":
                mode == "guided",
            "selected_parent_families":
                sorted({
                    str(row["family"])
                    for row in selected
                }),
            "parent_policy_path":
                str(
                    parent_policy_path
                ),
            "generation_manifest_path":
                str(
                    manifest_path
                ),
        }

        if score_summary is not None:
            round_record[
                "target_detector"
            ] = adapter.name

            round_record[
                "score_summary"
            ] = score_summary

        round_records.append(
            round_record
        )

        atomic_json(
            round_dir
            / "round_summary.json",
            round_record,
        )

    if parent_policy_path is None:
        raise RuntimeError(
            "Search produced no parent policy"
        )

    fresh_cfg = config[
        "fresh_final_evaluation"
    ]

    fresh_candidates = int(
        fresh_cfg[
            "candidate_sessions"
        ]
    )

    fresh_keys = int(
        fresh_cfg[
            "logical_keystrokes_per_session"
        ]
    )

    fresh_mutation = float(
        fresh_cfg[
            "policy_mutation_strength"
        ]
    )

    if fresh_candidates != 24:
        raise ValueError(
            "Frozen fresh evaluation "
            "requires 24 sessions"
        )

    if fresh_mutation != 0.0:
        raise ValueError(
            "Frozen fresh evaluation "
            "requires zero mutation"
        )

    fresh_seed = derive_attack_seed(
        protocol_id=protocol_id,
        split_id=split_id,
        attack_method=method,
        phase="fresh_evaluation",
        round_index=rounds,
    )

    fresh_generation = (
        generate_raw_attack_pool(
            output_root=(
                output_dir
                / "fresh_generation"
            ),
            round_name="A_fresh",
            config=(
                RawAttackGenerationConfig(
                    candidates=(
                        fresh_candidates
                    ),
                    keystrokes_per_candidate=(
                        fresh_keys
                    ),
                    seed=fresh_seed,
                    generation=rounds,
                    mutation_strength=0.0,
                    parent_policy_path=str(
                        parent_policy_path
                    ),
                    families=families,
                )
            ),
        )
    )

    summary = {
        "status":
            "PASS",
        "method":
            method,
        "target_detector":
            (
                adapter.name
                if adapter is not None
                else None
            ),
        "split_id":
            split_id,
        "search_rounds":
            rounds,
        "candidate_sessions_per_round":
            candidates,
        "total_generated_search_sessions":
            rounds * candidates,
        "defender_query_sessions":
            (
                rounds * candidates
                if mode == "guided"
                else 0
            ),
        "parent_sessions":
            max_parents,
        "fresh_candidate_sessions":
            fresh_candidates,
        "fresh_mutation_strength":
            fresh_mutation,
        "fresh_seed":
            fresh_seed,
        "search_candidates_reused_for_evaluation":
            False,
        "rounds":
            round_records,
        "final_parent_policy_path":
            str(
                parent_policy_path
            ),
        "fresh_root":
            fresh_generation["root"],
        "fresh_manifest_path":
            fresh_generation[
                "manifest_path"
            ],
        "fresh_total_windows":
            fresh_generation[
                "total_windows"
            ],
    }

    summary_path = atomic_json(
        output_dir
        / "search_summary.json",
        summary,
    )

    return {
        **summary,
        "summary_path":
            str(summary_path),
    }
