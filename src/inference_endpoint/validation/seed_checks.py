# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Point declarations checked against the pinned official seed policy."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

from inference_endpoint.validation.point import Point
from inference_endpoint.validation.refs import decode_number

if TYPE_CHECKING:
    from inference_endpoint.config.seed_policy import SeedSet
    from inference_endpoint.validation.pareto import Pareto


def unknown_seed_sets(pareto: Pareto) -> tuple[str, ...]:
    """Declared seed-set ids absent from the official policy."""
    published = {entry.id for entry in pareto.seed_policy().seed_sets}
    return tuple(
        point.seed_set or "<missing>"
        for point in pareto.points
        if point.seed_set not in published
    )


def _point_config(point: Point) -> Mapping[str, Any] | None:
    if point.node is None:
        return None
    document, error = point.node.read("point.yaml")
    if error is not None or not isinstance(document, Mapping):
        return None
    return document


def _seed_records(
    pareto: Pareto,
) -> Iterator[tuple[Point, SeedSet, Mapping[str, Any] | None]]:
    """Points with a published seed id, without hiding invalid ids."""
    policy = pareto.seed_policy()
    for point in pareto.points:
        seed_set = policy.seed_set(point.seed_set)
        if seed_set is not None:
            yield point, seed_set, _point_config(point)


def _cohort_target(config: Mapping[str, Any] | None) -> Any:
    return config.get("target_cohort") if config is not None else None


def _canonical_cohort(value: Any) -> bool:
    """Whether `value` has the policy's sortable YYYY-MM-C0/C1 identity."""
    if not isinstance(value, str):
        return False
    parts = value.split("-")
    return (
        len(parts) == 3
        and len(parts[0]) == 4
        and parts[0].isdigit()
        and len(parts[1]) == 2
        and parts[1].isdigit()
        and 1 <= int(parts[1]) <= 12
        and parts[2] in {"C0", "C1"}
    )


def _outside_window(seed_set: SeedSet, target: Any) -> str:
    return f"{seed_set.id} at {target if target is not None else '<missing>'}"


def seed_adoption_misses(pareto: Pareto) -> tuple[str, ...]:
    """Validate the original set once and retain it across later amendments.

    Raises:
        ValueError: When the evaluation catalog lacks the original cohort identity.
    """
    catalog = pareto._catalog()
    initial_cohort = catalog.initial_cohort if catalog is not None else None
    if initial_cohort is None:
        raise ValueError(
            "seed adoption checks require the original cohort directory identity "
            "in their catalog"
        )

    records = tuple(_seed_records(pareto))
    valid_targets = [
        record for record in records if _canonical_cohort(_cohort_target(record[2]))
    ]
    if not valid_targets:
        return tuple(
            _outside_window(seed_set, _cohort_target(config))
            for _, seed_set, config in records
        )

    original = min(valid_targets, key=lambda record: _cohort_target(record[2]))
    _, original_set, original_config = original
    original_target = _cohort_target(original_config)
    misses: list[str] = []
    if original_target != initial_cohort:
        misses.append(
            f"{original_set.id} at {original_target}: "
            f"initial target_cohort must be {initial_cohort}"
        )
    elif original_target not in original_set.cohorts:
        misses.append(_outside_window(original_set, original_target))

    for record in records:
        if record is original:
            continue
        _, seed_set, config = record
        target = _cohort_target(config)
        if not _canonical_cohort(target):
            misses.append(_outside_window(seed_set, target))
        elif seed_set.id != original_set.id:
            misses.append(
                f"{seed_set.id} at {target}: amendments must retain "
                f"original seed set {original_set.id}"
            )
    return tuple(misses)


def _integer_matches(value: Any, expected: int) -> bool:
    if isinstance(value, bool):
        return False
    return decode_number(value, "int") == expected


def _runtime_seeds_match(config: Mapping[str, Any], seed_set: SeedSet) -> bool:
    runtime_settings = config.get("runtime_settings")
    if not isinstance(runtime_settings, Mapping):
        return False
    runtime = runtime_settings.get("runtime")
    if not isinstance(runtime, Mapping):
        return False
    pairs = (
        (
            ("scheduler_rng_seed", "sample_index_rng_seed"),
            (seed_set.scheduler_rng_seed, seed_set.sample_index_rng_seed),
        ),
        (
            ("scheduler_random_seed", "dataloader_random_seed"),
            (seed_set.scheduler_rng_seed, seed_set.sample_index_rng_seed),
        ),
    )
    found_pair = False
    for names, expected in pairs:
        present = tuple(name in runtime for name in names)
        if not any(present):
            continue
        found_pair = True
        if not all(present) or not all(
            _integer_matches(runtime[name], value)
            for name, value in zip(names, expected, strict=True)
        ):
            return False
    return found_pair


def seed_runtime_mismatch_points(pareto: Pareto) -> tuple[int, ...]:
    """Concurrencies whose runtime seeds differ from the selected published set."""
    return tuple(
        point.concurrency
        for point, seed_set, config in _seed_records(pareto)
        if config is None or not _runtime_seeds_match(config, seed_set)
    )
