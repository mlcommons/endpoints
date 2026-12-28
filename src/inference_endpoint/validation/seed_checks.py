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

from inference_endpoint.config.seed_policy import SeedSet, cohort_ordinal
from inference_endpoint.validation.point import Point
from inference_endpoint.validation.refs import decode_number
from inference_endpoint.validation.sentinels import MISSING

if TYPE_CHECKING:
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


def _client_config(point: Point) -> Mapping[str, Any] | None:
    """Read optional config.yaml without hiding malformed present artifacts."""
    if point.node is None:
        return None
    document, error = point.node.read("config.yaml")
    if error is None and (document is MISSING or document is None):
        return None
    if error is not None or not isinstance(document, Mapping):
        return {}
    return document


def _seed_records(
    pareto: Pareto,
) -> Iterator[
    tuple[
        Point,
        SeedSet,
        Mapping[str, Any] | None,
        Mapping[str, Any] | None,
    ]
]:
    """Points with a published seed id, without hiding invalid ids."""
    policy = pareto.seed_policy()
    for point in pareto.points:
        seed_set = policy.seed_set(point.seed_set)
        if seed_set is not None:
            yield point, seed_set, _point_config(point), _client_config(point)


def _cohort_target(config: Mapping[str, Any] | None) -> Any:
    return config.get("target_cohort") if config is not None else None


def _canonical_cohort(value: Any) -> bool:
    """Whether `value` has the policy's sortable YYYY-MM-C0/C1 identity."""
    return isinstance(value, str) and cohort_ordinal(value) is not None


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
            "seed adoption checks require a declared cohort identity in their catalog"
        )

    records = tuple(_seed_records(pareto))
    valid_targets = [
        record for record in records if _canonical_cohort(_cohort_target(record[2]))
    ]
    if not valid_targets:
        return tuple(
            _outside_window(seed_set, _cohort_target(config))
            for _, seed_set, config, _ in records
        )

    original = min(valid_targets, key=lambda record: _cohort_target(record[2]))
    _, original_set, original_config, _ = original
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
        _, seed_set, config, _ = record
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


def _declared_seeds_match(point_config: Mapping[str, Any], seed_set: SeedSet) -> bool:
    runtime_settings = point_config.get("runtime_settings")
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
    if (
        seed_set.model_seed is not None
        and "model_seed" in runtime
        and not _integer_matches(runtime["model_seed"], seed_set.model_seed)
    ):
        return False
    return found_pair


def _actual_seeds_match(client_config: Mapping[str, Any], seed_set: SeedSet) -> bool:
    settings = client_config.get("settings")
    if not isinstance(settings, Mapping):
        return False
    runtime = settings.get("runtime")
    if not isinstance(runtime, Mapping):
        return False
    expected_pairs = (
        ("scheduler_random_seed", seed_set.scheduler_rng_seed),
        ("dataloader_random_seed", seed_set.sample_index_rng_seed),
    )
    if not all(
        _integer_matches(runtime.get(name, MISSING), expected)
        for name, expected in expected_pairs
    ):
        return False
    if seed_set.model_seed is not None:
        model_params = client_config.get("model_params")
        if not isinstance(model_params, Mapping) or not _integer_matches(
            model_params.get("seed", MISSING), seed_set.model_seed
        ):
            return False
    warmup = settings.get("warmup")
    return not (
        isinstance(warmup, Mapping)
        and warmup.get("enabled") is True
        and not _integer_matches(
            warmup.get("warmup_random_seed", MISSING),
            seed_set.sample_index_rng_seed,
        )
    )


def _runtime_seeds_match(
    point_config: Mapping[str, Any] | None,
    client_config: Mapping[str, Any] | None,
    seed_set: SeedSet,
) -> bool:
    """Whether declared seeds and any resolved config agree with the selected set."""
    if point_config is None or not _declared_seeds_match(point_config, seed_set):
        return False
    return client_config is None or _actual_seeds_match(client_config, seed_set)


def seed_runtime_mismatch_points(pareto: Pareto) -> tuple[int, ...]:
    """Concurrencies whose token-runtime seeds differ from the selected set."""
    if not pareto.token_output():
        return ()
    return tuple(
        point.concurrency
        for point, seed_set, point_config, client_config in _seed_records(pareto)
        if not _runtime_seeds_match(point_config, client_config, seed_set)
    )
