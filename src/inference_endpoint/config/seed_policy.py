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

"""Read the MLPerf Endpoints seed-policy manifest from its pinned checkout."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import yaml
from yaml.nodes import MappingNode, Node, ScalarNode

from inference_endpoint.config.strict_yaml import StrictLoader

POLICY_SUBMODULE_PATH = Path(__file__).resolve().parent / "policies"
POLICY_MANIFEST_PATH = POLICY_SUBMODULE_PATH / "seedset.yaml"
_MISSING_MANIFEST_COMMAND = "git submodule update --init --recursive"
_ADOPTION_COHORTS_PER_SET = 4
_UINT64_LIMIT = 1 << 64
_COHORT_ID = re.compile(r"([0-9]{4})-(0[1-9]|1[0-2])-C([01])")
# Registry names are promises to existing run configurations. Add each newly
# published set identity here before advancing the policy's global version.
_PUBLISHED_REGISTRY_VERSIONS = {
    ("A", "2026-10-C1"): "1.0",
    ("B", "2026-11-C0"): "1.0",
    ("C", "2026-12-C0"): "1.0",
}


@dataclass(frozen=True, slots=True)
class SeedSet:
    """One published seed set and the cohorts permitted to adopt it."""

    id: str
    scheduler_rng_seed: int
    sample_index_rng_seed: int
    cohorts: tuple[str, ...]
    model_seed: int | None = None


@dataclass(frozen=True, slots=True)
class SeedPolicy:
    """The versioned contents of the official policy ``seedset.yaml``."""

    version: str
    cohort_id: str
    seed_sets: tuple[SeedSet, ...]

    def registry_version(self, seed_set: SeedSet) -> str:
        """The stable registry version for this set, without the `mlperf-` prefix."""
        identity = (seed_set.id, seed_set.cohorts[0])
        version = _PUBLISHED_REGISTRY_VERSIONS.get(identity, self.version)
        return f"endpoints-v{version}-{seed_set.cohorts[0]}-{seed_set.id}"

    def seed_set(self, seed_id: str | None) -> SeedSet | None:
        """The published set with this exact id, or None for a different id."""
        return next((entry for entry in self.seed_sets if entry.id == seed_id), None)


def _mapping(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"seedset manifest {field} must be a mapping")
    return value


def _text(parent: Mapping[str, Any], key: str, context: str) -> str:
    value = parent.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"seedset manifest {context}.{key} must be non-empty text")
    return value


def _version(parent: Mapping[str, Any], spelling: str | None = None) -> str:
    """`cohort.version` in its declared spelling for new registry names."""
    value = parent.get("version")
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float) and math.isfinite(value):
        return spelling if spelling is not None else str(value)
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(
        "seedset manifest cohort.version must be non-empty text or a finite number"
    )


def _uint64(parent: Mapping[str, Any], key: str, context: str) -> int:
    value = parent.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value < _UINT64_LIMIT
    ):
        raise ValueError(
            f"seedset manifest {context}.{key} must be a nonzero uint64 integer"
        )
    return value


def _node_value(node: Node | None, key: str) -> Node | None:
    """A mapping node's child without coercing its scalar spelling."""
    if not isinstance(node, MappingNode):
        return None
    return next(
        (value for key_node, value in node.value if key_node.value == key),
        None,
    )


def _version_spelling(document: Node | None) -> str | None:
    """The exact scalar spelling of `cohort.version` in the YAML syntax tree."""
    cohort = _node_value(document, "cohort")
    version = _node_value(cohort, "version")
    return version.value if isinstance(version, ScalarNode) else None


def cohort_ordinal(cohort: str) -> int | None:
    """Decode a `YYYY-MM-C0` or `YYYY-MM-C1` cohort identifier.

    Args:
        cohort (str): The cohort identifier to validate.
    Returns:
        int | None: The packed, chronological cohort ordinal, or `None` when
            the spelling is malformed or the month is outside 1 through 12.
    """
    match = _COHORT_ID.fullmatch(cohort)
    if match is None:
        return None
    year, month, half = match.groups()
    return (int(year) * 12 + int(month)) * 2 + int(half)


def _cohort_ordinals(cohorts: tuple[str, ...]) -> tuple[int, ...]:
    """The validated policy cohorts as chronological ordinals."""
    ordinals: list[int] = []
    for cohort in cohorts:
        ordinal = cohort_ordinal(cohort)
        if ordinal is None:
            raise ValueError(f"seedset manifest cohort {cohort!r} has an invalid form")
        ordinals.append(ordinal)
    return tuple(ordinals)


def _cohorts(entry: Mapping[str, Any], context: str) -> tuple[str, ...]:
    values = entry.get("cohorts")
    if (
        not isinstance(values, list)
        or len(values) != _ADOPTION_COHORTS_PER_SET
        or any(not isinstance(value, str) or not value for value in values)
    ):
        raise ValueError(
            f"seedset manifest {context}.cohorts must contain "
            f"{_ADOPTION_COHORTS_PER_SET} cohort names"
        )
    cohorts = tuple(values)
    ordinals = _cohort_ordinals(cohorts)
    if any(current + 1 != following for current, following in pairwise(ordinals)):
        raise ValueError(f"seedset manifest {context}.cohorts must be consecutive")
    return cohorts


def _seed_set(entry: Mapping[str, Any], index: int) -> SeedSet:
    context = f"seed_sets[{index}]"
    model_seed = entry.get("model_seed")
    if model_seed is not None:
        model_seed = _uint64(entry, "model_seed", context)
    return SeedSet(
        id=_text(entry, "id", context),
        scheduler_rng_seed=_uint64(entry, "scheduler_rng_seed", context),
        sample_index_rng_seed=_uint64(entry, "sample_index_rng_seed", context),
        cohorts=_cohorts(entry, context),
        model_seed=model_seed,
    )


def _document(source: Path) -> tuple[Mapping[str, Any], str | None]:
    try:
        text = source.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        recovery = (
            "For a source checkout, run "
            f"`{_MISSING_MANIFEST_COMMAND}`. For a pip installation, reinstall "
            "`inference-endpoint`."
            if source == POLICY_MANIFEST_PATH
            else "Supply an existing seedset manifest path."
        )
        raise FileNotFoundError(f"{source} is unavailable. {recovery}") from error
    loader = StrictLoader(text)
    try:
        root = loader.get_single_node()
        version_spelling = _version_spelling(root)
        document = loader.construct_document(root) if root is not None else None
    except yaml.YAMLError as error:
        raise ValueError(f"{source} is not valid YAML: {error}") from error
    finally:
        loader.dispose()
    return _mapping(document, f"{source} root"), version_spelling


def _seed_sets(document: Mapping[str, Any]) -> tuple[SeedSet, ...]:
    entries = document.get("seed_sets")
    if not isinstance(entries, list) or not entries:
        raise ValueError("seedset manifest seed_sets must be a non-empty list")
    seed_sets = tuple(
        _seed_set(_mapping(entry, f"seed_sets[{index}]"), index)
        for index, entry in enumerate(entries)
    )
    identifiers = [entry.id for entry in seed_sets]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("seedset manifest seed-set ids must be unique")
    return seed_sets


def load_seedset(source: Path = POLICY_MANIFEST_PATH) -> SeedPolicy:
    """Load one immutable, pinned copy of the official endpoint seed policy.

    Args:
        source (Path): Manifest location. The default is the packaged submodule
            checkout, so source and installed-wheel users read the same payload.
    Returns:
        SeedPolicy: Typed seed values and exact adoption cohorts.
    Raises:
        FileNotFoundError: The pinned policy or an explicit source file is
            unavailable. Repair the source checkout or reinstall the package.
        ValueError: The manifest's required policy structure is not valid.
    """
    document, version_spelling = _document(source)
    try:
        cohort = _mapping(document.get("cohort"), "cohort")
        cohort_id = _text(cohort, "cohort-id", "cohort")
        _cohort_ordinals((cohort_id,))
        seed_sets = _seed_sets(cohort)
        if seed_sets[-1].cohorts[0] != cohort_id:
            raise ValueError(
                "seedset manifest cohort-id must name the newest set's first cohort"
            )
        return SeedPolicy(
            version=_version(cohort, version_spelling),
            cohort_id=cohort_id,
            seed_sets=seed_sets,
        )
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error
