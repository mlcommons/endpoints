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

"""
TODO: PoC only, subject to change!
Ruleset registry for benchmark competitions.

This module provides a central registry for discovering and loading rulesets
by name or version. This allows configs to reference rulesets by string
(e.g., "mlperf-inference-v5.1") and get the actual ruleset instance.

Note: Uses string forward references for type hints to avoid circular imports.
"""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING

from .rulesets.mlcommons.rules import ALL_ROUNDS as mlcommons_rounds
from .rulesets.mlcommons.rules import CURRENT as mlcommons_current
from .rulesets.mlcommons.rules import EDGE_CURRENT as mlcommons_edge_current
from .rulesets.mlcommons.rules import (
    current_endpoint_ruleset as mlcommons_current_endpoint,
)
from .rulesets.mlcommons.rules import endpoint_rulesets as mlcommons_endpoint_rulesets
from .seed_policy import _PUBLISHED_REGISTRY_VERSIONS

if TYPE_CHECKING:
    from .ruleset_base import BenchmarkSuiteRuleset

# Stable endpoint identities are discoverable without materializing their rulesets.
_MLCOMMONS_ENDPOINT_NAMES = (
    *(
        f"mlperf-endpoints-v{version}-{cohort}-{seed_set}"
        for (seed_set, cohort), version in _PUBLISHED_REGISTRY_VERSIONS.items()
    ),
    "mlperf-endpoints-current",
)

# Global ruleset registry
_RULESET_REGISTRY: dict[str, BenchmarkSuiteRuleset] = {}
_MLCOMMONS_ENDPOINT_LOCK = Lock()


def register_ruleset(name: str, ruleset: BenchmarkSuiteRuleset) -> None:
    """Register a ruleset in the global registry.

    Args:
        name: Unique name/version identifier (e.g., "mlperf-inference-v5.1")
        ruleset: The ruleset instance to register

    Raises:
        ValueError: If ``name`` is already registered or names an official
            endpoint. Endpoint identities are reserved before their policy-backed
            rulesets load.
    """
    _ensure_mlcommons_registered()
    if name in _RULESET_REGISTRY or name in _MLCOMMONS_ENDPOINT_NAMES:
        raise ValueError(f"Ruleset {name!r} is already registered")
    _RULESET_REGISTRY[name] = ruleset


def get_ruleset(name: str) -> BenchmarkSuiteRuleset:
    """Get a ruleset by name from the registry.

    Args:
        name: Ruleset name/version identifier

    Returns:
        The registered ruleset instance

    Raises:
        FileNotFoundError: If an endpoint ruleset requires its pinned seed
            policy and the manifest file is unavailable.
        KeyError: If ruleset not found in registry
    """
    _ensure_mlcommons_registered()
    # A future seed set uses the policy's global version until its stable
    # registry version is published above. It still needs the lazy lookup.
    if name not in _RULESET_REGISTRY and (
        name in _MLCOMMONS_ENDPOINT_NAMES or name.startswith("mlperf-endpoints-v")
    ):
        _ensure_mlcommons_endpoints_registered()
    if name not in _RULESET_REGISTRY:
        available = list_rulesets()
        raise KeyError(
            f"Ruleset '{name}' not found in registry. Available: {available}"
        )
    return _RULESET_REGISTRY[name]


def list_rulesets() -> list[str]:
    """List all registered and policy-independent built-in names.

    Returns:
        List of ruleset name/version identifiers
    """
    _ensure_mlcommons_registered()
    names = list(_RULESET_REGISTRY)
    names.extend(
        name for name in _MLCOMMONS_ENDPOINT_NAMES if name not in _RULESET_REGISTRY
    )
    return names


# Auto-register MLCommons rulesets that do not depend on the endpoint policy.
def _auto_register_mlcommons() -> None:
    """Register the built-in inference and edge rulesets once."""
    for ruleset in mlcommons_rounds:
        _RULESET_REGISTRY.setdefault(f"mlperf-inference-{ruleset.version}", ruleset)
    _RULESET_REGISTRY.setdefault("mlcommons-current", mlcommons_current)
    _RULESET_REGISTRY.setdefault(
        f"mlperf-{mlcommons_edge_current.version}", mlcommons_edge_current
    )
    _RULESET_REGISTRY.setdefault("mlperf-edge-current", mlcommons_edge_current)


def _register_mlcommons_endpoint(name: str, ruleset: BenchmarkSuiteRuleset) -> None:
    """Register a resolved endpoint unless a different value owns its name."""
    if name in _RULESET_REGISTRY and _RULESET_REGISTRY[name] is not ruleset:
        raise ValueError(f"Ruleset {name!r} is already registered")
    _RULESET_REGISTRY[name] = ruleset


def _auto_register_mlcommons_endpoints() -> None:
    """Resolve and register endpoint seed sets only for an endpoint name lookup."""
    with _MLCOMMONS_ENDPOINT_LOCK:
        # Publish the current alias only after the whole group is registered.
        # Other endpoint lookups then bypass this cold path without the lock.
        if "mlperf-endpoints-current" in _RULESET_REGISTRY:
            return
        for ruleset in mlcommons_endpoint_rulesets():
            _register_mlcommons_endpoint(f"mlperf-{ruleset.version}", ruleset)
        _register_mlcommons_endpoint(
            "mlperf-endpoints-current", mlcommons_current_endpoint()
        )


def _ensure_mlcommons_registered() -> None:
    """Load the policy-independent built-ins before a public registry operation."""
    if "mlcommons-current" not in _RULESET_REGISTRY:
        _auto_register_mlcommons()


def _ensure_mlcommons_endpoints_registered() -> None:
    """Load endpoint rulesets lazily, preserving a fail-clear missing-policy error."""
    if "mlperf-endpoints-current" not in _RULESET_REGISTRY:
        _auto_register_mlcommons_endpoints()
