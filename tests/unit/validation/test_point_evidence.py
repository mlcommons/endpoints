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

"""Direct tests for the evidence declarations carried by `Point`."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml
from inference_endpoint.validation.point import Point
from inference_endpoint.validation.tree import Node, RuleScopes

pytestmark = pytest.mark.unit


def _load_point(
    root: Path, config_extra: Mapping[str, Any] | None = None
) -> Point:
    """Load one point directly from its three required run artifacts."""
    root.mkdir(parents=True, exist_ok=True)
    config = {"concurrency": "16", "offline": "none", **(config_extra or {})}
    (root / "point.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (root / "system_desc.json").write_text(
        json.dumps({"max_supported_concurrency": "64", "nested": {"raw": True}}),
        encoding="utf-8",
    )
    (root / "result_summary.json").write_text(
        json.dumps({"system_tps": "12.5"}), encoding="utf-8"
    )
    return Point.from_node(Node(RuleScopes.POINT, root))


def test_declared_evidence_projects_without_losing_legacy_numeric_facts(tmp_path):
    nodes_used = [
        {"system_node_ensemble_id": 0, "nodes": 10},
        "malformed entries remain raw",
        17,
        None,
    ]
    dp_shortfall = {
        "dp_actual": 10,
        "dp_formula": 12,
        "reason": "measured shortfall",
    }
    point = _load_point(
        tmp_path,
        {
            "model_name": "model",
            "runtime_settings": {"load_pattern": "fixed_schedule"},
            "dataset": "dataset-v1",
            "seed_set": "seeds-v1",
            "region": "submitters_choice",
            "nodes_used": nodes_used,
            "dp_shortfall": dp_shortfall,
        },
    )

    assert point.offline is None
    assert point.concurrency == 16
    assert point.system_tps == 12.5
    assert point.system_desc["max_supported_concurrency"] == 64
    assert point.system_desc["nested"] == {"raw": True}
    assert point.model_name == "model"
    assert point.load_pattern == "fixed_schedule"
    assert point.dataset == "dataset-v1"
    assert point.seed_set == "seeds-v1"
    assert point.region == "submitters_choice"
    assert point.nodes_used == tuple(nodes_used)
    assert point.dp_shortfall == dp_shortfall


def test_mutable_declaration_containers_do_not_participate_in_point_hashing(tmp_path):
    point = _load_point(
        tmp_path,
        {
            "nodes_used": [{"nodes": [1, 2]}, {"malformed": {"nested": True}}],
            "dp_shortfall": {"components": [{"actual": 1}]},
        },
    )

    assert isinstance(hash(point), int)


@pytest.mark.parametrize("runtime_settings", [None, [], "invalid", {"other": 1}])
def test_missing_or_non_mapping_runtime_settings_use_the_load_pattern_default(
    tmp_path, runtime_settings
):
    point = _load_point(tmp_path, {"runtime_settings": runtime_settings})

    assert point.load_pattern == "concurrency"


def test_an_absent_runtime_block_uses_defaults_and_absent_fact_projection(tmp_path):
    point = _load_point(tmp_path)

    assert point.load_pattern == "concurrency"
    assert point.model_name is None
    assert point.dataset is None
    assert point.seed_set is None
    assert point.region is None
    assert point.nodes_used is None
    assert point.dp_shortfall is None


def test_non_string_declarations_project_to_none(tmp_path):
    point = _load_point(
        tmp_path,
        {
            "model_name": ["not", "a", "name"],
            "runtime_settings": {"load_pattern": 17},
            "dataset": 1,
            "seed_set": {},
            "region": None,
        },
    )

    assert point.model_name is None
    assert point.load_pattern is None
    assert point.dataset is None
    assert point.seed_set is None
    assert point.region is None


def test_null_and_empty_declaration_containers_remain_distinct(tmp_path):
    null_point = _load_point(
        tmp_path / "null", {"nodes_used": None, "dp_shortfall": None}
    )
    empty_point = _load_point(
        tmp_path / "empty", {"nodes_used": [], "dp_shortfall": {}}
    )

    assert null_point.nodes_used is None
    assert null_point.dp_shortfall is None
    assert empty_point.nodes_used == ()
    assert empty_point.dp_shortfall == {}


@pytest.mark.parametrize(
    ("field_name", "value", "diagnosis"),
    [
        ("nodes_used", {"nodes": 1}, "nodes_used needs a list"),
        ("nodes_used", "node-a", "nodes_used needs a list"),
        ("dp_shortfall", [], "dp_shortfall needs a mapping"),
        ("dp_shortfall", 1, "dp_shortfall needs a mapping"),
    ],
)
def test_malformed_non_null_declaration_containers_raise_directly(
    tmp_path, field_name, value, diagnosis
):
    with pytest.raises(ValueError) as caught:
        _load_point(tmp_path, {field_name: value})

    assert str(caught.value) == f"{tmp_path}/point.yaml {diagnosis}"
