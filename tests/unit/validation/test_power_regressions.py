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

"""Regressions for Appendix E power inputs and point normalization."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from inference_endpoint.validation.power import (
    _scale_up_power,
    maximal_engagement_problems,
    nodes_used_problems,
    tps_per_kw_mismatches,
)
from submission_helpers import Run, write_upload

pytestmark = pytest.mark.unit

SYSTEM = ("sys", "model")


def _source(unit: str, value: float) -> dict[str, Any]:
    """One policy-shaped sourced power value."""
    return {
        unit: value,
        "source_type": "vendor_spec",
        "source": "https://docs.nvidia.com/dgx/dgxb300-user-guide/",
    }


E63_POWER: dict[str, Any] = {
    "system_desc_id": "dgx_b300_10node_eth",
    "cooling": "air",
    "node_sets": [
        {
            "node_set_id": 0,
            "system_node_ensemble_id": 0,
            "nodes_provisioned": 10,
            "power_method": "published_system",
            "published_power": _source("value_kw", 14.50),
            "components": {
                "accelerator": {"model": "NVIDIA B300", "count_per_node": 8}
            },
        }
    ],
    "scale_out": {
        "present": True,
        "cabling": "passive",
        "required_bandwidth_tbps": 64.0,
        "nics": {
            "count_per_node": 8,
            "bandwidth_per_nic_gbps": 800,
            "counted": False,
        },
        "switches": [
            {
                "model": "NVIDIA Spectrum SN5610",
                "count": 2,
                "bandwidth_tbps": 51.2,
                "power_per_switch": _source("value_w", 900),
            }
        ],
    },
    "provisioned_power_kw": 146.80,
    "mlc_estimated_power": True,
}


E64_POWER: dict[str, Any] = {
    "cooling": "liquid",
    "node_sets": [
        {
            "node_set_id": 0,
            "system_node_ensemble_id": 0,
            "nodes_provisioned": 5,
            "nodes_in_published_rack": 8,
            "power_method": "node_scaling",
            "published_power": _source("value_kw", 120.0),
        },
        {
            "node_set_id": 1,
            "system_node_ensemble_id": 1,
            "nodes_provisioned": 3,
            "nodes_in_published_rack": 8,
            "power_method": "node_scaling",
            "published_power": _source("value_kw", 96.0),
        },
    ],
    "scale_out": {"present": False},
}


def _e64_node_types() -> list[dict[str, Any]]:
    """Accelerator evidence paired with the policy E.6.4 power node sets."""
    return [
        {
            "system_node_ensemble_id": ensemble,
            "number_of_nodes": nodes,
            "accelerator_info": [{"accelerators_per_node": 8}],
        }
        for ensemble, nodes in ((0, 5), (1, 3))
    ]


def _e64_run(
    *,
    nodes_used: list[dict[str, Any]] | None = None,
    node_types: list[dict[str, Any]] | None = None,
) -> Run:
    """One E.6.4 point engaging 64 accelerators over two node sets."""
    return Run(
        system_tps=1000.0,
        system_desc_extra={
            "tensor_parallel": 8,
            "data_parallel": 8,
            "node_types": _e64_node_types() if node_types is None else node_types,
        },
        config_extra={
            "nodes_used": nodes_used
            if nodes_used is not None
            else [
                {"system_node_ensemble_id": 0, "nodes": 5},
                {"system_node_ensemble_id": 1, "nodes": 3},
            ]
        },
        summary_extra={"system_tps_per_kw": 1.0},
    )


def _pareto(tmp_path: Path, run: Run, power: dict[str, Any]):
    """Write one run and its system power descriptor."""
    root = tmp_path / "upload"
    system_dir = root / "results" / SYSTEM[0]
    system_dir.mkdir(parents=True)
    (system_dir / "system_power.json").write_text(json.dumps(power), encoding="utf-8")
    return write_upload(root, {SYSTEM: [run]}).paretos[0]


def _published_heterogeneous_power() -> dict[str, Any]:
    """Two published node sets plus 20 kW of scale-out switches."""
    return {
        "system_desc_id": "heterogeneous",
        "cooling": "air",
        "node_sets": [
            {
                "node_set_id": 0,
                "system_node_ensemble_id": 0,
                "nodes_provisioned": 10,
                "power_method": "published_system",
                "published_power": _source("value_kw", 8.0),
            },
            {
                "node_set_id": 1,
                "system_node_ensemble_id": 1,
                "nodes_provisioned": 2,
                "power_method": "published_system",
                "published_power": _source("value_kw", 10.0),
            },
        ],
        "scale_out": {
            "present": True,
            "cabling": "passive",
            "required_bandwidth_tbps": 64.0,
            "nics": {
                "count_per_node": 8,
                "bandwidth_per_nic_gbps": 800,
                "counted": False,
            },
            "switches": [
                {
                    "model": "switch",
                    "count": 2,
                    "bandwidth_tbps": 51.2,
                    "power_per_switch": _source("value_w", 10_000),
                }
            ],
        },
        "provisioned_power_kw": 120.0,
        "mlc_estimated_power": False,
    }


def _heterogeneous_run(stored: float) -> Run:
    """Engage one of ten nodes in set zero and both nodes in set one."""
    return Run(
        concurrency=16,
        system_tps=1000.0,
        config_extra={
            "nodes_used": [
                {"system_node_ensemble_id": 0, "nodes": 1},
                {"system_node_ensemble_id": 1, "nodes": 2},
            ]
        },
        summary_extra={"system_tps_per_kw": stored},
    )


class TestAppendixEPowerInputs:
    """Policy descriptors and numeric strings retain their arithmetic meaning."""

    def test_e63_descriptor_accepts_integer_ensemble_ids(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            Run(
                concurrency=16,
                system_tps=1000.0,
                system_desc_extra={"tensor_parallel": 8, "data_parallel": 10},
                config_extra={
                    "nodes_used": [{"system_node_ensemble_id": 0, "nodes": 10}]
                },
                summary_extra={"system_tps_per_kw": 1000.0 / 146.80},
            ),
            deepcopy(E63_POWER),
        )

        derived = pareto.derived()
        assert derived["nodes_used_problems"] == ()
        assert derived["maximal_engagement_problems"] == ()
        assert derived["tps_per_kw_mismatches"] == ()

    def test_numeric_strings_decode_across_policy_power_inputs(self, tmp_path: Path):
        power = deepcopy(E63_POWER)
        power["provisioned_power_kw"] = "146.80"
        node_set = power["node_sets"][0]
        node_set["nodes_provisioned"] = "10"
        node_set["components"]["accelerator"]["count_per_node"] = "8"
        pareto = _pareto(
            tmp_path,
            Run(
                concurrency=16,
                system_tps=1000.0,
                system_desc_extra={"tensor_parallel": "8", "data_parallel": "10"},
                config_extra={
                    "nodes_used": [{"system_node_ensemble_id": "0", "nodes": "10"}]
                },
                summary_extra={"system_tps_per_kw": str(1000.0 / 146.80)},
            ),
            power,
        )

        assert nodes_used_problems(pareto) == ()
        assert maximal_engagement_problems(pareto) == ()
        assert tps_per_kw_mismatches(pareto) == ()

    @pytest.mark.parametrize(
        "value", ["not-a-number", "nan", float("nan"), float("inf"), 0, -1, None]
    )
    def test_present_unusable_provisioned_power_is_a_mismatch(
        self, tmp_path: Path, value: Any
    ):
        power = deepcopy(E63_POWER)
        power["provisioned_power_kw"] = value
        pareto = _pareto(
            tmp_path,
            Run(
                concurrency=16,
                system_tps=1000.0,
                summary_extra={"system_tps_per_kw": 999.0},
            ),
            power,
        )

        mismatches = tps_per_kw_mismatches(pareto)
        assert len(mismatches) == 1
        assert "provisioned_power_kw needs a finite positive number" in mismatches[0]


class TestSharedNodeSetDiagnostics:
    """Descriptor faults are shared, while accelerator checks need engagement."""

    @pytest.mark.parametrize(
        "system_desc_extra",
        [{}, {"disaggregated": True}],
        ids=["no-parallelism", "disaggregated"],
    )
    @pytest.mark.parametrize(
        ("node_set", "expected"),
        [
            ("not-a-block", "node set <unnamed> must be a mapping"),
            (
                {"system_node_ensemble_id": {}, "nodes_provisioned": 1},
                "node set {} needs an integer-compatible ensemble ID",
            ),
            (
                {"system_node_ensemble_id": 0, "nodes_provisioned": 0},
                "node set 0 needs positive integer nodes_provisioned",
            ),
        ],
        ids=["container", "ensemble", "node-count"],
    )
    def test_structural_faults_do_not_require_engagement(
        self,
        tmp_path: Path,
        node_set: Any,
        expected: str,
        system_desc_extra: dict[str, Any],
    ):
        power = deepcopy(E63_POWER)
        power["node_sets"] = [node_set]
        pareto = _pareto(
            tmp_path,
            Run(concurrency=16, system_desc_extra=system_desc_extra),
            power,
        )

        assert nodes_used_problems(pareto) == (expected,)
        assert maximal_engagement_problems(pareto) == (expected,)

    @pytest.mark.parametrize(
        "system_desc_extra",
        [{}, {"disaggregated": True}, {"disaggregated": 2}],
        ids=["no-parallelism", "disaggregated", "numeric-disaggregated"],
    )
    def test_published_sets_do_not_require_accelerators_without_engagement(
        self, tmp_path: Path, system_desc_extra: dict[str, Any]
    ):
        power = deepcopy(E63_POWER)
        del power["node_sets"][0]["components"]
        pareto = _pareto(
            tmp_path,
            Run(concurrency=16, system_desc_extra=system_desc_extra),
            power,
        )

        assert nodes_used_problems(pareto) == ()
        assert maximal_engagement_problems(pareto) == ()

    @pytest.mark.parametrize(
        "node_sets", [None, [], "not-a-list"], ids=["missing", "empty", "unusable"]
    )
    def test_valid_engagement_requires_node_sets(self, tmp_path: Path, node_sets: Any):
        power = deepcopy(E63_POWER)
        if node_sets is None:
            del power["node_sets"]
        else:
            power["node_sets"] = node_sets
        pareto = _pareto(
            tmp_path,
            Run(concurrency=16, system_desc_extra={"data_parallel": 1}),
            power,
        )

        assert maximal_engagement_problems(pareto) == (
            "system_power.json needs at least one node set to derive A_provisioned",
        )

    @pytest.mark.parametrize(
        "system_desc_extra",
        [{}, {"disaggregated": True}],
        ids=["no-parallelism", "disaggregated"],
    )
    def test_missing_sets_stay_irrelevant_without_engagement(
        self, tmp_path: Path, system_desc_extra: dict[str, Any]
    ):
        power = deepcopy(E63_POWER)
        del power["node_sets"]
        pareto = _pareto(
            tmp_path,
            Run(concurrency=16, system_desc_extra=system_desc_extra),
            power,
        )

        assert nodes_used_problems(pareto) == ()
        assert maximal_engagement_problems(pareto) == ()

    @pytest.mark.parametrize(
        ("ensembles", "expected"),
        [
            ((0, 0), ("node set 0 is declared twice",)),
            ((0, 1), ()),
        ],
        ids=["duplicate", "distinct"],
    )
    def test_no_allocation_engagement_requires_unique_ensemble_ids(
        self, tmp_path: Path, ensembles: tuple[int, int], expected: tuple[str, ...]
    ):
        power = deepcopy(E63_POWER)
        power["node_sets"] = [
            {
                "system_node_ensemble_id": ensemble,
                "nodes_provisioned": 1,
                "components": {"accelerator": {"count_per_node": 8}},
            }
            for ensemble in ensembles
        ]
        pareto = _pareto(
            tmp_path,
            Run(concurrency=16, system_desc_extra={"data_parallel": 16}),
            power,
        )

        assert nodes_used_problems(pareto) == expected
        assert maximal_engagement_problems(pareto) == expected


class TestHeterogeneousPointPower:
    """Per-set evidence and switch scaling replace aggregate-fraction shortcuts."""

    def test_published_sets_and_switches_use_the_policy_formula(self, tmp_path: Path):
        # Set power is 80 kW and 20 kW. Engaged nodes contribute 8 + 20 kW.
        # The shared 20 kW switch term contributes 20 * 3/12 = 5 kW.
        pareto = _pareto(
            tmp_path,
            _heterogeneous_run(1000.0 / 33.0),
            _published_heterogeneous_power(),
        )

        assert tps_per_kw_mismatches(pareto) == ()

    def test_total_power_times_largest_fraction_is_rejected(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            _heterogeneous_run(1000.0 / 120.0),
            _published_heterogeneous_power(),
        )

        mismatches = tps_per_kw_mismatches(pareto)
        assert len(mismatches) == 1
        assert "/ 33.00 kW" in mismatches[0]

    def test_missing_per_set_power_is_not_approximated(self, tmp_path: Path):
        power = _published_heterogeneous_power()
        del power["node_sets"][0]["published_power"]
        pareto = _pareto(tmp_path, _heterogeneous_run(1000.0 / 33.0), power)

        mismatches = tps_per_kw_mismatches(pareto)
        assert len(mismatches) == 1
        assert "point_power_kw" in mismatches[0]
        assert "published_power" in mismatches[0]

    def test_full_engagement_does_not_decode_unused_per_set_power(self, tmp_path: Path):
        power = _published_heterogeneous_power()
        for node_set in power["node_sets"]:
            del node_set["published_power"]
        del power["scale_out"]
        run = Run(
            concurrency=16,
            system_tps=1000.0,
            config_extra={
                "nodes_used": [
                    {"system_node_ensemble_id": 0, "nodes": 10},
                    {"system_node_ensemble_id": 1, "nodes": 2},
                ]
            },
            summary_extra={"system_tps_per_kw": 1000.0 / 120.0},
        )
        pareto = _pareto(tmp_path, run, power)

        assert tps_per_kw_mismatches(pareto) == ()

    def test_empty_heterogeneous_allocation_has_zero_power(self, tmp_path: Path):
        run = Run(
            concurrency=16,
            system_tps=1000.0,
            config_extra={"nodes_used": []},
            summary_extra={"system_tps_per_kw": 1000.0 / 120.0},
        )
        pareto = _pareto(tmp_path, run, _published_heterogeneous_power())

        assert tps_per_kw_mismatches(pareto) == (
            "c16: point_power_kw must be finite and positive",
        )

    def test_rack_power_scales_by_provisioned_and_engaged_nodes(self, tmp_path: Path):
        power = _published_heterogeneous_power()
        power["node_sets"][0] |= {
            "power_method": "node_scaling",
            "published_power": _source("value_kw", 80.0),
            "nodes_in_published_rack": 10,
        }
        pareto = _pareto(tmp_path, _heterogeneous_run(1000.0 / 33.0), power)

        assert tps_per_kw_mismatches(pareto) == ()

    def test_counted_nics_scale_with_each_node_set(self, tmp_path: Path):
        power = _published_heterogeneous_power()
        power["scale_out"]["nics"] = {
            "count_per_node": 2,
            "tdp_per_nic": _source("value_w", 500),
            "counted": True,
        }
        power["provisioned_power_kw"] = 138.0
        # Two 500 W NICs plus air cooling add 1.5 kW per node. The denominator
        # is 95 * 1/10 + 23 * 2/2 + 20 * 3/12 = 37.5 kW.
        pareto = _pareto(tmp_path, _heterogeneous_run(1000.0 / 37.5), power)

        assert tps_per_kw_mismatches(pareto) == ()


def _component_power(scale_up: dict[str, Any]) -> dict[str, Any]:
    """Two component-sum node sets with the requested scale-up method."""
    provisioned = {"none": 112.50, "declared": 127.50, "bandwidth": 172.50}[
        scale_up["kind"]
    ]
    first_network: dict[str, Any]
    if scale_up["kind"] == "none":
        first_network = {"method": "none"}
    elif scale_up["kind"] == "declared":
        first_network = {
            "method": "declared_tdp",
            "switch_count": 2,
            "tdp_per_switch": _source("value_w", 500),
        }
    else:
        first_network = {
            "method": "bandwidth_estimate",
            "aggregate_bandwidth_tbps": 2.0,
            "energy_per_bit_pj": _source("value_pj", 250),
        }
    return {
        "system_desc_id": "component-heterogeneous",
        "cooling": "air",
        "node_sets": [
            {
                "node_set_id": 0,
                "system_node_ensemble_id": 0,
                "nodes_provisioned": 10,
                "power_method": "component_sum",
                "components": {
                    "cpu": {
                        "count_per_node": 1,
                        "tdp_per_unit": _source("value_w", 1000),
                    },
                    "accelerator": {
                        "count_per_node": 4,
                        "tdp_per_unit": _source("value_w", 1500),
                    },
                    "scale_up_network": first_network,
                },
            },
            {
                "node_set_id": 1,
                "system_node_ensemble_id": 1,
                "nodes_provisioned": 2,
                "power_method": "component_sum",
                "components": {
                    "cpu": {
                        "count_per_node": 1,
                        "tdp_per_unit": _source("value_w", 500),
                    },
                    "accelerator": {
                        "count_per_node": 4,
                        "tdp_per_unit": _source("value_w", 500),
                    },
                    "scale_up_network": {"method": "none"},
                },
            },
        ],
        "scale_out": {"present": False},
        "provisioned_power_kw": provisioned,
        "mlc_estimated_power": False,
    }


@pytest.mark.parametrize(
    ("scale_up", "kw"),
    [
        ({"kind": "none"}, 18.0),
        ({"kind": "declared"}, 19.5),
        ({"kind": "bandwidth"}, 24.0),
    ],
    ids=["no-network", "declared-tdp", "bandwidth-estimate"],
)
def test_component_power_and_scale_up_units(
    tmp_path: Path, scale_up: dict[str, Any], kw: float
):
    """Component watts, network units, and cooling produce exact kW totals."""
    pareto = _pareto(
        tmp_path,
        _heterogeneous_run(1000.0 / kw),
        _component_power(scale_up),
    )

    assert tps_per_kw_mismatches(pareto) == ()


def test_combined_cpu_accelerator_uses_node_level_watts(tmp_path: Path):
    """A combined component value needs no separate unit counts."""
    power = _component_power({"kind": "none"})
    power["node_sets"][0]["components"] = {
        "combined_cpu_accelerator": _source("value_w", 7000),
        "scale_up_network": {"method": "none"},
    }
    pareto = _pareto(tmp_path, _heterogeneous_run(1000.0 / 18.0), power)

    assert tps_per_kw_mismatches(pareto) == ()


def test_mixed_node_types_cap_from_the_declared_accelerator_allocation(tmp_path: Path):
    """Each engaged set uses its own accelerators-per-node ceiling."""
    power = {
        "system_desc_id": "mixed-accelerators",
        "cooling": "air",
        "node_sets": [
            {
                "system_node_ensemble_id": 0,
                "nodes_provisioned": 10,
                "power_method": "published_system",
                "published_power": _source("value_kw", 2.0),
                "components": {"accelerator": {"count_per_node": 4}},
            },
            {
                "system_node_ensemble_id": 1,
                "nodes_provisioned": 4,
                "power_method": "published_system",
                "published_power": _source("value_kw", 4.0),
                "components": {"accelerator": {"count_per_node": 8}},
            },
        ],
        "scale_out": {"present": False},
        "provisioned_power_kw": 36.0,
    }

    def run(stored: float) -> Run:
        return Run(
            system_tps=1000.0,
            system_desc_extra={"tensor_parallel": 16, "data_parallel": 4},
            config_extra={
                "nodes_used": [
                    {"system_node_ensemble_id": 0, "nodes": 10},
                    {"system_node_ensemble_id": 1, "nodes": 4},
                ]
            },
            summary_extra={"system_tps_per_kw": stored},
        )

    # A_used = 64 consumes all 40 accelerators in set zero, then 24 in set one.
    # Set one therefore engages three nodes: 20 + 4 * 3 = 32 kW, not 36 kW.
    wrong = _pareto(tmp_path / "wrong", run(1000.0 / 36.0), power)
    correct = _pareto(tmp_path / "correct", run(1000.0 / 32.0), power)

    mismatches = tps_per_kw_mismatches(wrong)
    assert len(mismatches) == 1
    assert "against 31.2500" in mismatches[0]
    assert "/ 32.00 kW" in mismatches[0]
    assert tps_per_kw_mismatches(correct) == ()
    assert nodes_used_problems(wrong) == ()
    assert maximal_engagement_problems(wrong) == ()


def test_aggregate_bandwidth_converts_bytes_to_bits_before_energy(tmp_path: Path):
    """14.4 TB/s at 5 pJ/bit costs 576 W before cooling, not 72 W."""
    power = _component_power({"kind": "bandwidth"})
    power["node_sets"][0]["components"]["scale_up_network"] = {
        "method": "bandwidth_estimate",
        "aggregate_bandwidth_tbps": 14.4,
        "energy_per_bit_pj": _source("value_pj", 5),
    }
    power["provisioned_power_kw"] = 121.14
    # The old 72 W result gives 18.108 kW and accepts this stored value.
    # Correct arithmetic gives 11.364 + 7.5 = 18.864 kW, rounded to 18.86.
    pareto = _pareto(tmp_path, _heterogeneous_run(1000.0 / 18.108), power)

    mismatches = tps_per_kw_mismatches(pareto)
    assert len(mismatches) == 1
    assert f"against {1000.0 / 18.86:.4f}" in mismatches[0]
    assert "/ 18.86 kW" in mismatches[0]


def test_bandwidth_energy_scales_before_large_bit_energy_products(tmp_path: Path):
    """Small bandwidth keeps large finite energy values in point power."""
    power = _component_power({"kind": "bandwidth"})
    power["node_sets"][0]["components"]["scale_up_network"] = {
        "method": "bandwidth_estimate",
        "aggregate_bandwidth_tbps": 1e-9,
        "energy_per_bit_pj": _source("value_pj", 1e308),
    }
    # Scale-up power is 8e296 kW. Air cooling makes the engaged point power
    # 1.2e297 kW because the other finite terms are below float resolution.
    expected_kw = 8e296 * 1.5
    pareto = _pareto(
        tmp_path,
        _heterogeneous_run(1000.0 / expected_kw),
        power,
    )

    assert tps_per_kw_mismatches(pareto) == ()


def test_bandwidth_conversion_preserves_tiny_energy_with_large_bandwidth():
    """Conversion does not erase a tiny positive finite energy value."""
    minimum = math.ulp(0.0)
    power = _scale_up_power(
        {
            "scale_up_network": {
                "method": "bandwidth_estimate",
                "aggregate_bandwidth_tbps": 1e308,
                "energy_per_bit_pj": _source("value_pj", minimum),
            }
        }
    )

    assert power == pytest.approx(minimum * 1e308 * 8 / 1000, rel=1e-6)


def test_large_rack_power_does_not_overflow_before_node_scaling(tmp_path: Path):
    """Per-node rack power cancels provisioning before point engagement."""
    power = {
        "system_desc_id": "large-rack",
        "cooling": "air",
        "node_sets": [
            {
                "system_node_ensemble_id": 0,
                "nodes_provisioned": 2,
                "nodes_in_published_rack": 3,
                "power_method": "node_scaling",
                "published_power": _source("value_kw", 1e308),
            },
            {
                "system_node_ensemble_id": 1,
                "nodes_provisioned": 1,
                "power_method": "published_system",
                "published_power": _source("value_kw", 1.0),
            },
        ],
        "scale_out": {"present": False},
        "provisioned_power_kw": 1e308,
    }
    run = Run(
        system_tps=1.0,
        config_extra={"nodes_used": [{"system_node_ensemble_id": 0, "nodes": 1}]},
        summary_extra={"system_tps_per_kw": 1.0 / (1e308 / 3)},
    )
    pareto = _pareto(tmp_path, run, power)

    assert tps_per_kw_mismatches(pareto) == ()


@pytest.mark.parametrize("declaration", [True, 2], ids=["legacy-bool", "policy-int"])
def test_disaggregation_above_one_skips_replica_engagement(
    tmp_path: Path, declaration: Any
):
    power = deepcopy(E63_POWER)
    del power["node_sets"]
    pareto = _pareto(
        tmp_path,
        Run(system_desc_extra={"disaggregated": declaration}),
        power,
    )

    assert maximal_engagement_problems(pareto) == ()


@pytest.mark.parametrize(
    "declaration", [False, 0, 1, float("nan"), float("inf"), "not-a-number"]
)
def test_only_finite_disaggregation_above_one_gets_the_exemption(
    tmp_path: Path, declaration: Any
):
    power = deepcopy(E63_POWER)
    del power["node_sets"]
    pareto = _pareto(
        tmp_path,
        Run(system_desc_extra={"disaggregated": declaration}),
        power,
    )

    assert maximal_engagement_problems(pareto) == (
        "system_power.json needs at least one node set to derive A_provisioned",
    )


def test_component_watts_convert_to_kw_before_large_count_products(tmp_path: Path):
    power = {
        "system_desc_id": "large-components",
        "cooling": "air",
        "node_sets": [
            {
                "system_node_ensemble_id": 0,
                "nodes_provisioned": 2,
                "power_method": "component_sum",
                "components": {
                    "cpu": {
                        "count_per_node": 2,
                        "tdp_per_unit": _source("value_w", 1e308),
                    },
                    "accelerator": {
                        "count_per_node": 1,
                        "tdp_per_unit": _source("value_w", 1),
                    },
                    "scale_up_network": {"method": "none"},
                },
            },
            {
                "system_node_ensemble_id": 1,
                "nodes_provisioned": 1,
                "power_method": "published_system",
                "published_power": _source("value_kw", 1.0),
            },
        ],
        "scale_out": {"present": False},
        "provisioned_power_kw": 1e308,
    }
    expected_kw = 3e305
    run = Run(
        system_tps=1.0,
        config_extra={"nodes_used": [{"system_node_ensemble_id": 0, "nodes": 1}]},
        summary_extra={"system_tps_per_kw": 1.0 / expected_kw},
    )
    pareto = _pareto(tmp_path, run, power)

    assert tps_per_kw_mismatches(pareto) == ()


def test_scale_out_watts_convert_before_large_switch_and_nic_products(
    tmp_path: Path,
):
    power = {
        "system_desc_id": "large-scale-out",
        "cooling": "air",
        "node_sets": [
            {
                "system_node_ensemble_id": 0,
                "nodes_provisioned": 2,
                "power_method": "published_system",
                "published_power": _source("value_kw", 1.0),
            },
            {
                "system_node_ensemble_id": 1,
                "nodes_provisioned": 1,
                "power_method": "published_system",
                "published_power": _source("value_kw", 1.0),
            },
        ],
        "scale_out": {
            "present": True,
            "switches": [
                {
                    "count": 2,
                    "power_per_switch": _source("value_w", 1e308),
                }
            ],
            "nics": {
                "counted": True,
                "count_per_node": 2,
                "tdp_per_nic": _source("value_w", 1e308),
            },
        },
        "provisioned_power_kw": 1e308,
    }
    expected_kw = 3e305 + 2e305 / 3 + 1
    run = Run(
        system_tps=1.0,
        config_extra={"nodes_used": [{"system_node_ensemble_id": 0, "nodes": 1}]},
        summary_extra={"system_tps_per_kw": 1.0 / expected_kw},
    )
    pareto = _pareto(tmp_path, run, power)

    assert tps_per_kw_mismatches(pareto) == ()


def test_computed_power_supplies_a_missing_legacy_total(tmp_path: Path):
    power = _component_power({"kind": "none"})
    del power["provisioned_power_kw"]
    # The two sets contribute (1 + 6) * 1.5 * 10 + (.5 + 2) * 1.5 * 2
    # kW: 10.5 kW per first node and 3.75 kW per second node.
    pareto = _pareto(
        tmp_path,
        Run(system_tps=1000.0, summary_extra={"system_tps_per_kw": 1.0}),
        power,
    )

    assert tps_per_kw_mismatches(pareto) == (
        "c16: system_tps_per_kw 1.0 against 8.8889 (system_tps 1000.0 / 112.50 kW)",
    )


def test_sourced_provisioned_power_governs_component_sum(tmp_path: Path):
    power = _component_power({"kind": "declared"})
    power["declared_provisioned_power"] = _source("value_kw", 14.5)
    pareto = _pareto(
        tmp_path,
        Run(
            system_tps=1000.0,
            summary_extra={"system_tps_per_kw": 1000.0 / 14.5},
        ),
        power,
    )

    assert tps_per_kw_mismatches(pareto) == ()


def test_e64_node_types_supply_capacity_and_derive_power(tmp_path: Path):
    pareto = _pareto(tmp_path, _e64_run(), deepcopy(E64_POWER))

    assert nodes_used_problems(pareto) == ()
    assert maximal_engagement_problems(pareto) == ()
    # Full engagement is 5 * 120 / 8 + 3 * 96 / 8 = 111 kW.
    mismatches = tps_per_kw_mismatches(pareto)
    assert len(mismatches) == 1
    assert "/ 111.00 kW" in mismatches[0]


def test_e64_capacity_still_limits_engagement(tmp_path: Path):
    pareto = _pareto(
        tmp_path,
        _e64_run(
            nodes_used=[
                {"system_node_ensemble_id": 0, "nodes": 1},
                {"system_node_ensemble_id": 1, "nodes": 1},
            ]
        ),
        deepcopy(E64_POWER),
    )

    assert nodes_used_problems(pareto) == (
        "c16: 16 engaged accelerators cannot hold DP 8 x replica 8 = 64",
    )


def test_missing_node_type_names_only_accelerator_evidence(tmp_path: Path):
    pareto = _pareto(
        tmp_path,
        _e64_run(node_types=_e64_node_types()[:1]),
        deepcopy(E64_POWER),
    )

    expected = ("node set 1 needs positive integer accelerators_per_node",)
    assert nodes_used_problems(pareto) == expected
    assert maximal_engagement_problems(pareto) == expected


def test_component_and_node_type_counts_are_cross_checked(tmp_path: Path):
    power = deepcopy(E64_POWER)
    power["node_sets"][0]["components"] = {"accelerator": {"count_per_node": 4}}
    pareto = _pareto(tmp_path, _e64_run(), power)

    expected = (
        "node set 0 accelerators_per_node 4 does not match system_desc.node_types 8",
    )
    assert nodes_used_problems(pareto) == expected


def test_node_type_count_disagreement_is_reported(tmp_path: Path):
    power = deepcopy(E64_POWER)
    pareto = _pareto(
        tmp_path,
        _e64_run(
            node_types=[
                {
                    "system_node_ensemble_id": 0,
                    "number_of_nodes": 4,
                    "accelerator_info": [{"accelerators_per_node": 8}],
                },
                *_e64_node_types()[1:],
            ]
        ),
        power,
    )

    assert (
        "node set 0 nodes_provisioned 5 does not match system_desc.node_types 4"
        in nodes_used_problems(pareto)
    )


@pytest.mark.parametrize(
    ("bandwidth", "energy", "expected"),
    [(0.75, 5.0, 0.03), (1e300, 1e-2, 8e295)],
    ids=["sub-TB/s", "finite-overflow-boundary"],
)
def test_bandwidth_arithmetic_preserves_order_of_operations(
    bandwidth: float, energy: float, expected: float
):
    assert _scale_up_power(
        {
            "scale_up_network": {
                "method": "bandwidth_estimate",
                "aggregate_bandwidth_tbps": bandwidth,
                "energy_per_bit_pj": _source("value_pj", energy),
            }
        }
    ) == pytest.approx(expected)
