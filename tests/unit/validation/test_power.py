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

"""Contract tests for point engagement and power normalization."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from inference_endpoint.validation.power import (
    maximal_engagement_problems,
    nodes_used_problems,
    tps_per_kw_mismatches,
)
from submission_helpers import Run, write_upload

pytestmark = pytest.mark.unit

SYSTEM = ("sys", "model")


def _pareto(
    tmp_path: Path,
    runs: Sequence[Run],
    *,
    power: Mapping[str, Any] | None = None,
):
    """Write one upload with optional system power evidence."""
    root = tmp_path / "upload"
    if power is not None:
        system_dir = root / "results" / SYSTEM[0]
        system_dir.mkdir(parents=True)
        (system_dir / "system_power.json").write_text(
            json.dumps(power), encoding="utf-8"
        )
    return write_upload(root, {SYSTEM: runs}).paretos[0]


def _legacy_power(*, nodes: int = 4, accelerators: int | None = 8):
    """One legacy-shaped homogeneous power descriptor."""
    node_set: dict[str, Any] = {
        "system_node_ensemble_id": "ensemble-a",
        "nodes": nodes,
    }
    if accelerators is not None:
        node_set["accelerators_per_node"] = accelerators
    return {"provisioned_power_kw": 100.0, "node_sets": [node_set]}


def _legacy_split(nodes: int) -> dict[str, list[dict[str, Any]]]:
    """One legacy-shaped point engagement allocation."""
    return {"nodes_used": [{"system_node_ensemble_id": "ensemble-a", "nodes": nodes}]}


class TestEngagedNodePower:
    """Engaged-node and full-capacity denominators stay independent."""

    def test_homogeneous_fraction_rounds_only_the_final_kw(self, tmp_path: Path):
        power = _legacy_power(nodes=18)
        power["provisioned_power_kw"] = 152.10
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_tps=6000.0,
                    config_extra=_legacy_split(16),
                    summary_extra={"system_tps_per_kw": 6000.0 / 135.20},
                )
            ],
            power=power,
        )

        assert tps_per_kw_mismatches(pareto) == ()

    @pytest.mark.parametrize(
        ("system_tps", "stored"),
        [(6.0, 0.1), (1.0, 0.0)],
        ids=["rounds-up", "rounds-to-zero"],
    )
    def test_one_decimal_efficiency_accepts_correct_small_reports(
        self, tmp_path: Path, system_tps: float, stored: float
    ):
        """One-decimal reporting accepts 0.06 as 0.1 and 0.01 as 0.0."""
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_tps=system_tps,
                    summary_extra={"system_tps_per_kw": stored},
                )
            ],
            power=_legacy_power(accelerators=None),
        )

        assert tps_per_kw_mismatches(pareto) == ()

    def test_one_decimal_efficiency_rejects_incorrect_small_report(
        self, tmp_path: Path
    ):
        """A nonzero value that is not the rounded result stays a mismatch."""
        pareto = _pareto(
            tmp_path,
            [Run(system_tps=6.0, summary_extra={"system_tps_per_kw": 0.2})],
            power=_legacy_power(accelerators=None),
        )

        assert tps_per_kw_mismatches(pareto) == (
            "c16: system_tps_per_kw 0.2 against 0.0600 (system_tps 6.0 / 100.00 kW)",
        )

    def test_parallelism_caps_declared_over_allocation(self, tmp_path: Path):
        power = _legacy_power(nodes=18, accelerators=4)
        power["provisioned_power_kw"] = 152.10
        runs = [
            Run(
                concurrency=concurrency,
                system_tps=6000.0,
                system_desc_extra={"tensor_parallel": 16, "data_parallel": 4},
                config_extra=_legacy_split(18),
                summary_extra={"system_tps_per_kw": stored},
            )
            for concurrency, stored in ((16, 39.4), (32, 6000.0 / 135.20))
        ]
        pareto = _pareto(tmp_path, runs, power=power)

        # TP 16 x DP 4 engages 64 accelerators, hence 16 of the four-accelerator
        # nodes. The declared 18 nodes cannot charge the stranded two nodes.
        assert tps_per_kw_mismatches(pareto) == (
            "c16: system_tps_per_kw 39.4 against 44.3787 "
            "(system_tps 6000.0 / 135.20 kW)",
        )
        assert nodes_used_problems(pareto) == ()
        assert maximal_engagement_problems(pareto) == ()

    def test_missing_accelerators_do_not_change_a_partial_power_fraction(
        self, tmp_path: Path
    ):
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_tps=1000.0,
                    config_extra=_legacy_split(2),
                    summary_extra={"system_tps_per_kw": 25.0},
                )
            ],
            power=_legacy_power(accelerators=None),
        )

        assert tps_per_kw_mismatches(pareto) == (
            "c16: system_tps_per_kw 25.0 against 20.0000 "
            "(system_tps 1000.0 / 50.00 kW)",
        )

    @pytest.mark.parametrize("stored", [10.0, 20.0])
    def test_lazy_power_derivation_uses_full_provisioned_power(
        self, tmp_path: Path, stored: float
    ):
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_tps=1000.0,
                    summary_extra={"system_tps_per_kw": stored},
                )
            ],
            power=_legacy_power(accelerators=None),
        )

        mismatches = pareto.derived()["tps_per_kw_mismatches"]
        if stored == 10.0:
            assert mismatches == ()
        else:
            assert mismatches == (
                "c16: system_tps_per_kw 20.0 against 10.0000 "
                "(system_tps 1000.0 / 100.00 kW)",
            )

    @pytest.mark.parametrize("nodes", [None, "many", 0])
    def test_invalid_provisioned_nodes_cannot_disappear_from_the_denominator(
        self, tmp_path: Path, nodes: Any
    ):
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_tps=1000.0,
                    config_extra={"nodes_used": []},
                    summary_extra={"system_tps_per_kw": 10.0},
                )
            ],
            power=_legacy_power()
            | {
                "node_sets": [{"system_node_ensemble_id": "ensemble-a", "nodes": nodes}]
            },
        )

        assert tps_per_kw_mismatches(pareto) == (
            "c16: point_power_kw node set ensemble-a needs positive integer nodes "
            "and accelerators_per_node",
        )

    def test_explicit_empty_allocation_engages_no_power(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_tps=1000.0,
                    config_extra={"nodes_used": []},
                    summary_extra={"system_tps_per_kw": 10.0},
                )
            ],
            power=_legacy_power(),
        )

        assert tps_per_kw_mismatches(pareto) == (
            "c16: point_power_kw rounds to zero at 1000.0 system_tps",
        )

    def test_omitted_allocation_preserves_full_engagement(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_desc_extra={"tensor_parallel": 2, "data_parallel": 8},
                    summary_extra={"system_tps_per_kw": 0.01},
                )
            ],
            power=_legacy_power(nodes=2),
        )

        assert pareto.points[0].nodes_used is None
        assert nodes_used_problems(pareto) == ()
        assert maximal_engagement_problems(pareto) == ()

    def test_explicit_empty_allocation_engages_no_accelerator_capacity(
        self, tmp_path: Path
    ):
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_desc_extra={"tensor_parallel": 8, "data_parallel": 10},
                    config_extra={"nodes_used": []},
                )
            ],
            power=_legacy_power(nodes=10),
        )

        assert nodes_used_problems(pareto) == (
            "c16: 0 engaged accelerators cannot hold DP 10 x replica 8 = 80",
        )

    def test_partial_allocation_gives_omitted_sets_no_capacity(self, tmp_path: Path):
        power = {
            "provisioned_power_kw": 100.0,
            "node_sets": [
                {
                    "system_node_ensemble_id": f"ensemble-{name}",
                    "nodes": 4,
                    "accelerators_per_node": 8,
                }
                for name in ("a", "b")
            ],
        }
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_desc_extra={"data_parallel": 64},
                    config_extra={
                        "nodes_used": [
                            {"system_node_ensemble_id": "ensemble-a", "nodes": 4}
                        ]
                    },
                )
            ],
            power=power,
        )

        assert nodes_used_problems(pareto) == (
            "c16: 32 engaged accelerators cannot hold DP 64 x replica 1 = 64",
        )


class TestNodeDeclarations:
    """Malformed declarations and invalid parallelism remain visible."""

    @pytest.mark.parametrize(
        ("entries", "expected"),
        [
            (["not-a-block"], "c16: nodes_used entry is no block"),
            (
                [{"system_node_ensemble_id": "ensemble-z", "nodes": 1}],
                "c16: ensemble-z names 0 node sets",
            ),
            (
                [{"system_node_ensemble_id": "ensemble-a", "nodes": 9}],
                "c16: ensemble-a engages 9 of 4 nodes",
            ),
            (
                [{"system_node_ensemble_id": "ensemble-a", "nodes": 0}],
                "c16: ensemble-a engages 0 of 4 nodes",
            ),
            (
                [
                    {"system_node_ensemble_id": "ensemble-a", "nodes": 1},
                    {"system_node_ensemble_id": "ensemble-a", "nodes": 1},
                ],
                "c16: ensemble-a is declared twice",
            ),
        ],
    )
    def test_invalid_node_entries_are_named(
        self, tmp_path: Path, entries: list[Any], expected: str
    ):
        pareto = _pareto(
            tmp_path,
            [Run(config_extra={"nodes_used": entries})],
            power=_legacy_power(accelerators=None),
        )

        assert nodes_used_problems(pareto) == (expected,)

    @pytest.mark.parametrize("nodes_used", [None, []], ids=["omitted", "empty"])
    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("data_parallel", 0),
            ("tensor_parallel", -1),
            ("pipeline_parallel", "not-an-integer"),
            ("expert_parallel", True),
        ],
    )
    def test_invalid_parallelism_is_not_skipped(
        self, tmp_path: Path, field: str, value: Any, nodes_used: list[Any] | None
    ):
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_tps=1000.0,
                    system_desc_extra={field: value},
                    config_extra={}
                    if nodes_used is None
                    else {"nodes_used": nodes_used},
                    summary_extra={"system_tps_per_kw": 10.0},
                )
            ],
            power=_legacy_power(nodes=2),
        )

        assert nodes_used_problems(pareto) == (
            f"c16: {field} must be a positive integer",
        )
        assert maximal_engagement_problems(pareto) == ()
        expected_kw_problems = (
            ()
            if nodes_used is None
            else ("c16: point_power_kw rounds to zero at 1000.0 system_tps",)
        )
        assert tps_per_kw_mismatches(pareto) == expected_kw_problems

    def test_engaged_accelerators_must_fit_the_declared_nodes(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_desc_extra={"tensor_parallel": 8, "data_parallel": 8},
                    config_extra=_legacy_split(2),
                )
            ],
            power=_legacy_power(nodes=2),
        )

        assert nodes_used_problems(pareto) == (
            "c16: 16 engaged accelerators cannot hold DP 8 x replica 8 = 64",
        )


class TestMaximalEngagement:
    """Maximum data parallelism requires provisioning or a shortfall."""

    def test_engaging_past_the_maximum_is_named(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            [Run(system_desc_extra={"data_parallel": 20})],
            power=_legacy_power(nodes=2),
        )

        assert maximal_engagement_problems(pareto) == (
            "c16: DP 20 engages 20 of 16 provisioned accelerators (max DP 16)",
        )

    def test_below_maximum_dp_requires_a_shortfall(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            [Run(system_desc_extra={"data_parallel": 2})],
            power=_legacy_power(nodes=2),
        )

        assert maximal_engagement_problems(pareto) == (
            "c16: DP 2 below floor(16 / 1) = 16 without a dp_shortfall",
        )

    def test_complete_shortfall_explains_below_maximum_dp(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_desc_extra={"data_parallel": 2},
                    config_extra={
                        "dp_shortfall": {
                            "dp_actual": 2,
                            "dp_formula": 16,
                            "reason": "memory",
                        }
                    },
                )
            ],
            power=_legacy_power(nodes=2),
        )

        assert maximal_engagement_problems(pareto) == ()

    @pytest.mark.parametrize(
        "shortfall",
        [
            {"dp_actual": 1, "dp_formula": 16, "reason": "memory"},
            {"dp_actual": 2, "dp_formula": 8, "reason": "memory"},
            {"dp_actual": 2, "dp_formula": 16, "reason": " "},
        ],
    )
    def test_shortfall_must_match_and_explain_the_point(
        self, tmp_path: Path, shortfall: Mapping[str, Any]
    ):
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_desc_extra={"data_parallel": 2},
                    config_extra={"dp_shortfall": shortfall},
                )
            ],
            power=_legacy_power(nodes=2),
        )

        assert len(maximal_engagement_problems(pareto)) == 1

    def test_shortfall_dp_fields_reject_booleans(self, tmp_path: Path):
        """A boolean is not a positive integer DP declaration."""
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_desc_extra={"data_parallel": 1},
                    config_extra={
                        "dp_shortfall": {
                            "dp_actual": True,
                            "dp_formula": 16,
                            "reason": "memory",
                        }
                    },
                )
            ],
            power=_legacy_power(nodes=2),
        )

        assert maximal_engagement_problems(pareto) == (
            "c16: dp_shortfall.dp_actual and dp_formula must be positive integers",
        )

    def test_shortfall_is_not_applicable_at_maximum_dp(self, tmp_path: Path):
        """The shortfall exception only covers genuine below-maximum DP."""
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_desc_extra={"data_parallel": 16},
                    config_extra={
                        "dp_shortfall": {
                            "dp_actual": 16,
                            "dp_formula": 16,
                            "reason": "already at maximum DP",
                        }
                    },
                )
            ],
            power=_legacy_power(nodes=2),
        )

        assert maximal_engagement_problems(pareto) == (
            "c16: dp_shortfall declares no shortfall at maximum DP 16",
        )


class TestPowerEvidenceFailures:
    """Present invalid power evidence cannot pass by disabling arithmetic."""

    @pytest.mark.parametrize("stored", [float("nan"), float("inf"), float("-inf")])
    def test_nonfinite_stored_tps_per_kw_is_named(self, tmp_path: Path, stored: float):
        pareto = _pareto(
            tmp_path,
            [Run(system_tps=1000.0, summary_extra={"system_tps_per_kw": stored})],
            power=_legacy_power(accelerators=None),
        )

        assert tps_per_kw_mismatches(pareto) == (
            f"c16: system_tps_per_kw reads non-finite ({stored})",
        )

    @pytest.mark.parametrize("stored", [None, True, "not-a-number", 10**400])
    def test_invalid_stored_tps_per_kw_is_named(self, tmp_path: Path, stored: Any):
        pareto = _pareto(
            tmp_path,
            [Run(system_tps=1000.0, summary_extra={"system_tps_per_kw": stored})],
            power=_legacy_power(accelerators=None),
        )

        assert tps_per_kw_mismatches(pareto) == (
            "c16: system_tps_per_kw reads invalid",
        )

    def test_nonfinite_derived_tps_per_kw_is_not_a_match(self, tmp_path: Path):
        power = _legacy_power(accelerators=None)
        power["provisioned_power_kw"] = 0.01
        pareto = _pareto(
            tmp_path,
            [Run(system_tps=1e308, summary_extra={"system_tps_per_kw": 0.0})],
            power=power,
        )

        assert tps_per_kw_mismatches(pareto) == (
            "c16: point_power_kw implies non-finite system_tps_per_kw",
        )

    def test_large_finite_power_scales_without_intermediate_overflow(
        self, tmp_path: Path
    ):
        power = _legacy_power(accelerators=None)
        power["provisioned_power_kw"] = 1e308
        pareto = _pareto(
            tmp_path,
            [
                Run(
                    system_tps=1.0,
                    config_extra=_legacy_split(2),
                    summary_extra={"system_tps_per_kw": 2e-308},
                )
            ],
            power=power,
        )

        assert tps_per_kw_mismatches(pareto) == ()


def test_absent_stored_efficiency_still_reports_derived_power(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """The checker derives power from its specification, not a stored rate."""
    caplog.set_level("INFO", logger="inference_endpoint.validation.power")
    pareto = _pareto(
        tmp_path,
        [Run(system_tps=1000.0, config_extra=_legacy_split(2))],
        power=_legacy_power(),
    )

    assert tps_per_kw_mismatches(pareto) == ()
    assert caplog.messages == [
        "c16: point_power_kw 50.00 kW gives system_tps_per_kw 20.0000"
    ]


def test_absent_stored_efficiency_does_not_hide_invalid_power(
    tmp_path: Path,
):
    power = _legacy_power()
    power["node_sets"][0]["nodes"] = None
    pareto = _pareto(
        tmp_path,
        [Run(system_tps=1000.0, config_extra=_legacy_split(2))],
        power=power,
    )

    assert tps_per_kw_mismatches(pareto) == ("c16: ensemble-a engages 2 of None nodes",)


def test_null_nodes_used_preserves_full_capacity_power(tmp_path: Path):
    """A null declaration uses the same full-power fallback as omission."""
    pareto = _pareto(
        tmp_path,
        [
            Run(
                system_tps=1000.0,
                config_extra={"nodes_used": None},
                summary_extra={"system_tps_per_kw": 10.0},
            )
        ],
        power=_legacy_power(accelerators=None),
    )

    assert tps_per_kw_mismatches(pareto) == ()
