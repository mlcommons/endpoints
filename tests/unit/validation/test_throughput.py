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

"""Contract tests for whole-run TPS and throughput utilization."""

from pathlib import Path
from typing import Any

import pytest
from inference_endpoint.validation.throughput import (
    system_tps_mismatch_points,
    tps_utilization_mismatch_points,
)
from submission_helpers import OMITTED, Run, write_upload

pytestmark = pytest.mark.unit

SYSTEM = ("sys", "model")


def _pareto(tmp_path: Path, *runs: Run):
    """Write one real upload and return its only Pareto."""
    return write_upload(tmp_path, {SYSTEM: runs}).paretos[0]


def _measured_summary(**overrides: Any) -> dict[str, Any]:
    """Return a summary that derives 1000 whole-run tokens per second."""
    return {
        "duration_ns": 2_000_000_000,
        "output_sequence_lengths": {"total": 2000},
        **overrides,
    }


def _summary_with_steady_window(
    whole_run_tps: Any, steady_tps: float = 500.0
) -> dict[str, Any]:
    """Keep distinct whole-run and official steady-window TPS evidence."""
    return {
        **_measured_summary(),
        "tps": whole_run_tps,
        "steady_state": {
            "found": True,
            "window": {
                "sp_lo": 0,
                "start_ns": 0,
                "end_ns": 3_000_000_000,
            },
            "osl": {"count": 2, "mean": 750},
            "tps": {"system": steady_tps},
        },
    }


class TestWholeRunRates:
    """Whole-run declarations never borrow the steady-window reading."""

    def test_stored_tps_is_compared_with_tokens_over_duration(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            Run(system_tps=1009.0, summary_extra=_measured_summary()),
            Run(concurrency=32, system_tps=1015.0, summary_extra=_measured_summary()),
        )

        assert system_tps_mismatch_points(pareto) == (32,)

    def test_full_run_tps_is_independent_of_steady_tps(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            *(
                Run(
                    concurrency=concurrency,
                    system_tps=OMITTED,
                    summary_extra=_summary_with_steady_window(whole_run_tps),
                )
                for concurrency, whole_run_tps in ((16, 1000.0), (64, 900.0))
            ),
        )

        assert [point.system_tps for point in pareto.points] == [500.0, 500.0]
        assert system_tps_mismatch_points(pareto) == (64,)

    @pytest.mark.parametrize("whole_run_tps", [float("nan"), float("inf")])
    def test_nonfinite_full_run_tps_fails_despite_finite_steady_tps(
        self, tmp_path: Path, whole_run_tps: float
    ):
        pareto = _pareto(
            tmp_path,
            Run(
                system_tps=OMITTED,
                summary_extra=_summary_with_steady_window(whole_run_tps),
            ),
        )

        assert pareto.points[0].system_tps == 500.0
        assert system_tps_mismatch_points(pareto) == (16,)

    def test_full_run_and_official_rates_are_each_checked(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            Run(
                concurrency=16,
                system_tps=1000.0,
                summary_extra=_measured_summary(full_run_system_tps=900.0),
            ),
            Run(
                concurrency=32,
                system_tps=900.0,
                summary_extra=_measured_summary(full_run_system_tps=1000.0),
            ),
        )

        # The first point has a bad whole-run rate. The second report masks a
        # bad official rate if only the whole-run alias is checked.
        assert system_tps_mismatch_points(pareto) == (16, 32)

    def test_null_full_run_tps_falls_back_to_system_tps(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            Run(
                concurrency=16,
                system_tps=1000.0,
                summary_extra=_measured_summary(full_run_system_tps=None),
            ),
            Run(
                concurrency=32,
                system_tps=900.0,
                summary_extra=_measured_summary(full_run_system_tps=None),
            ),
        )

        assert system_tps_mismatch_points(pareto) == (32,)

    @pytest.mark.parametrize(
        "stored",
        [
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            "not-a-number",
            10**400,
        ],
    )
    def test_invalid_full_run_tps_is_a_mismatch(self, tmp_path: Path, stored: Any):
        pareto = _pareto(
            tmp_path,
            Run(
                system_tps=1000.0,
                summary_extra=_measured_summary(full_run_system_tps=stored),
            ),
        )

        assert system_tps_mismatch_points(pareto) == (16,)

    @pytest.mark.parametrize(
        "summary",
        [
            _measured_summary(duration_ns=float("nan")),
            _measured_summary(duration_ns=None),
            _measured_summary(duration_ns=0),
            _measured_summary(duration_ns=5e-324),
            _measured_summary(output_sequence_lengths={"total": "bad"}),
            _measured_summary(output_sequence_lengths={"total": 10**400}),
            _measured_summary(
                duration_ns=5e-300,
                output_sequence_lengths={"total": 1e308},
            ),
        ],
        ids=[
            "nan-duration",
            "null-duration",
            "zero-duration",
            "underflow-duration",
            "invalid-total",
            "unrepresentable-total",
            "nonfinite-derived-rate",
        ],
    )
    def test_unverifiable_whole_run_evidence_is_a_mismatch(
        self, tmp_path: Path, summary: dict[str, Any]
    ):
        pareto = _pareto(
            tmp_path,
            Run(system_tps=1000.0, summary_extra=summary),
        )

        assert system_tps_mismatch_points(pareto) == (16,)

    @pytest.mark.parametrize("source_in_summary", [True, False])
    def test_primary_summary_total_wins_over_other_basis(
        self, tmp_path: Path, source_in_summary: bool
    ):
        summary = _measured_summary(
            output_sequence_lengths={"total": 2000},
            output_sequence_lengths_client={"total": 4000},
        )
        client_config: dict[str, Any] | None = None
        if source_in_summary:
            summary["token_count_source"] = "server"
        else:
            client_config = {"settings": {"token_count_source": "server"}}
        pareto = _pareto(
            tmp_path,
            Run(
                system_tps=1000.0,
                summary_extra=summary,
                client_config=client_config,
            ),
        )

        # The client-only block yields 2000 TPS; the primary block yields 1000.
        # The base-named block already carries the primary server measurement.
        assert system_tps_mismatch_points(pareto) == ()

    @pytest.mark.parametrize(
        ("window_end_ns", "expected"),
        [(3_000_000_000, ()), (6_000_000_000, (16,))],
        ids=["matching-window", "wrong-window"],
    )
    def test_steady_rate_is_reconciled_with_its_window(
        self, tmp_path: Path, window_end_ns: int, expected: tuple[int, ...]
    ):
        pareto = _pareto(
            tmp_path,
            Run(
                system_tps=500.0,
                summary_extra=_measured_summary(
                    tps=1000.0,
                    steady_state={
                        "found": True,
                        "window": {"start_ns": 0, "end_ns": window_end_ns},
                        "osl": {"count": 2, "mean": 750},
                        "tps": {"system": 500.0},
                    },
                ),
            ),
        )

        # The whole run is 1000 TPS. The window is 1500 tokens over three
        # seconds, not the two-second whole-run denominator.
        assert system_tps_mismatch_points(pareto) == expected

    def test_rejected_steady_window_uses_whole_run_evidence(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            Run(
                system_tps=1000.0,
                summary_extra=_measured_summary(
                    steady_state={
                        "found": False,
                        "window": {"start_ns": 0, "end_ns": 3_000_000_000},
                        "osl": {"count": 2, "mean": 750},
                        "tps": {"system": 500.0},
                    }
                ),
            ),
        )

        assert system_tps_mismatch_points(pareto) == ()


class TestUtilization:
    """Utilization uses each point's share of reported curve throughput."""

    def test_matching_and_mismatching_utilization_are_distinguished(
        self, tmp_path: Path
    ):
        pareto = _pareto(
            tmp_path,
            Run(
                concurrency=32,
                system_tps=1000.0,
                summary_extra=_measured_summary(),
                system_desc_extra={"tps_utilization": 1.0},
            ),
            Run(
                concurrency=64,
                system_tps=500.0,
                summary_extra={
                    "duration_ns": 4_000_000_000,
                    "output_sequence_lengths": {"total": 2000},
                },
                system_desc_extra={"tps_utilization": 1.0},
            ),
        )

        assert tps_utilization_mismatch_points(pareto) == (64,)

    def test_peak_includes_points_without_a_utilization_declaration(
        self, tmp_path: Path
    ):
        pareto = _pareto(
            tmp_path,
            Run(
                concurrency=16,
                summary_extra=_measured_summary(),
                system_desc_extra={"tps_utilization": 1.0},
            ),
            Run(
                concurrency=32,
                system_tps=2000.0,
                summary_extra={
                    "duration_ns": 1_000_000_000,
                    "output_sequence_lengths": {"total": 2000},
                },
            ),
        )

        assert tps_utilization_mismatch_points(pareto) == (16,)

    def test_absolute_utilization_tolerance_is_applied(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            Run(
                concurrency=16,
                summary_extra=_measured_summary(),
                system_desc_extra={"tps_utilization": 1.05},
            ),
            Run(
                concurrency=32,
                summary_extra=_measured_summary(),
                system_desc_extra={"tps_utilization": 1.11},
            ),
        )

        assert tps_utilization_mismatch_points(pareto) == (32,)

    @pytest.mark.parametrize(
        "stored",
        [
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            "not-a-number",
            None,
            10**400,
        ],
    )
    def test_invalid_utilization_is_a_mismatch(self, tmp_path: Path, stored: Any):
        pareto = _pareto(
            tmp_path,
            Run(
                summary_extra=_measured_summary(),
                system_desc_extra={"tps_utilization": stored},
            ),
        )

        assert tps_utilization_mismatch_points(pareto) == (16,)

    def test_missing_utilization_stays_outside_this_consistency_check(
        self, tmp_path: Path
    ):
        pareto = _pareto(tmp_path, Run(summary_extra=_measured_summary()))

        assert tps_utilization_mismatch_points(pareto) == ()


def test_utilization_exactly_at_the_absolute_tolerance_is_accepted(tmp_path: Path):
    pareto = _pareto(
        tmp_path,
        Run(
            system_tps=1.0,
            summary_extra=_measured_summary(output_sequence_lengths={"total": 2}),
            system_desc_extra={"tps_utilization": 0.2},
        ),
        Run(
            concurrency=32,
            system_tps=10.0,
            summary_extra=_measured_summary(output_sequence_lengths={"total": 20}),
        ),
    )

    # The peak is 10 TPS, so the first ratio is 0.1. The difference 0.2 - 0.1
    # is exactly the floating-point absolute tolerance, not a relaxed epsilon.
    assert tps_utilization_mismatch_points(pareto) == ()


def test_legacy_loadgen_window_is_the_effective_tps_denominator(tmp_path: Path):
    """Both acceptance and rejection follow the writer-selected window."""
    common = {
        "duration_ns": 10_000_000_000,
        "legacy_loadgen_window_duration_ns": 5_000_000_000,
        "output_sequence_lengths": {"total": 5000},
    }
    pareto = _pareto(
        tmp_path,
        Run(
            concurrency=16,
            system_tps=OMITTED,
            summary_extra={**common, "tps": 1000.0},
        ),
        Run(
            concurrency=32,
            system_tps=OMITTED,
            summary_extra={**common, "tps": 500.0},
        ),
    )

    # The writer reports 5000 / 5s = 1000 TPS. Native 5000 / 10s gives
    # the converse, incorrect answer for both declarations.
    assert system_tps_mismatch_points(pareto) == (32,)


@pytest.mark.parametrize(("declared", "expected"), [(0.5, ()), (0.9, (32,))])
def test_utilization_uses_reported_steady_tps_not_whole_run_tps(
    tmp_path: Path, declared: float, expected: tuple[int, ...]
):
    first = _summary_with_steady_window(1000.0, steady_tps=2000.0)
    second = _summary_with_steady_window(900.0, steady_tps=1000.0)
    second["output_sequence_lengths"]["total"] = 1800
    pareto = _pareto(
        tmp_path,
        Run(concurrency=16, system_tps=OMITTED, summary_extra=first),
        Run(
            concurrency=32,
            system_tps=OMITTED,
            summary_extra=second,
            system_desc_extra={"tps_utilization": declared},
        ),
    )

    assert [point.system_tps for point in pareto.points] == [2000.0, 1000.0]
    # Whole-run ratios make 900 / 1000 = 0.9. Reported ratios make the second
    # point 1000 / 2000 = 0.5, so only the 0.5 declaration holds.
    assert tps_utilization_mismatch_points(pareto) == expected
