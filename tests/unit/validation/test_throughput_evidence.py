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

"""Regression tests for full-drain counters and per-user rate evidence."""

from pathlib import Path
from typing import Any

import pytest
from inference_endpoint.validation.throughput import (
    accounting_mismatch_points,
    tps_per_user_mismatches,
)
from submission_helpers import Run, write_upload

pytestmark = pytest.mark.unit

SYSTEM = ("sys", "model")
COUNTER_NAMES = ("n_samples_issued", "n_samples_completed", "n_samples_failed")
INVALID_RATES = (
    float("nan"),
    float("inf"),
    float("-inf"),
    True,
    "not-a-number",
    10**400,
)


def _pareto(tmp_path: Path, *runs: Run):
    """Write one real upload and return its only Pareto."""
    return write_upload(tmp_path, {SYSTEM: runs}).paretos[0]


def _valid_counts() -> dict[str, int]:
    """Return counters with one failed terminal sample in completed."""
    return {
        "n_samples_issued": 100,
        "n_samples_completed": 100,
        "n_samples_failed": 1,
    }


@pytest.mark.parametrize(
    "counts",
    [
        _valid_counts(),
        {
            "n_samples_issued": "100",
            "n_samples_completed": "100.0",
            "n_samples_failed": "1",
        },
    ],
    ids=["integers", "numeric-strings"],
)
def test_completed_counts_include_failed_samples(
    tmp_path: Path, counts: dict[str, Any]
):
    """A full drain with failures passes without adding failed twice."""
    pareto = _pareto(tmp_path, Run(summary_extra=counts))

    assert accounting_mismatch_points(pareto) == ()


@pytest.mark.parametrize("missing", COUNTER_NAMES)
def test_every_sample_counter_is_required(tmp_path: Path, missing: str):
    """A missing counter cannot disable the accounting comparison."""
    counts = _valid_counts()
    counts.pop(missing)
    pareto = _pareto(tmp_path, Run(summary_extra=counts))

    assert accounting_mismatch_points(pareto) == (16,)


@pytest.mark.parametrize("field", COUNTER_NAMES)
@pytest.mark.parametrize(
    "value", [None, True, 1.5, float("nan"), float("inf"), "not-a-number"]
)
def test_invalid_sample_counters_are_mismatches(tmp_path: Path, field: str, value: Any):
    """Only integer counters, including valid numeric strings, are evidence."""
    counts: dict[str, Any] = _valid_counts()
    counts[field] = value
    pareto = _pareto(tmp_path, Run(summary_extra=counts))

    assert accounting_mismatch_points(pareto) == (16,)


@pytest.mark.parametrize(
    "counts",
    [
        {
            "n_samples_issued": 100,
            "n_samples_completed": 99,
            "n_samples_failed": 1,
        },
        {
            "n_samples_issued": 99,
            "n_samples_completed": 100,
            "n_samples_failed": -1,
        },
        {
            "n_samples_issued": 100,
            "n_samples_completed": 100,
            "n_samples_failed": 101,
        },
    ],
    ids=["dropped-sample", "invalid-order", "too-many-failures"],
)
def test_dropped_and_unordered_counters_are_mismatches(
    tmp_path: Path, counts: dict[str, int]
):
    """Full drain and counter ordering cannot hide behind their sum."""
    pareto = _pareto(tmp_path, Run(summary_extra=counts))

    assert accounting_mismatch_points(pareto) == (16,)


class TestPerUserRates:
    """Per-user TPS requires a finite stored rate and positive TPOT P90."""

    @pytest.mark.parametrize("p90_key", ["90", "90.0"])
    def test_matching_p90_rates_accept_equivalent_key_spellings(
        self, tmp_path: Path, p90_key: str
    ):
        pareto = _pareto(
            tmp_path,
            Run(
                summary_extra={
                    "tpot": {"percentiles": {p90_key: 10_000_000.0}},
                    "tps_per_user": 100.0,
                }
            ),
        )

        assert tps_per_user_mismatches(pareto) == ()

    def test_absent_stored_rate_is_derived_from_tpot(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        """A stored per-user rate is optional, but derivation evidence is not."""
        caplog.set_level("INFO", logger="inference_endpoint.validation.throughput")
        pareto = _pareto(
            tmp_path,
            Run(
                summary_extra={
                    "tpot": {"percentiles": {"90.0": 10_000_000.0}},
                }
            ),
        )

        assert tps_per_user_mismatches(pareto) == ()
        assert caplog.messages == [
            "c16: tpot P90 10.0000 ms gives tps_per_user 100.0000"
        ]

    def test_absent_stored_rate_does_not_hide_invalid_tpot(self, tmp_path: Path):
        """Missing stored rates cannot suppress invalid TPOT evidence."""
        pareto = _pareto(tmp_path, Run(summary_extra={"tpot": {}}))

        assert tps_per_user_mismatches(pareto) == (
            "c16: tpot P90 reads invalid or absent",
        )

    @pytest.mark.parametrize(
        ("percentiles", "expected"),
        [
            ({"90.0": 20_000_000, "90": 10_000_000}, ()),
            (
                {"90.0": 10_000_000, "90": 20_000_000},
                ("c16: tps_per_user 100.0 against 50.0000 (P90 20.0000 ms)",),
            ),
        ],
        ids=["exact-key-accepts", "numeric-fallback-cannot-falsely-pass"],
    )
    def test_exact_percentile_key_precedes_numeric_fallback(
        self,
        tmp_path: Path,
        percentiles: dict[str, int],
        expected: tuple[str, ...],
    ):
        pareto = _pareto(
            tmp_path,
            Run(
                summary_extra={
                    "tpot": {"percentiles": percentiles},
                    "tps_per_user": 100.0,
                }
            ),
        )

        assert tps_per_user_mismatches(pareto) == expected

    def test_stored_rate_off_the_p90_is_named(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            Run(
                summary_extra={
                    "tpot": {"percentiles": {"90": 10_000_000.0}},
                    "tps_per_user": 250.0,
                }
            ),
        )

        assert tps_per_user_mismatches(pareto) == (
            "c16: tps_per_user 250.0 against 100.0000 (P90 10.0000 ms)",
        )

    def test_zero_stored_rate_cannot_match_tiny_derived_rate(self, tmp_path: Path):
        """A tiny positive derivation retains its one-percent relative tolerance."""
        pareto = _pareto(
            tmp_path,
            Run(
                summary_extra={
                    "tpot": {"percentiles": {"90": 1e21}},
                    "tps_per_user": 0.0,
                }
            ),
        )

        assert tps_per_user_mismatches(pareto) == (
            "c16: tps_per_user 0.0 against 0.0000 (P90 1000000000000000.0000 ms)",
        )

    @pytest.mark.parametrize("stored", [*INVALID_RATES, None])
    def test_invalid_stored_per_user_tps_is_a_mismatch(
        self, tmp_path: Path, stored: Any
    ):
        pareto = _pareto(
            tmp_path,
            Run(
                summary_extra={
                    "tps_per_user": stored,
                    "tpot": {"percentiles": {"90.0": 10_000_000.0}},
                }
            ),
        )

        mismatches = tps_per_user_mismatches(pareto)
        assert len(mismatches) == 1
        assert mismatches[0].startswith("c16: tps_per_user")

    @pytest.mark.parametrize(
        "p90_ns",
        [*INVALID_RATES, None, 0.0, -1.0, 5e-300],
    )
    def test_invalid_tpot_p90_is_a_mismatch(self, tmp_path: Path, p90_ns: Any):
        pareto = _pareto(
            tmp_path,
            Run(
                summary_extra={
                    "tps_per_user": 100.0,
                    "tpot": {"percentiles": {"90.0": p90_ns}},
                }
            ),
        )

        mismatches = tps_per_user_mismatches(pareto)
        assert len(mismatches) == 1
        assert mismatches[0].startswith("c16: tpot P90")

    def test_subnormal_tpot_p90_cannot_underflow_the_public_derivation(
        self, tmp_path: Path
    ):
        pareto = _pareto(
            tmp_path,
            Run(
                concurrency=16,
                summary_extra={
                    "tps_per_user": 100.0,
                    "tpot": {"percentiles": {"90.0": 5e-324}},
                },
            ),
            Run(
                concurrency=32,
                summary_extra={
                    "tps_per_user": 100.0,
                    "tpot": {"percentiles": {"90.0": 10_000_000.0}},
                },
            ),
        )

        mismatches = pareto.derived()["tps_per_user_mismatches"]
        assert mismatches == ("c16: tpot P90 reads invalid (5e-324 ns)",)

    def test_tiny_positive_tpot_cannot_imply_infinite_tps(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            Run(
                summary_extra={
                    "tps_per_user": 100.0,
                    "tpot": {"percentiles": {"90.0": 5e-300}},
                }
            ),
        )

        assert tps_per_user_mismatches(pareto) == (
            "c16: tpot P90 implies non-finite tps_per_user",
        )

    def test_missing_tpot_leaves_presence_to_the_ref_row(self, tmp_path: Path):
        pareto = _pareto(tmp_path, Run(summary_extra={"tps_per_user": 100.0}))

        assert tps_per_user_mismatches(pareto) == ()

    def test_present_tpot_without_p90_is_invalid_evidence(self, tmp_path: Path):
        pareto = _pareto(
            tmp_path,
            Run(summary_extra={"tps_per_user": 100.0, "tpot": {}}),
        )

        assert tps_per_user_mismatches(pareto) == (
            "c16: tpot P90 reads invalid or absent",
        )


@pytest.mark.parametrize(
    ("stored_tps", "expected"),
    [(0.0, ()), (1e-12, (16,))],
    ids=["zero-agrees", "nonzero-cannot-agree"],
)
def test_zero_derived_system_tps_requires_an_exact_zero_value(
    tmp_path: Path, stored_tps: float, expected: tuple[int, ...]
):
    """A zero derivation has no absolute tolerance for nonzero declarations."""
    pareto = _pareto(
        tmp_path,
        Run(
            system_tps=stored_tps,
            summary_extra={
                "duration_ns": 1_000_000_000,
                "output_sequence_lengths": {"total": 0},
            },
        ),
    )

    assert pareto.derived()["system_tps_mismatch_points"] == expected


@pytest.mark.parametrize("reported_tps", [0.0, -1.0])
def test_finite_utilization_requires_a_positive_curve_peak(
    tmp_path: Path, reported_tps: float
):
    """Point-over-peak is undefined when every reported rate is non-positive."""
    pareto = _pareto(
        tmp_path,
        Run(
            system_tps=reported_tps,
            system_desc_extra={"tps_utilization": 1.0},
        ),
    )

    assert pareto.derived()["tps_utilization_mismatch_points"] == (16,)


@pytest.mark.parametrize(
    ("system_desc_extra", "expected"),
    [({}, ()), ({"tps_utilization": None}, (16,))],
    ids=["absent", "invalid"],
)
def test_zero_curve_peak_preserves_utilization_declaration_handling(
    tmp_path: Path,
    system_desc_extra: dict[str, Any],
    expected: tuple[int, ...],
):
    """An undefined ratio does not make absent utilization newly required."""
    pareto = _pareto(
        tmp_path,
        Run(system_tps=0.0, system_desc_extra=system_desc_extra),
    )

    assert pareto.derived()["tps_utilization_mismatch_points"] == expected


def test_numeric_string_rates_remain_valid_through_lazy_derivations(tmp_path: Path):
    """All rate rows consume the same decoded evidence as direct calls."""
    summary = {
        "duration_ns": 2_000_000_000,
        "output_sequence_lengths": {"total": 2000},
        "full_run_system_tps": "1000.0",
        "tps_per_user": "100.0",
        "tpot": {"percentiles": {"90": "10000000.0"}},
        **_valid_counts(),
    }
    pareto = _pareto(
        tmp_path,
        Run(
            system_tps=1000.0,
            summary_extra=summary,
            system_desc_extra={"tps_utilization": "1.0"},
        ),
    )

    derived = pareto.derived()
    assert derived["accounting_mismatch_points"] == ()
    assert derived["system_tps_mismatch_points"] == ()
    assert derived["tps_per_user_mismatches"] == ()
    assert derived["tps_utilization_mismatch_points"] == ()
