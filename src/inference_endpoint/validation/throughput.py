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

"""Throughput consistency checks for one Pareto curve.

Endpoints Rules source (pinned):
https://github.com/mlcommons/endpoints_policies/blob/4ba8224dc746/endpoints_rules.md

These checks compare stored per-point metrics with the whole-run rates implied
by each run's `result_summary.json` and, for throughput utilization, with the
curve's peak derived whole-run throughput (§9.1).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from inference_endpoint.validation.refs import decode_number

if TYPE_CHECKING:
    from inference_endpoint.validation.pareto import Pareto
    from inference_endpoint.validation.point import Point

# The checker's `_TPS_TOLERANCE`: a stored throughput within 1% relative error
# of its derived value reads as consistent.
TPS_TOLERANCE = 0.01

# The checker's `_TPS_UTILIZATION_ABS_TOL`: the declared throughput
# utilization must sit within this absolute distance of its recomputed share
# of the curve's peak.
TPS_UTILIZATION_ABS_TOL = 0.1


def _float_value(value: Any) -> float | None:
    """Decode one numeric value without allowing float overflow to escape."""
    decoded = decode_number(value, "float")
    if isinstance(decoded, bool) or not isinstance(decoded, int | float):
        return None
    try:
        return float(decoded)
    except OverflowError:
        return None


def _derived_system_tps(value: Mapping[str, Any]) -> float | None:
    """The whole-run throughput a summary's own numbers imply, or `None`.

    Use `legacy_loadgen_window_duration_ns` when it is non-null. The report
    writer sets that field only when it supplied the actual TPS denominator.
    Otherwise use the native `duration_ns`. Invalid selected evidence yields
    `None` rather than falling back to a duration the writer did not use.

    Args:
        value (Mapping[str, Any]): One `result_summary.json` document.
    Returns:
        float | None: The derived tokens per second, `None` when the summary's
            own numbers cannot carry one.
    """
    totals = value.get("output_sequence_lengths")
    total = _float_value(totals.get("total") if isinstance(totals, Mapping) else None)
    duration_value = value.get("legacy_loadgen_window_duration_ns")
    if duration_value is None:
        duration_value = value.get("duration_ns")
    duration_ns = _float_value(duration_value)
    if (
        total is None
        or duration_ns is None
        or not math.isfinite(total)
        or not math.isfinite(duration_ns)
        or duration_ns <= 0
    ):
        return None
    seconds = duration_ns / 1e9
    if seconds <= 0:
        # A subnormal nanosecond count rounds to zero seconds: no throughput
        # can be derived, and dividing by it would raise.
        return None
    try:
        derived = total / seconds
    except OverflowError:
        return None
    return derived if math.isfinite(derived) else None


def _percentile_value(block: Any, percentile: float) -> float | None:
    """The `percentile` entry of a summary percentile block, `None` when absent.

    Percentile keys are numeric spellings. Exact canonical keys win over
    equivalent spellings. Other keys use sorted-name precedence, as `Ref.resolve` does.

    Args:
        block (Any): The summary's percentile block (`tpot`, `ttft`, ...).
        percentile (float): The grid point to read.
    Returns:
        float | None: The entry's numeric value, or `None` when the block,
            the `percentiles` map or the grid point is absent or invalid.
    """
    if not isinstance(block, Mapping):
        return None
    percentiles = block.get("percentiles")
    if not isinstance(percentiles, Mapping):
        return None
    canonical = str(int(percentile)) if percentile.is_integer() else str(percentile)
    if canonical in percentiles:
        return _float_value(percentiles[canonical])
    for key in sorted(name for name in percentiles if isinstance(name, str)):
        decoded_key = _float_value(key)
        if decoded_key is not None and decoded_key == percentile:
            return _float_value(percentiles[key])
    return None


def tps_per_user_mismatches(pareto: Pareto) -> tuple[str, ...]:
    """§9.1's per-user rate: `tps_per_user = 1000 / tpot_p90_ms`.

    The comparison uses the P90 time per output token in milliseconds and one
    percent relative tolerance. Missing declarations stay with the presence
    refusals. A present invalid stored rate or TPOT P90 is named, including
    values that cannot carry finite arithmetic.

    Args:
        pareto (Pareto): The curve whose points carry the summaries.
    Returns:
        tuple[str, ...]: One line per mismatch, empty when each stored value
            matches its P90-implied rate.
    """
    mismatches: list[str] = []
    for point in pareto.points:
        if point.node is None:
            continue
        summary, error = point.node.read("result_summary.json")
        if error is not None or not isinstance(summary, Mapping):
            continue
        stored = _float_value(summary.get("tps_per_user"))
        if stored is None:
            if "tps_per_user" in summary:
                mismatches.append(f"c{point.concurrency}: tps_per_user reads invalid")
            continue
        if not math.isfinite(stored):
            mismatches.append(
                f"c{point.concurrency}: tps_per_user reads non-finite ({stored})"
            )
            continue
        p90_ns = _percentile_value(summary.get("tpot"), 90.0)
        if p90_ns is None:
            if "tpot" in summary:
                mismatches.append(
                    f"c{point.concurrency}: tpot P90 reads invalid or absent"
                )
            continue
        p90_ms = p90_ns / 1e6
        if not math.isfinite(p90_ms) or p90_ms <= 0:
            mismatches.append(
                f"c{point.concurrency}: tpot P90 reads invalid ({p90_ns} ns)"
            )
            continue
        derived = 1000.0 / p90_ms
        if not math.isfinite(derived):
            mismatches.append(
                f"c{point.concurrency}: tpot P90 implies non-finite tps_per_user"
            )
            continue
        if abs(stored - derived) / max(abs(derived), 1e-9) > 0.01:
            mismatches.append(
                f"c{point.concurrency}: tps_per_user {stored} against "
                f"{derived:.4f} (P90 {p90_ms:.4f} ms)"
            )
    return tuple(mismatches)


def accounting_mismatch_points(pareto: Pareto) -> tuple[int, ...]:
    """The points whose sample counts violate §14's full-drain accounting.

    Completed samples include failed samples. Integer counters must satisfy
    `0 <= failed <= completed <= issued`, and a fully drained run requires
    `completed == issued`. Every counter is required evidence. Numeric strings
    decode as integers, while booleans, fractions, and non-finite values fail.

    Args:
        pareto (Pareto): The curve whose points carry the summaries.
    Returns:
        tuple[int, ...]: The concurrency of each inconsistent point, empty
            when every summary contains fully drained, ordered counters.
    """
    mismatched: list[int] = []
    for point in pareto.points:
        if point.node is None:
            continue
        value, error = point.node.read("result_summary.json")
        if error is not None or not isinstance(value, Mapping):
            continue
        issued = decode_number(value.get("n_samples_issued"), "int")
        completed = decode_number(value.get("n_samples_completed"), "int")
        failed = decode_number(value.get("n_samples_failed"), "int")
        counts = (issued, completed, failed)
        if (
            not all(
                isinstance(count, int) and not isinstance(count, bool)
                for count in counts
            )
            or not 0 <= failed <= completed <= issued
            or completed != issued
        ):
            mismatched.append(point.concurrency)
    return tuple(mismatched)


def system_tps_mismatch_points(pareto: Pareto) -> tuple[int, ...]:
    """The points whose stored throughput misses `tokens / duration` (§9.1).

    Section 14/9.1: `system_tps` must equal `output_sequence_lengths.total`
    over the writer-selected window: non-null `legacy_loadgen_window_duration_ns`,
    otherwise `duration_ns`. The stored side is the whole-run reading:
    `full_run_system_tps` where the tree aliased the client's `tps`. A missing
    or explicitly null alias falls back to the document's own `system_tps`.
    over Section 4.4's steady-window alias. Within `TPS_TOLERANCE` relative
    error the two agree. A zero derived rate agrees only with an exact zero
    stored rate. Invalid selected evidence is a mismatch, not absence.

    Args:
        pareto (Pareto): The curve whose points carry the summaries.
    Returns:
        tuple[int, ...]: The concurrency of each mismatching point, empty
            when every stored throughput agrees.
    """
    mismatched: list[int] = []
    for point in pareto.points:
        if point.node is None:
            continue
        value, error = point.node.read("result_summary.json")
        if error is not None or not isinstance(value, Mapping):
            continue
        stored_value = value.get("full_run_system_tps")
        if stored_value is None:
            stored_value = value.get("system_tps")
            stored_present = "system_tps" in value
        else:
            stored_present = True
        stored = _float_value(stored_value)
        if stored is None or not math.isfinite(stored):
            if stored_present:
                mismatched.append(point.concurrency)
            continue
        derived = _derived_system_tps(value)
        if derived is None:
            # Unverifiable arithmetic must not read as consistent.
            mismatched.append(point.concurrency)
            continue
        if derived == 0.0:
            agrees = stored == 0.0
        else:
            agrees = abs(stored - derived) / abs(derived) <= TPS_TOLERANCE
        if not agrees:
            mismatched.append(point.concurrency)
    return tuple(mismatched)


def tps_utilization_mismatch_points(pareto: Pareto) -> tuple[int, ...]:
    """Points whose declared throughput utilization misses its curve share.

    Section 8.2 defines the value as reported `system_tps / max(system_tps)`
    across the curve. Use each `Point.system_tps`, which already carries the
    tree's steady-window alias when one is present. Do not substitute a
    whole-run tokens-over-duration rate. Accept declarations within
    `TPS_UTILIZATION_ABS_TOL`. Missing utilization remains a presence concern.
    A present invalid value is a mismatch. A finite declaration with no positive
    curve peak is a mismatch because its ratio is undefined. A point without
    finite reported TPS contributes no peak value.

    Args:
        pareto (Pareto): The curve whose points carry the summaries.
    Returns:
        tuple[int, ...]: The concurrency of each mismatching point, empty
            when every declared utilization agrees.
    """
    point_throughputs: list[tuple[Point, float | None]] = []
    for point in pareto.points:
        reported = _float_value(point.system_tps)
        if reported is not None and not math.isfinite(reported):
            reported = None
        point_throughputs.append((point, reported))
    peak = max(
        (reported for _, reported in point_throughputs if reported is not None),
        default=0.0,
    )
    misses: list[int] = []
    for point, reported in point_throughputs:
        util = _float_value(point.system_desc.get("tps_utilization"))
        if util is None or not math.isfinite(util):
            if "tps_utilization" in point.system_desc:
                misses.append(point.concurrency)
            continue
        if peak <= 0:
            misses.append(point.concurrency)
            continue
        if reported is None:
            continue
        # Walk the points themselves: two points may share a concurrency in a
        # hand-built curve, and neither overwrites the other.
        if abs(util - reported / peak) > TPS_UTILIZATION_ABS_TOL:
            misses.append(point.concurrency)
    return tuple(misses)
