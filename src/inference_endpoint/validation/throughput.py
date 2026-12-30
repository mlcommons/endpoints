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

import logging
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from inference_endpoint.validation.refs import decode_number

if TYPE_CHECKING:
    from inference_endpoint.validation.pareto import Pareto
    from inference_endpoint.validation.point import Point

logger = logging.getLogger(__name__)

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


def _rate_from_tokens_and_duration(
    total: float | None, duration_ns: float | None
) -> float | None:
    """Derive one finite nonnegative rate, or None when evidence cannot carry it."""
    if (
        total is None
        or duration_ns is None
        or not math.isfinite(total)
        or not math.isfinite(duration_ns)
        or total < 0
        or duration_ns <= 0
    ):
        return None
    seconds = duration_ns / 1e9
    if seconds <= 0:
        return None
    try:
        derived = total / seconds
    except OverflowError:
        # Finite inputs near the floating-point limits can overflow on division.
        return None
    return derived if math.isfinite(derived) else None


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
    # The writer puts the selected primary-basis OSL in this base-named block.
    # The other basis lives beside it in a _client or _server suffixed block.
    totals = value.get("output_sequence_lengths")
    total = _float_value(totals.get("total") if isinstance(totals, Mapping) else None)
    duration_value = value.get("legacy_loadgen_window_duration_ns")
    if duration_value is None:
        duration_value = value.get("duration_ns")
    return _rate_from_tokens_and_duration(total, _float_value(duration_value))


def _steady_rate_claimed(value: Mapping[str, Any]) -> bool:
    """Whether the summary presents an accepted steady-window official rate."""
    steady = value.get("steady_state")
    return bool(
        isinstance(steady, Mapping)
        and steady.get("window") is not None
        and isinstance(steady.get("tps"), Mapping)
        and steady.get("found", True) is True
    )


def _derived_steady_system_tps(value: Mapping[str, Any]) -> float | None:
    """Recompute steady TPS from the window's OSL and offered-load issue span."""
    steady = value.get("steady_state")
    if not isinstance(steady, Mapping):
        return None
    if "found" in steady and steady["found"] is not True:
        return None
    window = steady.get("window")
    if not isinstance(window, Mapping):
        return None
    osl = steady.get("osl")
    if not isinstance(osl, Mapping):
        return None
    if "total" in osl:
        total = _float_value(osl["total"])
    else:
        count = _float_value(osl.get("count"))
        mean = _float_value(osl.get("mean"))
        if count is None or mean is None or count <= 0 or mean < 0:
            return None
        total = count * mean
    if "start_ns" in window or "end_ns" in window:
        start_ns = _float_value(window.get("start_ns"))
        end_ns = _float_value(window.get("end_ns"))
        duration_ns = None if start_ns is None or end_ns is None else end_ns - start_ns
    else:
        duration_s = _float_value(window.get("duration_s"))
        duration_ns = None if duration_s is None else duration_s * 1e9
    return _rate_from_tokens_and_duration(total, duration_ns)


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
    percent relative tolerance. Stored rates are optional. Derived rates are
    logged when they are absent. A present invalid stored rate or TPOT P90 is
    named, including values that cannot carry finite arithmetic.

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
        if stored is not None and not math.isfinite(stored):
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
        if stored is None:
            if "tps_per_user" in summary:
                mismatches.append(f"c{point.concurrency}: tps_per_user reads invalid")
            else:
                logger.info(
                    "c%s: tpot P90 %.4f ms gives tps_per_user %.4f",
                    point.concurrency,
                    p90_ms,
                    derived,
                )
            continue
        if abs(stored - derived) / derived > TPS_TOLERANCE:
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

    Whole-run TPS uses the primary basis's OSL total over the writer-selected
    duration. Official TPS uses the steady window's OSL and issue-time span when
    that window is accepted, otherwise the whole-run evidence. Both the whole-run
    alias and the official reading are checked. An archived summary without a
    token-count declaration uses the client basis. Non-token video rates stay
    with their frame-based checks.

    Args:
        pareto (Pareto): The curve whose points carry the summaries.
    Returns:
        tuple[int, ...]: The concurrency of each mismatching point, empty
            when every stored throughput agrees.
    """
    mismatched: list[int] = []
    for point in pareto.points:
        if point.node is None or point.node.frames_per_sample() is not None:
            continue
        value, error = point.node.read("result_summary.json")
        if error is not None or not isinstance(value, Mapping):
            continue
        whole_derived = _derived_system_tps(value)
        steady_claimed = _steady_rate_claimed(value)
        bad = False

        # Preserve the whole-run comparison even with an official steady reading.
        # A missing whole-run alias may use system_tps only without a steady claim.
        stored_value = value.get("full_run_system_tps")
        stored_present = "full_run_system_tps" in value and stored_value is not None
        if stored_value is None and not steady_claimed:
            stored_value = value.get("system_tps")
            stored_present = "system_tps" in value
        if stored_present:
            stored = _float_value(stored_value)
            bad = (
                stored is None
                or not math.isfinite(stored)
                or whole_derived is None
                or (
                    stored != 0.0
                    if whole_derived == 0.0
                    else abs(stored - whole_derived) / abs(whole_derived)
                    > TPS_TOLERANCE
                )
            )

        stored_official = _float_value(point.system_tps)
        official_derived = (
            _derived_steady_system_tps(value) if steady_claimed else whole_derived
        )
        if stored_official is None or not math.isfinite(stored_official):
            if "system_tps" in value:
                bad = True
        elif official_derived is None or (
            stored_official != 0.0
            if official_derived == 0.0
            else abs(stored_official - official_derived) / abs(official_derived)
            > TPS_TOLERANCE
        ):
            # The official steady value must agree with the window's own evidence,
            # not merely with an arbitrary whole-run duration.
            bad = True
        if bad:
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
