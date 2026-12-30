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

"""Power, node-set, and maximal-engagement derivations for one pareto.

Endpoints Rules source (pinned):
https://github.com/mlcommons/endpoints_policies/blob/4ba8224dc746/endpoints_rules.md
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from inference_endpoint.validation.refs import decode_number

if TYPE_CHECKING:
    from inference_endpoint.validation.pareto import Pareto
    from inference_endpoint.validation.point import Point


logger = logging.getLogger(__name__)


def _positive_integer(value: Any) -> int | None:
    """Decode one positive integer without accepting booleans or fractions."""
    decoded = decode_number(value, "int")
    if isinstance(decoded, int) and not isinstance(decoded, bool) and decoded > 0:
        return decoded
    return None


def _ensemble_id(value: Any) -> str | None:
    """Normalize policy integer IDs and evidenced legacy string IDs for lookup."""
    if isinstance(value, str):
        decoded = decode_number(value, "int")
        if isinstance(decoded, int):
            return str(decoded)
        return value or None
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


@dataclass(frozen=True)
class _NodeSet:
    """One descriptor entry with its identifiers and counts normalized once."""

    descriptor: Mapping[str, Any] = field(hash=False, repr=False)
    ensemble: str | None
    nodes: int | None
    accelerators: int | None
    legacy_counts: bool = False
    malformed: bool = False
    accelerators_declared: bool = False
    evidence_problems: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        """The ensemble spelling used in diagnostics."""
        if self.ensemble is not None:
            return self.ensemble
        return str(self.descriptor.get("system_node_ensemble_id", "<unnamed>"))

    def problems(self, *, include_accelerators: bool = True) -> list[str]:
        """Descriptor faults, with accelerator evidence gated by engagement."""
        if self.malformed:
            return [f"node set {self.label} must be a mapping"]
        problems: list[str] = list(self.evidence_problems)
        if self.ensemble is None:
            problems.append(
                f"node set {self.label} needs an integer-compatible ensemble ID"
            )
        missing_nodes = self.nodes is None
        missing_accelerators = include_accelerators and self.accelerators is None
        if missing_nodes and missing_accelerators:
            fields = (
                "nodes and accelerators_per_node"
                if self.legacy_counts
                else "nodes_provisioned and components.accelerator.count_per_node"
                if self.accelerators_declared
                else "nodes_provisioned and accelerators_per_node"
            )
        elif missing_nodes:
            fields = "nodes" if self.legacy_counts else "nodes_provisioned"
        elif missing_accelerators:
            fields = (
                "components.accelerator.count_per_node"
                if self.accelerators_declared
                else "accelerators_per_node"
            )
        else:
            return problems
        problems.append(f"node set {self.label} needs positive integer {fields}")
        return problems


def _normalize_node_set(value: Any) -> _NodeSet:
    """Project Appendix E and the existing legacy aliases into one node set."""
    if not isinstance(value, Mapping):
        return _NodeSet({}, None, None, None, malformed=True)
    components = value.get("components")
    accelerator = (
        components.get("accelerator") if isinstance(components, Mapping) else None
    )
    policy_accelerators = isinstance(accelerator, Mapping)
    raw_nodes = (
        value.get("nodes_provisioned")
        if "nodes_provisioned" in value
        else value.get("nodes")
    )
    raw_accelerators = (
        accelerator.get("count_per_node")
        if isinstance(accelerator, Mapping)
        else value.get("accelerators_per_node")
    )
    if isinstance(accelerator, Mapping):
        accelerators_declared = "count_per_node" in accelerator
    else:
        accelerators_declared = "accelerators_per_node" in value
    legacy_counts = "nodes_provisioned" not in value and not policy_accelerators
    return _NodeSet(
        descriptor=value,
        ensemble=_ensemble_id(value.get("system_node_ensemble_id")),
        nodes=_positive_integer(raw_nodes),
        accelerators=_positive_integer(raw_accelerators),
        legacy_counts=legacy_counts,
        accelerators_declared=accelerators_declared,
    )


def _with_node_type_evidence(
    node_set: _NodeSet, node_type: Mapping[str, Any] | None
) -> _NodeSet:
    """Fill absent accelerator evidence and corroborate shared node facts.

    Only absent accelerator declarations use the system descriptor. A present
    malformed component declaration must not be masked by valid fallback data.
    Unmatched and ambiguous node types supply no accelerators.
    """
    if node_type is None:
        return node_set
    problems: list[str] = []
    nodes: int | None = _positive_integer(node_type.get("number_of_nodes"))
    if node_set.nodes is not None and nodes is not None and node_set.nodes != nodes:
        problems.append(
            f"node set {node_set.label} nodes_provisioned {node_set.nodes} "
            f"does not match system_desc.node_types {nodes}"
        )
    info = node_type.get("accelerator_info")
    accelerators: int | None = (
        _positive_integer(info[0].get("accelerators_per_node"))
        if isinstance(info, list) and len(info) == 1 and isinstance(info[0], Mapping)
        else None
    )
    if (
        node_set.accelerators is None
        and not node_set.accelerators_declared
        and accelerators is not None
    ):
        accelerators_for_set: int | None = accelerators
    else:
        accelerators_for_set = node_set.accelerators
    if (
        node_set.accelerators is not None
        and accelerators is not None
        and node_set.accelerators != accelerators
    ):
        problems.append(
            f"node set {node_set.label} accelerators_per_node "
            f"{node_set.accelerators} does not match system_desc.node_types "
            f"{accelerators}"
        )
    return replace(
        node_set,
        accelerators=accelerators_for_set,
        evidence_problems=tuple(problems),
    )


def _point_power_facts(
    pareto: Pareto,
    point: Point,
    sets: list[_NodeSet] | None = None,
    *,
    include_parallelism_problems: bool = True,
) -> tuple[_Parallelism | None, tuple[tuple[str, int], ...] | None, list[str]]:
    """One point's validated parallelism and optional node split, plus problems."""
    parallelism, problems = _point_parallelism(point)
    declared = point.nodes_used
    if declared is None:
        return parallelism, None, problems if include_parallelism_problems else []
    if not include_parallelism_problems:
        # Node validation owns these independent deployment faults.
        problems = []
    sets = _system_node_sets(pareto) if sets is None else sets
    split: list[tuple[str, int]] = []
    seen: set[str] = set()
    for entry in declared:
        if not isinstance(entry, Mapping):
            problems.append(f"c{point.concurrency}: nodes_used entry is no block")
            continue
        ensemble = _ensemble_id(entry.get("system_node_ensemble_id"))
        nodes = _positive_integer(entry.get("nodes"))
        if ensemble is None:
            problems.append(f"c{point.concurrency}: nodes_used entry names no ensemble")
            continue
        if ensemble in seen:
            problems.append(f"c{point.concurrency}: {ensemble} is declared twice")
            continue
        seen.add(ensemble)
        matches = [node_set for node_set in sets if node_set.ensemble == ensemble]
        if len(matches) != 1:
            problems.append(
                f"c{point.concurrency}: {ensemble} names {len(matches)} node sets"
            )
            continue
        provisioned = matches[0].nodes
        if nodes is None or provisioned is None or nodes > provisioned:
            problems.append(
                f"c{point.concurrency}: {ensemble} engages {entry.get('nodes')} of "
                f"{provisioned} nodes"
            )
            continue
        split.append((ensemble, nodes))
    if not problems:
        problems.extend(_capacity_problems(point, parallelism, tuple(split), sets))
    return parallelism, tuple(split), problems


def _system_node_sets(pareto: Pareto) -> list[_NodeSet]:
    """Read and normalize the system's Appendix E node sets once."""
    if pareto.node is None or pareto.node.parent is None:
        return []
    value, error = pareto.node.parent.read("system_power.json")
    if error is not None or not isinstance(value, Mapping):
        return []
    node_sets = value.get("node_sets")
    if not isinstance(node_sets, list):
        return []
    by_ensemble: dict[str, list[Mapping[str, Any]]] = {}
    node_types = pareto.system_desc.get("node_types")
    if isinstance(node_types, list):
        for node_type in node_types:
            if not isinstance(node_type, Mapping):
                continue
            ensemble = _ensemble_id(node_type.get("system_node_ensemble_id"))
            if ensemble is not None:
                by_ensemble.setdefault(ensemble, []).append(node_type)
    sets = [_normalize_node_set(node_set) for node_set in node_sets]
    return [
        _with_node_type_evidence(
            node_set,
            (
                candidates[0]
                if node_set.ensemble is not None
                and len(candidates := by_ensemble.get(node_set.ensemble, [])) == 1
                else None
            ),
        )
        for node_set in sets
    ]


def _shared_node_set_problems(sets: list[_NodeSet]) -> list[str]:
    """Structural descriptor faults that do not depend on point engagement."""
    problems = [
        problem
        for node_set in sets
        for problem in node_set.problems(include_accelerators=False)
    ]
    declarations: dict[str, int] = {}
    for node_set in sets:
        if node_set.ensemble is not None:
            declarations[node_set.ensemble] = declarations.get(node_set.ensemble, 0) + 1
    problems.extend(
        f"node set {ensemble} is declared twice"
        for ensemble, count in declarations.items()
        if count > 1
    )
    return problems


def _capacity_problems(
    point: Point,
    parallelism: _Parallelism | None,
    split: tuple[tuple[str, int], ...],
    sets: list[_NodeSet],
) -> list[str]:
    """The declared nodes must hold every accelerator the parallelism engages."""
    if parallelism is None or parallelism.disaggregated:
        return []
    counts: list[tuple[str, int, int]] = []
    problems: list[str] = []
    for node_set in sets:
        problems.extend(
            f"c{point.concurrency}: {problem}" for problem in node_set.problems()
        )
        if (
            node_set.ensemble is not None
            and node_set.nodes is not None
            and node_set.accelerators is not None
        ):
            counts.append((node_set.ensemble, node_set.nodes, node_set.accelerators))
    if problems:
        return problems
    engaged = dict(split)
    # An explicit declaration, including an empty one, engages only its listed sets.
    capacity = sum(
        engaged.get(ensemble, 0) * accelerators for ensemble, _, accelerators in counts
    )
    used = parallelism.accelerators_used
    if capacity < used:
        return [
            f"c{point.concurrency}: {capacity} engaged accelerators cannot hold "
            f"DP {parallelism.data_parallel} x replica {parallelism.replica} = {used}"
        ]
    return []


def nodes_used_problems(pareto: Pareto) -> tuple[str, ...]:
    """§9.1's per-point node declaration: known sets, within N_s, holding A_used.

    Appendix E's `system_power.json` names the node sets. A point's
    `nodes_used` must name those sets, stay within each set's provisioned
    count, and hold every accelerator its parallelism engages. Structural
    descriptor faults are shared diagnostics and appear once. Accelerator
    evidence is required only for a declared, non-disaggregated engagement.

    Args:
        pareto (Pareto): The pareto whose point declarations are checked.
    Returns:
        tuple[str, ...]: One line per fault, empty when every declaration holds.
    """
    sets = _system_node_sets(pareto)
    shared_problems = _shared_node_set_problems(sets)
    if shared_problems:
        return tuple(shared_problems)
    parallelisms = [_point_parallelism(point)[0] for point in pareto.points]
    if any(
        point.nodes_used is not None
        and parallelism is not None
        and not parallelism.disaggregated
        for point, parallelism in zip(pareto.points, parallelisms, strict=True)
    ):
        _, provisioning_problems = _a_provisioned(pareto, sets)
        if provisioning_problems:
            return tuple(provisioning_problems)
    problems: list[str] = []
    for point in pareto.points:
        _, _, point_problems = _point_power_facts(pareto, point, sets)
        problems.extend(point_problems)
    return tuple(problems)


def maximal_engagement_problems(pareto: Pareto) -> tuple[str, ...]:
    """§9.1's maximal engagement: `DP = floor(A_provisioned / A_replica)`.

    A point replicating past the provisioning, or below the maximum without
    a `dp_shortfall` that explains it, misstates the deployment §4.5.3
    normalizes against. Disaggregated deployments and points declaring no
    parallelism do not engage a replica and need no accelerator totals. Shared
    structural faults still appear once.

    Args:
        pareto (Pareto): The pareto whose point parallelism is checked.
    Returns:
        tuple[str, ...]: One line per fault, empty when each declared DP
            reaches its maximum or declares why not.
    """
    sets = _system_node_sets(pareto)
    shared_problems = _shared_node_set_problems(sets)
    if shared_problems:
        return tuple(shared_problems)
    parallelisms = [_point_parallelism(point)[0] for point in pareto.points]
    if not any(
        parallelism is not None and not parallelism.disaggregated
        for parallelism in parallelisms
    ):
        return ()
    provisioned, provisioning_problems = _a_provisioned(pareto, sets)
    if provisioning_problems:
        return tuple(provisioning_problems)
    assert provisioned is not None
    problems: list[str] = []
    for point, parallelism in zip(pareto.points, parallelisms, strict=True):
        if parallelism is None or parallelism.disaggregated:
            continue
        replica = parallelism.replica
        dp = parallelism.data_parallel
        dp_max = provisioned // replica
        if dp > dp_max:
            problems.append(
                f"c{point.concurrency}: DP {dp} engages {dp * replica} of "
                f"{provisioned} provisioned accelerators (max DP {dp_max})"
            )
            continue
        shortfall = point.dp_shortfall
        if dp == dp_max:
            if shortfall is not None:
                problems.append(
                    f"c{point.concurrency}: dp_shortfall declares no shortfall "
                    f"at maximum DP {dp}"
                )
            continue
        if shortfall is None:
            problems.append(
                f"c{point.concurrency}: DP {dp} below floor({provisioned} / "
                f"{replica}) = {dp_max} without a dp_shortfall"
            )
        else:
            dp_actual = _positive_integer(shortfall.get("dp_actual"))
            dp_formula = _positive_integer(shortfall.get("dp_formula"))
            if dp_actual is None or dp_formula is None:
                problems.append(
                    f"c{point.concurrency}: dp_shortfall.dp_actual and "
                    "dp_formula must be positive integers"
                )
            elif dp_actual != dp or dp_formula != dp_max:
                problems.append(
                    f"c{point.concurrency}: dp_shortfall names DP "
                    f"{dp_actual}/{dp_formula} where the declaration is "
                    f"{dp}/{dp_max}"
                )
            if (
                not isinstance(shortfall.get("reason"), str)
                or not shortfall["reason"].strip()
            ):
                problems.append(
                    f"c{point.concurrency}: below-maximum DP {dp} declares no "
                    f"non-blank dp_shortfall.reason"
                )
    return tuple(problems)


def _a_provisioned(
    pareto: Pareto, sets: list[_NodeSet] | None = None
) -> tuple[int | None, list[str]]:
    """The validated provisioned accelerator count and descriptor problems."""
    sets = _system_node_sets(pareto) if sets is None else sets
    counts: list[tuple[int, int]] = []
    problems: list[str] = []
    for node_set in sets:
        problems.extend(node_set.problems())
        if node_set.nodes is not None and node_set.accelerators is not None:
            counts.append((node_set.nodes, node_set.accelerators))
    if problems:
        return None, problems
    if not counts:
        return None, [
            "system_power.json needs at least one node set to derive A_provisioned"
        ]
    return sum(nodes * accelerators for nodes, accelerators in counts), []


def _float_value(value: Any) -> float | None:
    """Decode one numeric value without allowing float overflow to escape."""
    decoded = decode_number(value, "float")
    if isinstance(decoded, bool) or not isinstance(decoded, int | float):
        return None
    try:
        return float(decoded)
    except OverflowError:
        return None


def _positive_float(value: Any, name: str) -> float:
    """Decode one finite positive float, naming its artifact field on failure."""
    number = _float_value(value)
    if number is None or not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} needs a finite positive number, got {value!r}")
    return number


def _sourced_power(value: Any, unit: str, name: str) -> float:
    """Read one sourced power value in its declared unit."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a sourced power block")
    return _positive_float(value.get(unit), f"{name}.{unit}")


def _overhead_fraction(power: Mapping[str, Any]) -> float:
    """The policy cooling overhead for component-based power."""
    cooling = power.get("cooling")
    if cooling == "liquid":
        return 0.30
    if cooling == "air":
        return 0.50
    raise ValueError("cooling must be 'liquid' or 'air' for component power")


def _component_power(components: Mapping[str, Any], name: str) -> float:
    """One CPU or accelerator block's per-node power in kW."""
    block = components.get(name)
    if not isinstance(block, Mapping):
        raise ValueError(f"components.{name} must be a block")
    count = _positive_integer(block.get("count_per_node"))
    if count is None:
        raise ValueError(f"components.{name}.count_per_node must be positive")
    watts = _sourced_power(
        block.get("tdp_per_unit"), "value_w", f"components.{name}.tdp_per_unit"
    )
    return (watts / 1000) * count


def _scale_up_power(components: Mapping[str, Any]) -> float:
    """One node's scale-up network power in kW."""
    network = components.get("scale_up_network")
    if not isinstance(network, Mapping):
        raise ValueError("components.scale_up_network must be a block")
    method = network.get("method")
    if method == "none":
        return 0.0
    if method == "declared_tdp":
        count = _positive_integer(network.get("switch_count"))
        if count is None:
            raise ValueError(
                "components.scale_up_network.switch_count must be positive"
            )
        watts = _sourced_power(
            network.get("tdp_per_switch"),
            "value_w",
            "components.scale_up_network.tdp_per_switch",
        )
        return (watts / 1000) * count
    if method == "bandwidth_estimate":
        bandwidth = _positive_float(
            network.get("aggregate_bandwidth_tbps"),
            "components.scale_up_network.aggregate_bandwidth_tbps",
        )
        energy = _sourced_power(
            network.get("energy_per_bit_pj"),
            "value_pj",
            "components.scale_up_network.energy_per_bit_pj",
        )
        # Decimal bytes, eight bits per byte, and watts-to-kilowatts combine
        # to a net division by 125. Scale bandwidth by that factor, or apply
        # it after a small bandwidth product, to avoid intermediate overflow
        # and energy-first underflow. Do not apply switch_count again.
        if bandwidth >= 1.0:
            return (bandwidth / 125) * energy
        return bandwidth * energy / 125
    raise ValueError("components.scale_up_network.method is unsupported")


def _component_node_power(node_set: _NodeSet, power: Mapping[str, Any]) -> float:
    """One component-sum node's power, including cooling overhead, in kW."""
    components = node_set.descriptor.get("components")
    if not isinstance(components, Mapping):
        raise ValueError(f"node set {node_set.label} needs component power evidence")
    if "combined_cpu_accelerator" in components:
        major = (
            _sourced_power(
                components["combined_cpu_accelerator"],
                "value_w",
                "components.combined_cpu_accelerator",
            )
            / 1000
        )
    else:
        major = _component_power(components, "cpu") + _component_power(
            components, "accelerator"
        )
    major += _scale_up_power(components)
    return major * (1 + _overhead_fraction(power))


def _scale_out_power(
    power: Mapping[str, Any], switch_fraction: float
) -> tuple[float, float]:
    """Engaged switch kW and counted NIC kW per node for scale-out fabric."""
    scale_out = power.get("scale_out")
    if not isinstance(scale_out, Mapping) or not isinstance(
        scale_out.get("present"), bool
    ):
        raise ValueError("scale_out.present must declare the scale-out fabric")
    if not scale_out["present"]:
        return 0.0, 0.0
    switches = scale_out.get("switches")
    if not isinstance(switches, list):
        raise ValueError("scale_out.switches must be a list")
    switch_kw: list[float] = []
    for switch in switches:
        if not isinstance(switch, Mapping):
            raise ValueError("scale_out.switches entries must be blocks")
        count = _positive_integer(switch.get("count"))
        if count is None:
            raise ValueError("scale_out switch count must be positive")
        switch_kw.append(
            (
                _sourced_power(
                    switch.get("power_per_switch"),
                    "value_w",
                    "scale_out switch power_per_switch",
                )
                / 1000
            )
            * switch_fraction
            * count
        )
    nics = scale_out.get("nics")
    if not isinstance(nics, Mapping) or not isinstance(nics.get("counted"), bool):
        raise ValueError("scale_out.nics.counted must be declared")
    nic_node_kw = 0.0
    if nics["counted"]:
        count = _positive_integer(nics.get("count_per_node"))
        if count is None:
            raise ValueError("scale_out.nics.count_per_node must be positive")
        nic_watts = _sourced_power(
            nics.get("tdp_per_nic"), "value_w", "scale_out.nics.tdp_per_nic"
        )
        nic_node_kw = (nic_watts / 1000) * count * (1 + _overhead_fraction(power))
    return math.fsum(switch_kw), nic_node_kw


def _node_power_kw(
    node_set: _NodeSet, power: Mapping[str, Any], nic_node_kw: float
) -> float:
    """One provisioned node's power `P_s / N_s`, including counted NICs."""
    method = node_set.descriptor.get("power_method")
    if method == "published_system":
        node_kw = _sourced_power(
            node_set.descriptor.get("published_power"),
            "value_kw",
            f"node set {node_set.label} published_power",
        )
    elif method == "node_scaling":
        rack_kw = _sourced_power(
            node_set.descriptor.get("published_power"),
            "value_kw",
            f"node set {node_set.label} published_power",
        )
        rack_nodes = _positive_integer(
            node_set.descriptor.get("nodes_in_published_rack")
        )
        if rack_nodes is None:
            raise ValueError(f"node set {node_set.label} needs nodes_in_published_rack")
        # P_s / N_s cancels the provisioned count in node_scaling. Keeping it
        # cancelled avoids overflowing P_s before the point fraction is applied.
        node_kw = rack_kw / rack_nodes
    elif method == "component_sum":
        node_kw = _component_node_power(node_set, power)
    else:
        raise ValueError(f"node set {node_set.label} has no per-set power evidence")
    return node_kw + nic_node_kw


def _system_provisioned_kw(power: Mapping[str, Any], sets: list[_NodeSet]) -> float:
    """Compute the system denominator when no scalar total is declared.

    Appendix E gives a sourced declaration precedence over the computed block.
    Legacy artifacts can supply the derived scalar directly. Otherwise, combine
    per-node power and the complete scale-out switch term before node scaling.
    """
    if "declared_provisioned_power" in power:
        return _sourced_power(
            power["declared_provisioned_power"],
            "value_kw",
            "declared_provisioned_power",
        )
    if "provisioned_power_kw" in power:
        return _positive_float(power["provisioned_power_kw"], "provisioned_power_kw")
    has_method = any(
        node_set.descriptor.get("power_method") is not None for node_set in sets
    )
    computed = power.get("computed")
    if not has_method:
        if isinstance(computed, Mapping) and "total_system_power_w" in computed:
            return (
                _positive_float(
                    computed["total_system_power_w"],
                    "computed.total_system_power_w",
                )
                / 1000.0
            )
        raise ValueError("needs provisioned power or per-node power evidence")
    switch_kw, nic_node_kw = _scale_out_power(power, 1.0)
    node_kw = math.fsum(
        _node_power_kw(node_set, power, nic_node_kw) * node_set.nodes
        for node_set in sets
        if node_set.nodes is not None
    )
    if any(node_set.nodes is None for node_set in sets):
        problems = [
            problem
            for node_set in sets
            for problem in node_set.problems(include_accelerators=False)
        ]
        raise ValueError(problems[0] if problems else "has invalid node provisioning")
    kw = node_kw + switch_kw
    if not math.isfinite(kw) or kw <= 0:
        raise ValueError("computed provisioned power must be finite and positive")
    return kw


def _point_denominator_kw(
    point: Point,
    parallelism: _Parallelism | None,
    power: Mapping[str, Any],
    provisioned_kw: float,
    sets: list[_NodeSet],
    split: tuple[tuple[str, int], ...] | None,
) -> float:
    """Compute §4.5.3's point denominator without intermediate rounding."""
    if point.nodes_used is None:
        return round(provisioned_kw, 2)
    if not sets:
        raise ValueError("has no provisioned node sets")
    engaged = dict(split) if split is not None else {}
    if split is not None and parallelism is not None and not parallelism.disaggregated:
        # A declared allocation over-engages whole nodes when its accelerator
        # capacity exceeds A_used. Cap it in declaration order, using each
        # engaged node type's own accelerator count for the ceiling division.
        by_ensemble = {node_set.ensemble: node_set for node_set in sets}
        remaining = parallelism.accelerators_used
        engaged = {}
        for ensemble, declared_nodes in split:
            node_set = by_ensemble[ensemble]
            accelerators = node_set.accelerators
            if accelerators is None:
                problems = node_set.problems()
                raise ValueError(problems[0])
            allocated = min(declared_nodes * accelerators, remaining)
            engaged[ensemble] = -(-allocated // accelerators)
            remaining -= allocated
    allocations: list[tuple[_NodeSet, int]] = []
    for node_set in sets:
        if node_set.ensemble is None or node_set.nodes is None:
            problems = node_set.problems()
            raise ValueError(problems[0] if problems else "has an invalid node set")
        # An omitted declaration returned above. An explicit empty allocation
        # leaves every set at zero engaged nodes.
        used = engaged.get(node_set.ensemble, 0)
        allocations.append((node_set, used))
    if len(allocations) == 1:
        node_set, used = allocations[0]
        if node_set.nodes is None:
            raise ValueError(f"node set {node_set.label} needs nodes_provisioned")
        # Scale before multiplying so a large finite power cannot overflow
        # merely because the multiplication precedes the node-count division.
        return round(provisioned_kw * (used / node_set.nodes), 2)
    if all(used == node_set.nodes for node_set, used in allocations):
        return round(provisioned_kw, 2)
    total_nodes = sum(
        node_set.nodes for node_set, _ in allocations if node_set.nodes is not None
    )
    used_nodes = sum(used for _, used in allocations)
    switch_kw, nic_node_kw = _scale_out_power(power, used_nodes / total_nodes)
    node_powers = [
        _node_power_kw(node_set, power, nic_node_kw) for node_set, _ in allocations
    ]
    scaled_sets = math.fsum(
        node_kw * used
        for node_kw, (_, used) in zip(node_powers, allocations, strict=True)
    )
    kw = scaled_sets + switch_kw
    if not math.isfinite(kw) or kw <= 0:
        raise ValueError("must be finite and positive")
    return round(kw, 2)


def tps_per_kw_mismatches(pareto: Pareto) -> tuple[str, ...]:
    """§9.1's per-point denominator: `system_tps_per_kw = system_tps / point_power_kw`.

    Homogeneous points scale total provisioned power by their node fraction.
    Heterogeneous points scale each set's power and the scale-out switch term as
    §4.5.3 specifies. Invalid allocation or per-set evidence is a mismatch, never
    an approximation. Stored efficiencies are optional. The checker logs the
    derived point kW and efficiency in their absence. Comparison accepts either
    the exact one-decimal report or one percent relative tolerance.

    Args:
        pareto (Pareto): The pareto whose power evidence is checked.
    Returns:
        tuple[str, ...]: One line per invalid denominator or inconsistent
            stored efficiency.
    """
    power, _ = _system_power(pareto)
    if power is None:
        return ()
    sets = _system_node_sets(pareto)
    try:
        provisioned_kw = _system_provisioned_kw(power, sets)
    except (ValueError, ArithmeticError) as error:
        return tuple(f"c{point.concurrency}: {error}" for point in pareto.points)
    mismatches: list[str] = []
    for point in pareto.points:
        parallelism, split, declaration_problems = _point_power_facts(
            pareto, point, sets, include_parallelism_problems=False
        )
        if declaration_problems:
            mismatches.extend(declaration_problems)
            continue
        if point.system_tps is None:
            continue
        summary = point.node.read("result_summary.json")[0] if point.node else None
        stored = (
            _float_value(summary.get("system_tps_per_kw"))
            if isinstance(summary, Mapping)
            else None
        )
        if stored is not None and not math.isfinite(stored):
            mismatches.append(
                f"c{point.concurrency}: system_tps_per_kw reads non-finite ({stored})"
            )
            continue
        try:
            kw = _point_denominator_kw(
                point, parallelism, power, provisioned_kw, sets, split
            )
        except (ValueError, ArithmeticError) as error:
            mismatches.append(f"c{point.concurrency}: point_power_kw {error}")
            continue
        if kw <= 0:
            mismatches.append(
                f"c{point.concurrency}: point_power_kw rounds to zero at "
                f"{point.system_tps} system_tps"
            )
            continue
        try:
            derived = float(point.system_tps) / kw
        except (OverflowError, ZeroDivisionError):
            derived = math.inf
        if not math.isfinite(derived):
            mismatches.append(
                f"c{point.concurrency}: point_power_kw implies non-finite "
                "system_tps_per_kw"
            )
            continue
        if stored is None:
            if isinstance(summary, Mapping) and "system_tps_per_kw" in summary:
                mismatches.append(
                    f"c{point.concurrency}: system_tps_per_kw reads invalid"
                )
            else:
                logger.info(
                    "c%s: point_power_kw %.2f kW gives system_tps_per_kw %.4f",
                    point.concurrency,
                    kw,
                    derived,
                )
            continue
        if (
            stored != round(derived, 1)
            and abs(stored - derived) / max(abs(derived), 1e-9) > 0.01
        ):
            mismatches.append(
                f"c{point.concurrency}: system_tps_per_kw {stored} against "
                f"{derived:.4f} (system_tps {point.system_tps} / {kw:.2f} kW)"
            )
    return tuple(mismatches)


def _system_power(pareto: Pareto) -> tuple[Mapping[str, Any] | None, str | None]:
    """The system's `system_power.json` value and parse error, both optional."""
    if pareto.node is None or pareto.node.parent is None:
        return None, None
    value, error = pareto.node.parent.read("system_power.json")
    return (value if isinstance(value, Mapping) else None), error


@dataclass(frozen=True)
class _Parallelism:
    """One point's §8.2 parallelism: `A_replica = TP x PP x EP`, `A_used = DP x A_replica`."""

    tensor_parallel: int = 1
    pipeline_parallel: int = 1
    expert_parallel: int = 1
    data_parallel: int = 1
    disaggregated: bool = False

    @property
    def replica(self) -> int:
        """§4.5.3's `A_replica = TP x PP x EP`."""
        return self.tensor_parallel * self.pipeline_parallel * self.expert_parallel

    @property
    def accelerators_used(self) -> int:
        """§4.5.3's `accelerators_used = DP x A_replica`."""
        return self.data_parallel * self.replica


_PARALLELISM_FIELDS = (
    "tensor_parallel",
    "pipeline_parallel",
    "expert_parallel",
    "data_parallel",
    "disaggregated",
)


def _point_parallelism(point: Point) -> tuple[_Parallelism | None, list[str]]:
    """The validated parallelism record and one problem per invalid factor.

    Omitted factors default to one. A present factor must decode to a positive
    integer. An invalid record never reaches multiplication or a policy row.
    """
    desc = point.system_desc
    if not any(name in desc for name in _PARALLELISM_FIELDS):
        return None, []

    factors: dict[str, int] = {}
    problems: list[str] = []
    for name in (
        "tensor_parallel",
        "pipeline_parallel",
        "expert_parallel",
        "data_parallel",
    ):
        if name not in desc:
            factors[name] = 1
            continue
        value = decode_number(desc[name], "int")
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            factors[name] = value
        else:
            problems.append(f"c{point.concurrency}: {name} must be a positive integer")
    if problems:
        return None, problems
    declared_disaggregation = desc.get("disaggregated")
    numeric_disaggregation = decode_number(declared_disaggregation, "int")
    return (
        _Parallelism(
            tensor_parallel=factors["tensor_parallel"],
            pipeline_parallel=factors["pipeline_parallel"],
            expert_parallel=factors["expert_parallel"],
            data_parallel=factors["data_parallel"],
            disaggregated=declared_disaggregation is True
            or (
                isinstance(numeric_disaggregation, int)
                and not isinstance(numeric_disaggregation, bool)
                and numeric_disaggregation > 1
            ),
        ),
        [],
    )
