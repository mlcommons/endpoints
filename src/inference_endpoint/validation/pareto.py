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

"""The per-pareto derivation unit and its lazy derived fields.

Endpoints Rules source (pinned):
https://github.com/mlcommons/endpoints_policies/blob/4ba8224dc746/endpoints_rules.md

`Pareto` (or `curve`) is the contents of `results/<system>/<model>/`.
Every policy derivation is computed per Pareto:
 - Policy §5.6 caps "a single submission's pareto"
 - Policy §5.4 lets different paretos choose different `c_min_override`s
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from inference_endpoint.validation.accuracy import (
    accuracy_band_carriers as _accuracy_band_carriers,
)
from inference_endpoint.validation.accuracy import (
    accuracy_gate_misses as _accuracy_gate_misses,
)
from inference_endpoint.validation.accuracy import (
    accuracy_uncovered_regions as _accuracy_uncovered_regions,
)
from inference_endpoint.validation.accuracy import (
    entryless_accuracy_points as _entryless_accuracy_points,
)
from inference_endpoint.validation.accuracy import (
    excess_accuracy_results as _excess_accuracy_results,
)
from inference_endpoint.validation.accuracy import (
    offline_points_missing_accuracy as _offline_points_missing_accuracy,
)
from inference_endpoint.validation.agentic import (
    agentic_inline_accuracy_misses as _agentic_inline_accuracy_misses,
)
from inference_endpoint.validation.agentic import (
    agentic_osl_band_misses as _agentic_osl_band_misses,
)
from inference_endpoint.validation.agentic import (
    agentic_swebench_accuracy_misses as _agentic_swebench_accuracy_misses,
)
from inference_endpoint.validation.catalog import Catalog
from inference_endpoint.validation.point import Point
from inference_endpoint.validation.power import (
    maximal_engagement_problems as _maximal_engagement_problems,
)
from inference_endpoint.validation.power import (
    nodes_used_problems as _nodes_used_problems,
)
from inference_endpoint.validation.power import (
    tps_per_kw_mismatches as _tps_per_kw_mismatches,
)
from inference_endpoint.validation.regions import (
    MANDATORY_REGIONS,
    RegionKind,
    Regions,
)
from inference_endpoint.validation.seed_checks import (
    seed_adoption_misses as _seed_adoption_misses,
)
from inference_endpoint.validation.seed_checks import (
    seed_runtime_mismatch_points as _seed_runtime_mismatch_points,
)
from inference_endpoint.validation.seed_checks import (
    unknown_seed_sets as _unknown_seed_sets,
)
from inference_endpoint.validation.sentinels import MISSING
from inference_endpoint.validation.structure import (
    input_shape as _input_shape,
)
from inference_endpoint.validation.structure import (
    structure_misses as _structure_misses,
)
from inference_endpoint.validation.structure import (
    unresolved_shared_paths as _unresolved_shared_paths,
)
from inference_endpoint.validation.throughput import (
    accounting_mismatch_points as _accounting_mismatch_points,
)
from inference_endpoint.validation.throughput import (
    system_tps_mismatch_points as _system_tps_mismatch_points,
)
from inference_endpoint.validation.throughput import (
    tps_per_user_mismatches as _tps_per_user_mismatches,
)
from inference_endpoint.validation.throughput import (
    tps_utilization_mismatch_points as _tps_utilization_mismatch_points,
)
from inference_endpoint.validation.tree import Node

if TYPE_CHECKING:
    from inference_endpoint.config.seed_policy import SeedPolicy

# §5.6: "the total number of measurement points on a single submission's
# pareto" may not exceed 32.
POINT_CAP = 32

# §5.7.2: the dedicated Offline run's system_tps must reach 0.98x the C_max
# point's.
OFFLINE_TPS_RATIO = 0.98

# §5.3: one mandatory point per concurrency region (Ultra Low, Low, Medium,
# High), three submitter's-choice points, and -- non-agentic -- one Offline
# run. §4.3's accuracy count N is the mandatory-point count (4 + the Offline
# slot); §5.3's minimum point count adds the three choice points.
MANDATORY_REGION_COUNT = 4
SUBMITTERS_CHOICE_COUNT = 3


@dataclass(frozen=True)
class Pareto:
    """Results of benchmark along pareto curve, stored in `results/<system>/<model>/`.

    Args:
        system_desc (Mapping[str, Any]): The declared facts shared by the pareto's
            points: `max_supported_concurrency` and `c_min_override`, both §8.3 fields.
        points (Sequence[Point]): The ordered `Point`s of one pareto.
        node (Node | None): The tree's pareto node when built from an upload
            (`Pareto.from_nodes`). `None` for a hand-built derivation-only Pareto
            (`Pareto(system_desc, points)`), whose points carry no node and which
            `Finding.collect` refuses to walk.
    """

    system_desc: Mapping[str, Any] = field(hash=False)
    points: Sequence[Point]
    # The tree's pareto node when built from an upload (`Pareto.from_nodes`);
    # `None` for a derivation-only hand-built Pareto.
    node: Node | None = None

    def __post_init__(self) -> None:
        # frozen dataclass: object.__setattr__ is the only sanctioned mutation.
        object.__setattr__(self, "points", tuple(self.points))
        self._validate_shape()

    @classmethod
    def from_nodes(cls, node: Node) -> Pareto:
        """The Pareto one `<system>/<model>` node's run directories declare.

        The pareto's §5.5 regions latch onto its tree node here, so the
        `regions` namespace reaches every row below it (`Node.scopes` reads the
        nearest ancestor's regions).

        Args:
            node (Node): The `<system>/<model>` pareto node.
        Returns:
            Pareto: The pareto of the node's run directories, with its §5.5
                regions latched onto `node`.
        """
        points = tuple(Point.from_node(child) for child in node.children)
        pareto = cls(_shared_facts(points, node.dir), points, node=node)
        node.regions = pareto.regions()
        return pareto

    def _validate_shape(self) -> None:
        """Fail loud on shapes the derivations would trip over mid-report.

        These are rule violations, not parse errors (Endpoints Policy §9.1's
        Offline-point-present and Max-concurrency-declared rows). Each message
        names its row until they reach the report as findings.

        Raises:
            ValueError: When the pareto has no measurement point. When its points
                do not declare one integer `max_supported_concurrency` (§9.1, Max
                concurrency declared). When more than one point carries an `offline`
                declaration (§9.1, Offline point present). When an `elected` declaration
                sits off the C_max point (§9.1, Offline point present). When a
                dedicated Offline run lacks exactly one C_max point (§9.1,
                Offline ordering). When points disagree on `model_name`
                (§8.5, Curve Consistency; §8.3, Measurement Point).
        """
        if not self.points:
            raise ValueError("a pareto needs at least one measurement point")
        c_max = self.system_desc.get("max_supported_concurrency")
        if (
            isinstance(c_max, bool)
            or not isinstance(c_max, int)
            or self.points[0].system_desc.get("max_supported_concurrency") != c_max
        ):
            raise ValueError(
                "a pareto's points must declare one integer "
                "max_supported_concurrency (Endpoints Policy §8.3; §9.1, "
                "Max concurrency declared)"
            )
        model_name = self.points[0].model_name
        if any(point.model_name != model_name for point in self.points):
            raise ValueError(
                "every point of one pareto must declare the same model_name "
                "(Endpoints Policy §8.5, Curve Consistency; "
                "§8.3, Measurement Point)"
            )
        declared, elected, dedicated = self._offline_partition()
        if len(declared) > 1:
            raise ValueError(
                "exactly one point may carry an `offline` declaration "
                "(Endpoints Policy §9.1, Offline point present)"
            )
        if elected:
            point = elected[0]
            if point.concurrency != c_max:
                raise ValueError(
                    "an `elected` declaration must sit on the C_max point "
                    "(Endpoints Policy §9.1, Offline point present)"
                )
        if dedicated:
            rivals = [
                p
                for p in self.points
                if p is not dedicated[0] and p.concurrency == c_max
            ]
            if len(rivals) != 1:
                raise ValueError(
                    "a dedicated Offline run needs exactly one C_max point "
                    "(Endpoints Policy §9.1, Offline ordering)"
                )

    def _offline_partition(self) -> tuple[list[Point], list[Point], list[Point]]:
        """`(declared, elected, dedicated)` over the `offline` declaration field."""
        declared = [p for p in self.points if p.offline is not None]
        elected = [p for p in declared if p.offline == "elected"]
        dedicated = [p for p in declared if p.offline == "dedicated"]
        return declared, elected, dedicated

    def _c_max_point(self, exclude: Point | None = None) -> Point:
        """The unique non-`exclude` point at `concurrency == M` (validated at build)."""
        c_max = self.system_desc["max_supported_concurrency"]
        return next(
            p for p in self.points if p is not exclude and p.concurrency == c_max
        )

    def regions(self) -> Regions:
        """This pareto's §5.5 regions (`c_min_override`-aware, one source per pareto)."""
        return Regions.for_pareto(
            self.system_desc, [point.concurrency for point in self.points]
        )

    def point_cap(self) -> bool:
        """Whether Endpoints Policy §5.6's point cap holds (<= 32 points per pareto).

        `Pareto({...}, [...32 points]).point_cap()` -> True (verified:
        `32 <= 32`). 33 points -> False.

        Returns:
            bool: Whether the pareto holds at most `POINT_CAP` (32) measurement
                points. The dedicated Offline point counts.
        """
        return len(self.points) <= POINT_CAP

    def out_of_range_points(self, regions: Regions) -> tuple[Point, ...]:
        """Fixed-concurrency points outside `regions.coverage` (§9.1's Concurrency-in-range row).

        "Flag out-of-range points" (§9.1's Concurrency-in-range row of the
        compliance checklist) flags a point whose concurrency falls outside
        every valid region, the 10% High Concurrency margin included. A
        dedicated Offline point is exempt: it "is not a fixed-concurrency
        point" (§5.7.2) and its `concurrency` is the performance dataset's
        cardinality (§5.7), so no region judges it.

        Args:
            regions (Regions): The pareto's §5.5 `Regions`, taken rather than
                recomputed so one derivation source stays.
        Returns:
            tuple[Point, ...]: The fixed-concurrency points whose concurrency
                falls outside `regions.coverage`. Empty when every fixed-concurrency
                point is in range.
        """
        return tuple(
            p
            for p in self.points
            if p.offline != "dedicated" and p.concurrency not in regions.coverage()
        )

    def offline_ordering(self) -> bool | None:
        """Whether the dedicated Offline run meets Endpoints Policy §5.7.2's two clauses.

        `system_tps(Offline) >= OFFLINE_TPS_RATIO * system_tps` at the C_max
        point, and `concurrency(Offline) >= C_max` (the declared
        `max_supported_concurrency`). Mixed/multiple declarations and a missing
        C_max point are refused at build (`Pareto._validate_shape`), so this
        derivation's value is always meaningful.

        Returns:
            bool | None: True when both §5.7.2 clauses hold. False when either
                fails. `None` when not applicable: the point is `elected`, or no
                `offline` declaration is present at all (agentic benchmarks).
        """
        declared, elected, _ = self._offline_partition()
        if elected or not declared:
            return None
        offline_point = declared[0]
        c_max = self.system_desc["max_supported_concurrency"]
        c_max_point = self._c_max_point(exclude=offline_point)
        return (
            offline_point.system_tps >= OFFLINE_TPS_RATIO * c_max_point.system_tps
            and offline_point.concurrency >= c_max
        )

    def agentic(self) -> bool:
        """Whether this pareto is an agentic benchmark, from the catalog first.

        §5.7/§4.3 care whether the benchmark is agentic (the Offline point and
        the fifth accuracy run apply to non-agentic only). The declared
        `model_name` keys the catalog's `agentic` flag, so a missing Offline
        declaration is a finding rather than a redefinition of the minimum. A
        pareto with no catalog entry (no ruleset, an unknown model, or a
        hand-built pareto) falls back to the declared shape: an `offline`
        declaration reads as non-agentic, its absence as agentic.

        Returns:
            bool: The catalog's flag for the declared model, else the declared
                shape's reading.
        """
        entry = self._catalog_entry()
        if entry is not None:
            return bool(entry.get("agentic", False))
        return not any(p.offline is not None for p in self.points)

    def token_output(self) -> bool:
        """Whether this pareto's benchmark answers in tokens, from the catalog first.

        §4.1's TPOT and output-token metrics need a token stream. A video
        benchmark (the catalog entry's `frames_per_sample`) answers with a
        file, so its points are checked on latency instead. A pareto with no
        catalog entry reads as a token benchmark: the strict side, so a
        missing ruleset never switches the token checks off.

        Returns:
            bool: False for a catalog model with a numeric `frames_per_sample`
                (`Catalog.frames_per_sample`, the test each point's frame rate
                uses too), True otherwise.
        """
        catalog = self._catalog()
        if catalog is None:
            return True
        return catalog.frames_per_sample(self._model_name()) is None

    def model_count(self) -> int:
        """How many distinct `model_name`s the pareto's points declare.

        One pareto is one model's curve: the pareto-level facts (`agentic`,
        `token_output`) read the first declared name, and each point's catalog
        checks (frame rate, accuracy gate, fixed latent) read its own, which is
        sound only when every point declares the same one. A point without a
        usable name (missing, empty or not a string) counts as one more name,
        so it cannot step out of its model's checks.

        Returns:
            int: The distinct declared names; 1 for a well-formed pareto.
        """
        return len({p.model_name or None for p in self.points})

    def _catalog(self) -> Catalog | None:
        """The ruleset catalog this pareto's tree was built with, if any."""
        if self.node is None:
            return None
        return self.node.root().ruleset

    def seed_policy(self) -> SeedPolicy:
        """The official policy, or a refusal without a catalog and cohort identity."""
        catalog = self._catalog()
        if catalog is None or catalog.initial_cohort is None:
            raise ValueError(
                "seed-policy checks without a catalog or declared cohort identity "
                "are refused. Use Cohort.from_directory() with a cohort manifest "
                "and catalog."
            )
        return catalog.seed_policy

    def _catalog_entry(self) -> Mapping[str, Any] | None:
        """The catalog entry for the pareto's declared model, if there is one."""
        catalog = self._catalog()
        model_name = self._model_name()
        if catalog is None or model_name is None:
            return None
        entry = catalog.models.get(model_name)
        return entry if isinstance(entry, Mapping) else None

    def structure_misses(self) -> tuple[str, ...]:
        """Captured submission-structure ruleset misses."""
        return _structure_misses(self)

    def input_shape(self) -> str:
        """Whether the captured input is a submission root or a system root."""
        return _input_shape(self)

    def unresolved_shared_paths(self) -> tuple[str, ...]:
        """Shared source and documentation pointers that do not resolve."""
        return _unresolved_shared_paths(self)

    def unknown_seed_sets(self) -> tuple[str, ...]:
        """Declared ids absent from the explicitly adopted seed policy."""
        return _unknown_seed_sets(self)

    def seed_adoption_misses(self) -> tuple[str, ...]:
        """Original-binding misses and amendments that changed the original set."""
        return _seed_adoption_misses(self)

    def seed_runtime_mismatch_points(self) -> tuple[int, ...]:
        """Concurrencies whose two recorded seeds do not match their chosen set."""
        return _seed_runtime_mismatch_points(self)

    def _model_name(self) -> str | None:
        """The `model_name` shared by this pareto's points, if declared."""
        return next((p.model_name for p in self.points if p.model_name), None)

    def point_count(self) -> int:
        """The pareto's measurement-point count (§5.3/§9.1's Point count)."""
        return len(self.points)

    def uncovered_regions(self) -> tuple[str, ...]:
        """The §5.4 mandatory regions no point lands in (coverage findings).

        "One point in each of the concurrency regions" (§5.3): a region is
        covered when a fixed-concurrency point's concurrency falls in it. The
        dedicated Offline run covers nothing (§5.7.2: it does not satisfy any
        region-coverage requirement) and the `margin` band is not a coverage
        region, so neither can satisfy the requirement.

        Returns:
            tuple[str, ...]: One `region` wire value per uncovered mandatory
                region, empty when every one is covered.
        """
        regions = self.regions()
        covered: set[RegionKind] = set()
        for point in self.points:
            if point.offline == "dedicated":
                continue
            kind = regions.covers(point.concurrency)
            if kind is not None:
                covered.add(kind)
        return tuple(kind.value for kind in MANDATORY_REGIONS if kind not in covered)

    def offline_points(self) -> tuple[Point, ...]:
        """The points carrying an `offline` declaration (§5.7's presence rule).

        Refused at build when more than one carries one, so a non-agentic
        pareto reads `1` here and an agentic pareto's ideal is `0`.
        """
        return tuple(self._offline_partition()[0])

    def accuracy_uncovered_regions(self) -> tuple[str, ...]:
        """The mandatory regions without usable validation evidence."""
        return _accuracy_uncovered_regions(self)

    def accuracy_gate_misses(self) -> tuple[str, ...]:
        """Accuracy evidence and target misses for this pareto's declared model."""
        return _accuracy_gate_misses(self, self._catalog(), self._model_name())

    def offline_points_missing_accuracy(self) -> tuple[int, ...]:
        """The Offline points without usable validation evidence."""
        return _offline_points_missing_accuracy(self)

    def excess_accuracy_results(self) -> tuple[str, ...]:
        """Validation results outside their permitted mandatory-point roles."""
        return _excess_accuracy_results(self)

    def entryless_accuracy_points(self) -> tuple[int, ...]:
        """The readable accuracy documents without usable validation entries."""
        return _entryless_accuracy_points(self)

    def nodes_used_problems(self) -> tuple[str, ...]:
        """Provision-allocation and parallelism evidence problems."""
        return _nodes_used_problems(self)

    def maximal_engagement_problems(self) -> tuple[str, ...]:
        """Evidence that data parallelism does not engage the available nodes."""
        return _maximal_engagement_problems(self)

    def tps_per_kw_mismatches(self) -> tuple[str, ...]:
        """Throughput-per-power values inconsistent with the declared evidence."""
        return _tps_per_kw_mismatches(self)

    def accounting_mismatch_points(self) -> tuple[int, ...]:
        """Points whose issued samples are not completed plus failed."""
        return _accounting_mismatch_points(self)

    def system_tps_mismatch_points(self) -> tuple[int, ...]:
        """Points whose whole-run conflicts with output tokens over duration."""
        return _system_tps_mismatch_points(self)

    def tps_utilization_mismatch_points(self) -> tuple[int, ...]:
        """Points whose utilization is inconsistent with the curve's peak."""
        return _tps_utilization_mismatch_points(self)

    def tps_per_user_mismatches(self) -> tuple[str, ...]:
        """Stored per-user throughput inconsistent with the TPOT evidence."""
        return _tps_per_user_mismatches(self)

    def agentic_inline_accuracy_misses(self) -> tuple[str, ...]:
        """The declared model's inline accuracy misses across performance points."""
        return _agentic_inline_accuracy_misses(self, self._catalog(), self._model_name())

    def agentic_swebench_accuracy_misses(self) -> tuple[str, ...]:
        """The declared model's four-role SWE-bench accuracy misses."""
        return _agentic_swebench_accuracy_misses(self, self._catalog(), self._model_name())

    def agentic_osl_band_misses(self) -> tuple[str, ...]:
        """The declared model's full-run OSL band misses."""
        return _agentic_osl_band_misses(self, self._catalog(), self._model_name())

    def structure_misses(self) -> tuple[str, ...]:
        """Captured layout problems, empty for system-only inputs."""
        return _structure_misses(self)

    def input_shape(self) -> str:
        """Whether this input was captured as a whole submission or one system."""
        return _input_shape(self)

    def unresolved_shared_paths(self) -> tuple[str, ...]:
        """Captured shared-path declarations that do not resolve under the root."""
        return _unresolved_shared_paths(self)

    def point_count_min(self) -> int:
        """Endpoints Policy §5.3's minimum point count this pareto needs.

        The four mandatory region points plus the three submitter's-choice
        points. A non-agentic pareto adds the Offline slot - one more distinct
        run (`8`), unless the submitter elects the C_max point as the Offline
        result, which carries no new run (`7`). An agentic pareto runs `7`
        (§5.7: no Offline point applies). Which shape the pareto is keys on
        `agentic()` (the catalog's flag for the declared model), so a
        non-agentic pareto that forgot its Offline declaration is short of
        `8`, not silently re-read as agentic.

        Returns:
            int: `MANDATORY_REGION_COUNT` + `SUBMITTERS_CHOICE_COUNT` (7), plus
                one for a non-agentic pareto with no `elected` declaration (`8`).
        """
        base = MANDATORY_REGION_COUNT + SUBMITTERS_CHOICE_COUNT
        if self.agentic():
            return base
        return base + (0 if any(p.offline == "elected" for p in self.points) else 1)

    def accuracy_run_count_requirement(self) -> int:
        """Endpoints Policy §4.3's accuracy result count `N` this pareto needs.

        "One per mandatory point": one per mandatory concurrency region (4)
        plus the Offline point for non-agentic benchmarks, hence `5`. Agentic
        paretos declare none (`4`); as with `point_count_min`, the shape keys
        on `agentic()`.

        Returns:
            int: `MANDATORY_REGION_COUNT` plus one for a non-agentic pareto
                (`5`); `MANDATORY_REGION_COUNT` alone for agentic paretos (`4`).
        """
        return MANDATORY_REGION_COUNT + (0 if self.agentic() else 1)

    def accuracy_band_carriers(self) -> dict[RegionKind, tuple[Point, ...]]:
        """Usable validation carriers by mandatory region."""
        return _accuracy_band_carriers(self)

    def accuracy_uncovered_regions(self) -> tuple[str, ...]:
        """Mandatory regions without a usable validation carrier."""
        return _accuracy_uncovered_regions(self)

    def accuracy_gate_misses(self) -> tuple[str, ...]:
        """Accuracy evidence and target misses for this pareto."""
        return _accuracy_gate_misses(self, self._catalog(), self._model_name())

    def offline_points_missing_accuracy(self) -> tuple[int, ...]:
        """Offline points lacking complete validation evidence."""
        return _offline_points_missing_accuracy(self)

    def excess_accuracy_results(self) -> tuple[str, ...]:
        """Validation results outside their permitted mandatory-point roles."""
        return _excess_accuracy_results(self)

    def entryless_accuracy_points(self) -> tuple[int, ...]:
        """Points whose accuracy document has no complete validation entries."""
        return _entryless_accuracy_points(self)

    def nodes_used_problems(self) -> tuple[str, ...]:
        """Node allocations that cannot hold the declared accelerator count."""
        return _nodes_used_problems(self)

    def maximal_engagement_problems(self) -> tuple[str, ...]:
        """Accelerator engagement declarations that violate the provisioned capacity."""
        return _maximal_engagement_problems(self)

    def tps_per_kw_mismatches(self) -> tuple[str, ...]:
        """Declared system TPS/kW values that differ from the derived rate."""
        return _tps_per_kw_mismatches(self)

    def tps_per_user_mismatches(self) -> tuple[str, ...]:
        """Declared per-user rates that differ from the TPOT P90 derivation."""
        return _tps_per_user_mismatches(self)

    def accounting_mismatch_points(self) -> tuple[int, ...]:
        """Points whose sample accounting does not fully drain."""
        return _accounting_mismatch_points(self)

    def system_tps_mismatch_points(self) -> tuple[int, ...]:
        """Points whose stored TPS differs from output tokens per second."""
        return _system_tps_mismatch_points(self)

    def tps_utilization_mismatch_points(self) -> tuple[int, ...]:
        """Points whose declared utilization differs from curve throughput share."""
        return _tps_utilization_mismatch_points(self)

    def derived(self) -> Mapping[str, Any]:
        """Named derivations for `derived.<name>` row refs, as a lazy mapping.

        The boundary rule for derivations ("named derivations on their subject,
        exposed as fields `Ref` reads"): the keys are `_DERIVATION_METHODS`'
            names - the Offline/point-count/region-coverage/accuracy-evidence facts a
        row cannot compute itself - each resolved via its own named method at
        first access and memoized (`DerivedFields`). An unlisted name ->
        `KeyError`.

        Returns:
            Mapping[str, Any]: The `DerivedFields` view over this pareto: the
                `_DERIVATION_METHODS` names are its keys, and nothing runs until
                a row names one.
        """
        return DerivedFields(self)


def _shared_facts(points: Sequence[Point], where: Path) -> Mapping[str, Any]:
    """The declared facts one pareto's points must agree on (§8.3/§5.4).

    Agreement is presence plus typed value: an omitted key, an explicit `null`
    and a value of another type are three different declarations, so a later
    run cannot smuggle an invalid override (e.g. `c_min_override: null`) past a
    comparison against the first run's spelling.
    """
    if not points:
        raise ValueError(f"{where} has no run directories (r<N>) to check")
    first = points[0].system_desc
    for point in points[1:]:
        for key in ("max_supported_concurrency", "c_min_override"):
            if not _same_declaration(first, point.system_desc, key):
                raise ValueError(
                    f"every point of {where} must declare the same {key} "
                    "(Endpoints Policy §8.3; §5.4, C_min override)"
                )
    return first


def _same_declaration(
    first: Mapping[str, Any], other: Mapping[str, Any], key: str
) -> bool:
    """Whether both descriptors declare `key` identically: presence and typed value."""
    if (key in first) != (key in other):
        return False
    if key not in first:
        return True
    first_value, other_value = first[key], other[key]
    # Same type exactly, not `isinstance`: `True` must not agree with `1`, nor
    # `16.0` with `16` -- the conflations this comparison exists to refuse.
    if type(first_value) is not type(other_value):  # noqa: E721
        return False
    return first_value == other_value


class DerivedFields(Mapping[str, Any]):
    """Lazy `derived.<name>` mapping: a derivation runs only when a row names it.

    `Ref.resolve` walks this like any namespace. `view["point_cap"]` ->
    `Pareto.point_cap()`'s value, memoized. `view["nope"]` -> `KeyError`, so
    `Ref.resolve` reports the field absent. Membership asks the known-names
    tables only and never runs a derivation, so one derivation's fail-loud
    `ValueError` reaches exactly the row that named it.

    Args:
        pareto (Pareto): The pareto whose named derivations this mapping exposes.
    """

    __slots__ = ("_pareto", "_cache")

    def __init__(self, pareto: Pareto) -> None:
        self._pareto = pareto
        self._cache: dict[str, Any] = {}

    def __getitem__(self, name: str) -> Any:
        """Value of `derived.<name>`: runs its derivation once, memoized."""
        if name in self._cache:
            return self._cache[name]
        try:
            method = _DERIVATION_METHODS[name]
        except KeyError:
            raise KeyError(name) from None
        value = method(self._pareto)
        self._cache[name] = value
        return value

    def __contains__(self, name: object) -> bool:
        """Whether `name` is a known derivation name. Never runs one."""
        return name in _DERIVATION_METHODS

    def __iter__(self) -> Iterator[str]:
        """Every known derivation name (the `derived.<name>` key set)."""
        return iter(_DERIVATION_METHODS)

    def __len__(self) -> int:
        return len(_DERIVATION_METHODS)


_DERIVATION_METHODS: dict[str, Callable[[Pareto], Any]] = {
    "offline_ordering": Pareto.offline_ordering,
    "point_cap": Pareto.point_cap,
    "point_count": Pareto.point_count,
    "point_count_min": Pareto.point_count_min,
    "accuracy_run_count": Pareto.accuracy_run_count,
    "accuracy_run_count_requirement": Pareto.accuracy_run_count_requirement,
    "accuracy_band_carriers": Pareto.accuracy_band_carriers,
    "accuracy_uncovered_regions": Pareto.accuracy_uncovered_regions,
    "accuracy_gate_misses": Pareto.accuracy_gate_misses,
    "offline_points_missing_accuracy": Pareto.offline_points_missing_accuracy,
    "excess_accuracy_results": Pareto.excess_accuracy_results,
    "entryless_accuracy_points": Pareto.entryless_accuracy_points,
    "agentic_inline_accuracy_misses": Pareto.agentic_inline_accuracy_misses,
    "agentic_swebench_accuracy_misses": Pareto.agentic_swebench_accuracy_misses,
    "agentic_osl_band_misses": Pareto.agentic_osl_band_misses,
    "uncovered_regions": Pareto.uncovered_regions,
    "offline_points": Pareto.offline_points,
    "agentic": Pareto.agentic,
    "token_output": Pareto.token_output,
    "model_count": Pareto.model_count,
    "nodes_used_problems": Pareto.nodes_used_problems,
    "maximal_engagement_problems": Pareto.maximal_engagement_problems,
    "tps_per_kw_mismatches": Pareto.tps_per_kw_mismatches,
    "tps_per_user_mismatches": Pareto.tps_per_user_mismatches,
    "accounting_mismatch_points": Pareto.accounting_mismatch_points,
    "system_tps_mismatch_points": Pareto.system_tps_mismatch_points,
    "tps_utilization_mismatch_points": Pareto.tps_utilization_mismatch_points,
    "structure_misses": Pareto.structure_misses,
    "input_shape": Pareto.input_shape,
    "unresolved_shared_paths": Pareto.unresolved_shared_paths,
    "unknown_seed_sets": Pareto.unknown_seed_sets,
    "seed_adoption_misses": Pareto.seed_adoption_misses,
    "seed_runtime_mismatch_points": Pareto.seed_runtime_mismatch_points,
    "out_of_range_points": lambda pareto: pareto.out_of_range_points(pareto.regions()),
}

# The `derived.<name>` names a row may name (single owner: the table above).
DERIVATION_NAMES: tuple[str, ...] = tuple(_DERIVATION_METHODS)
# These three derivations read the pinned policy through Pareto.seed_policy.
SEED_POLICY_DERIVATION_NAMES: frozenset[str] = frozenset(
    {"unknown_seed_sets", "seed_adoption_misses", "seed_runtime_mismatch_points"}
)
