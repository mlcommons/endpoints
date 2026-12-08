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

"""Accuracy-result readers and per-pareto validation derivations.

Endpoints Rules source (pinned):
https://github.com/mlcommons/endpoints_policies/blob/4ba8224dc746/endpoints_rules.md

The readers accept both shipped `accuracy_results.json` shapes. Coverage and
cardinality count only complete, finite validation entries. The gate reads all
non-inline entries so invalid present evidence produces misses rather than
disappearing. Native scorer declarations and artifact `score_units` determine
each dataset's normalization before sample-weighted aggregation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from inference_endpoint.evaluation.score_units import SCORER_SCORE_UNITS, ScoreUnit
from inference_endpoint.validation.refs import decode_number
from inference_endpoint.validation.regions import MANDATORY_REGIONS, RegionKind

if TYPE_CHECKING:
    from inference_endpoint.validation.catalog import Catalog
    from inference_endpoint.validation.pareto import Pareto
    from inference_endpoint.validation.point import Point


# Writer bookkeeping never supplies metric evidence.
_ACCURACY_META_KEYS: frozenset[str] = frozenset(
    {
        "breakdown",
        "complete",
        "dataset_name",
        "dataset_type",
        "duration_s",
        "extractor",
        "ground_truth_column",
        "n_missing_usage",
        "n_osl_samples",
        "n_osl_samples_client",
        "n_repeats",
        "num_repeats",
        "num_samples",
        "osl_tokenize_s",
        "output_sequence_lengths",
        "output_sequence_lengths_client",
        "response_counts",
        "score_units",
        "total_samples",
        "unit_samples",
    }
)

# The boolean records the canonical top-level mapping's direct metric fields.
_AccuracyItem = tuple[str | None, Mapping[str, Any], bool]


_AGENTIC_INLINE_DATASET = "agentic_combined"  # §4.3's inline performance dataset.


def _accuracy_entries(root: Any, *, canonical: bool = False) -> list[_AccuracyItem]:
    """The named entries in an `accuracy_scores` value.

    Args:
        root (Any): The document's `accuracy_scores` value.
        canonical (bool): Whether direct fields are metric evidence. Only the
            canonical top-level dataset mapping sets this flag. (Default: False)
    Returns:
        list[_AccuracyItem]: Each mapping-shaped entry, its dataset identity,
            and whether its direct fields can supply scores.
    """
    if isinstance(root, Mapping):
        return [
            (key if isinstance(key, str) else None, entry, canonical)
            for key, entry in root.items()
            if isinstance(entry, Mapping)
        ]
    if isinstance(root, Sequence) and not isinstance(root, str | bytes):
        return [
            (
                entry.get("dataset_name")
                if isinstance(entry.get("dataset_name"), str)
                else None,
                entry,
                canonical,
            )
            for entry in root
            if isinstance(entry, Mapping)
        ]
    return []


def _accuracy_document_entries(document: Mapping[str, Any]) -> list[_AccuracyItem]:
    """Return entries unless a present outer completion marker is not exactly true."""
    if "complete" in document and document["complete"] is not True:
        return []

    if "accuracy_scores" in document:
        return _accuracy_entries(document.get("accuracy_scores"))
    return _accuracy_entries(
        {
            key: entry
            for key, entry in document.items()
            if key not in _ACCURACY_META_KEYS
        },
        canonical=True,
    )


def load_accuracy_document_entries(
    point: Point,
) -> tuple[_AccuracyItem, ...]:
    """Load every dataset entry from one point's accuracy document.

    Both the sequence and mapping document forms preserve their dataset names.
    A missing, unreadable, or non-mapping document has no readable entries.
    Filtering for validation or inline roles is the caller's responsibility.

    Args:
        point (Point): The point whose parsed artifact is read.
    Returns:
        tuple[_AccuracyItem, ...]: All named entries in document order, without
            role or numeric-evidence filtering. Each boolean records whether its
            entry came from the canonical top-level mapping's direct metric fields.
    """
    if point.node is None:
        return ()
    value, error = point.node.read("accuracy_results.json")
    if error is not None or not isinstance(value, Mapping):
        return ()
    return tuple(_accuracy_document_entries(value))


def is_inline_accuracy_entry(name: str | None, entry: Mapping[str, Any]) -> bool:
    """Whether one entry supplies inline performance rather than validation.

    A present `dataset_type` determines the role. Only an untyped legacy entry
    uses the two naming aliases. The mapping key and member dataset name both
    participate in alias detection.

    Args:
        name (str | None): The mapping-key dataset name, if one was supplied.
        entry (Mapping[str, Any]): The dataset entry to classify.
    Returns:
        bool: Whether the entry is an inline performance candidate.
    """
    if "dataset_type" in entry:
        return entry["dataset_type"] == "performance"
    return name in (
        _AGENTIC_INLINE_DATASET,
        "performance",
    ) or entry.get("dataset_name") in (
        _AGENTIC_INLINE_DATASET,
        "performance",
    )


def _declared_accuracy_key(name: str | None, declared: Mapping[str, Any]) -> str | None:
    """Return the exact or unique set-prefix declaration matched by an entry."""
    if name is None:
        return None
    if name in declared:
        return name
    matches = [key for key in declared if name.startswith(f"{key}::")]
    return matches[0] if len(matches) == 1 else None


def _declared_accuracy_entries(
    entries: Sequence[_AccuracyItem],
    declared: Mapping[str, Any],
) -> tuple[list[_AccuracyItem], tuple[str, ...], tuple[str, ...]]:
    """Select one entry per declared set and identify missing and repeated sets."""
    if not declared:
        return list(entries), (), ()
    selected: list[_AccuracyItem] = []
    covered: set[str] = set()
    duplicates: set[str] = set()
    for item in entries:
        name = item[0]
        key = _declared_accuracy_key(name, declared)
        if key is None:
            continue
        if key in covered:
            duplicates.add(key)
            continue
        selected.append(item)
        covered.add(key)
    return (
        selected,
        tuple(sorted(set(declared) - covered)),
        tuple(sorted(duplicates)),
    )


def _entries_excluding_inline(
    entries: Sequence[_AccuracyItem],
) -> tuple[_AccuracyItem, ...]:
    """Keep only entries the shared role predicate identifies as validation."""
    return tuple(
        (name, entry, canonical)
        for name, entry, canonical in entries
        if not is_inline_accuracy_entry(name, entry)
    )


def _accuracy_validation_entries(point: Point) -> tuple[_AccuracyItem, ...]:
    """Keep all non-inline entries so invalid present evidence stays visible."""
    if point.node is None:
        return ()
    value, error = point.node.read("accuracy_results.json")
    if error is not None or not isinstance(value, Mapping):
        return ()
    return _entries_excluding_inline(_accuracy_document_entries(value))


def _raw_accuracy_scores(
    entry: Mapping[str, Any], *, canonical: bool
) -> list[tuple[Any, Any]]:
    """Return raw score items without consulting writer bookkeeping fields."""
    if "score" in entry:
        raw = entry["score"]
        if isinstance(raw, Mapping):
            return list(raw.items())
        return [("score", raw)]
    if not canonical:
        return []
    return [
        (key, value) for key, value in entry.items() if key not in _ACCURACY_META_KEYS
    ]


def _decoded_accuracy_score(value: Any) -> float | None:
    """Decode a score while retaining non-finite numbers for diagnosis."""
    decoded = decode_number(value, "float")
    if not isinstance(decoded, int | float) or isinstance(decoded, bool):
        return None
    try:
        return float(decoded)
    except OverflowError:
        return None


def _accuracy_entry_scores(
    entry: Mapping[str, Any], *, canonical: bool = False
) -> dict[str, float]:
    """Decode only the explicit score slot or canonical direct metrics."""
    scores: dict[str, float] = {}
    for key, value in _raw_accuracy_scores(entry, canonical=canonical):
        decoded = _decoded_accuracy_score(value)
        if decoded is not None:
            scores[str(key)] = decoded
    return scores


def _accuracy_score_problem(entry: Mapping[str, Any], *, canonical: bool) -> str | None:
    """Return the first absent or undecodable score field, if one exists."""
    items = _raw_accuracy_scores(entry, canonical=canonical)
    if not items:
        return "score"
    for metric, value in items:
        if _decoded_accuracy_score(value) is None:
            return str(metric)
    return None


def finite_accuracy_number(value: Any) -> float | None:
    """Decode one numeric evidence value only when it is finite.

    Args:
        value (Any): The raw artifact value.
    Returns:
        float | None: Its finite floating-point value, or `None` for an absent,
            non-numeric, non-finite, or unrepresentable value.
    """
    decoded = decode_number(value, "float")
    if not isinstance(decoded, int | float) or isinstance(decoded, bool):
        return None
    try:
        number = float(decoded)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _accuracy_integer(value: Any, *, positive: bool) -> int | None:
    """Decode an integer count and apply its lower-bound semantics."""
    decoded = decode_number(value, "int")
    if not isinstance(decoded, int) or isinstance(decoded, bool):
        return None
    if decoded < 0 or (positive and decoded == 0):
        return None
    return decoded


def _accuracy_count_float(value: int) -> float | None:
    """Represent an integer count as a finite float for aggregation."""
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _accuracy_weight_integer(entry: Mapping[str, Any]) -> int | None:
    """Return the entry's positive integer aggregation weight."""
    for key in ("num_samples", "unit_samples"):
        if key not in entry:
            continue
        return _accuracy_integer(entry[key], positive=True)
    return None


def _accuracy_weight(entry: Mapping[str, Any]) -> float | None:
    """Return one finite aggregation weight, or `None` for unusable evidence."""
    weight = _accuracy_weight_integer(entry)
    return None if weight is None else _accuracy_count_float(weight)


def _accuracy_issued(entry: Mapping[str, Any], *, canonical: bool) -> float | None:
    """Decode issued samples without repairing invalid present fields.

    An omitted repeat count defaults to one. A present count must be a positive
    integer. Producer documents use `num_repeats`, while canonical documents
    also accept `n_repeats`.
    """
    if "total_samples" in entry:
        issued = _accuracy_integer(entry["total_samples"], positive=False)
        return None if issued is None else _accuracy_count_float(issued)
    samples = _accuracy_weight_integer(entry)
    if samples is None:
        return None
    if "num_repeats" in entry:
        repeat_key = "num_repeats"
    elif canonical and "n_repeats" in entry:
        repeat_key = "n_repeats"
    else:
        repeat_key = None
    repeats = (
        1 if repeat_key is None else _accuracy_integer(entry[repeat_key], positive=True)
    )
    if repeats is None:
        return None
    return _accuracy_count_float(samples * repeats)


def _invalid_accuracy_sample_field(
    entry: Mapping[str, Any], *, canonical: bool
) -> str | None:
    """Return the first present count field that violates its integer semantics."""
    keys = ["num_samples", "unit_samples", "total_samples", "num_repeats"]
    if canonical:
        keys.append("n_repeats")
    for key in keys:
        if (
            key in entry
            and _accuracy_integer(entry[key], positive=key != "total_samples") is None
        ):
            return key
    return None


def _accuracy_bounds(
    targets: Any, *, context: str = "accuracy_targets", present: bool = True
) -> dict[str, tuple[float, float | None]]:
    """Decode and validate one target family's metric bounds.

    Args:
        targets (Any): The declared target-family value.
        context (str): Its catalog path, used in validation errors.
            (Default: "accuracy_targets")
        present (bool): Whether the catalog declared the target family.
            (Default: True)
    Returns:
        dict[str, tuple[float, float | None]]: Each metric's finite lower bound
            and optional upper bound. An absent target family has no bounds.
    Raises:
        ValueError: When a present target family or metric declaration is
            malformed, non-finite, unordered, or ambiguous.
    """
    if not present:
        return {}
    if not isinstance(targets, Mapping):
        raise ValueError(f"{context} must be a mapping")
    bounds: dict[str, tuple[float, float | None]] = {}
    for metric, declared in targets.items():
        if not isinstance(metric, str) or not metric:
            raise ValueError(f"{context} has invalid metric name {metric!r}")
        metric_context = f"{context}.{metric}"
        if not isinstance(declared, Mapping):
            raise ValueError(f"{metric_context} must be a target mapping")
        if "factor" in declared:
            factor = finite_accuracy_number(declared["factor"])
            if factor is None or not 0.0 <= factor <= 1.0:
                raise ValueError(
                    f"{metric_context}.factor must be finite and in [0, 1]"
                )
        else:
            factor = 1.0
        has_lower = "lower" in declared
        has_band = "band" in declared
        if has_lower and has_band:
            raise ValueError(f"{metric_context} declares both lower and band")
        if not has_lower and not has_band:
            raise ValueError(f"{metric_context} must declare lower or band")
        if has_band:
            band = declared["band"]
            lower = upper = None
            if (
                isinstance(band, Sequence)
                and not isinstance(band, str | bytes)
                and len(band) == 2
            ):
                lower = finite_accuracy_number(band[0])
                upper = finite_accuracy_number(band[1])
            if lower is None or upper is None or lower > upper:
                raise ValueError(
                    f"{metric_context}.band must contain two finite ordered numbers"
                )
            scaled_lower = lower * factor
            scaled_upper = upper * (2.0 - factor)
            if (
                not math.isfinite(scaled_lower)
                or not math.isfinite(scaled_upper)
                or scaled_lower > scaled_upper
            ):
                raise ValueError(
                    f"{metric_context} has non-finite or unordered scaled bounds"
                )
            bounds[metric] = (scaled_lower, scaled_upper)
            continue
        lower = finite_accuracy_number(declared["lower"])
        if lower is None:
            raise ValueError(f"{metric_context}.lower must be a finite number")
        scaled_lower = lower * factor
        if not math.isfinite(scaled_lower):
            raise ValueError(f"{metric_context} has a non-finite scaled lower bound")
        bounds[metric] = (scaled_lower, None)
    return bounds


def _weighted_mean(pairs: Sequence[tuple[float, float]]) -> float:
    """Return a finite-input weighted mean without intermediate overflow."""
    weight_scale = max(weight for _, weight in pairs)
    scaled_weights = [weight / weight_scale for _, weight in pairs]
    normalizer = math.fsum(scaled_weights)
    normalized_weights = [weight / normalizer for weight in scaled_weights]
    value_scale = max(abs(value) for value, _ in pairs)
    if value_scale == 0.0:
        return 0.0
    scaled_mean = math.fsum(
        (value / value_scale) * weight
        for (value, _), weight in zip(pairs, normalized_weights, strict=True)
    )
    return value_scale * max(-1.0, min(1.0, scaled_mean))


def _native_accuracy_score_units(
    point: Point, name: str | None, entry: Mapping[str, Any]
) -> tuple[Mapping[str, ScoreUnit] | None, str | None]:
    """Resolve native units through one unambiguous persisted dataset config."""
    if point.node is None:
        return None, None
    document, error = point.node.read("config.yaml")
    if error is not None or not isinstance(document, Mapping):
        return None, None
    datasets = document.get("datasets")
    if not isinstance(datasets, Sequence) or isinstance(datasets, str | bytes):
        return None, None
    raw_name = entry.get("dataset_name", name)
    if not isinstance(raw_name, str) or not raw_name:
        return None, None
    entry_type = entry.get("dataset_type")
    exact_candidates: list[Mapping[str, Any]] = []
    prefix_candidates: list[Mapping[str, Any]] = []
    for dataset in datasets:
        if not isinstance(dataset, Mapping):
            continue
        declared_name = dataset.get("name")
        if not isinstance(declared_name, str) or not declared_name:
            continue
        dataset_type = dataset.get("type", "performance")
        if entry_type in ("accuracy", "performance") and dataset_type != entry_type:
            continue
        if raw_name == declared_name:
            exact_candidates.append(dataset)
        elif raw_name.startswith(f"{declared_name}::"):
            prefix_candidates.append(dataset)
    candidates = exact_candidates or prefix_candidates
    if len(candidates) > 1:
        return None, "conflicting native accuracy scorer declarations"
    if not candidates:
        return None, None
    accuracy_config = candidates[0].get("accuracy_config")
    eval_method = (
        accuracy_config.get("eval_method")
        if isinstance(accuracy_config, Mapping)
        else None
    )
    if not isinstance(eval_method, str):
        return None, "missing native accuracy scorer declaration"
    units = SCORER_SCORE_UNITS.get(eval_method)
    if units is None:
        return None, f"unsupported native accuracy scorer {eval_method!r}"
    return units, None


def _explicit_accuracy_score_units(
    entry: Mapping[str, Any],
) -> tuple[Mapping[str, ScoreUnit] | None, str | None]:
    """Decode an artifact's optional per-raw-metric unit declarations."""
    if "score_units" not in entry:
        return None, None
    declared = entry["score_units"]
    if not isinstance(declared, Mapping) or any(
        not isinstance(key, str) for key in declared
    ):
        return None, "malformed accuracy score_units declaration"
    units: dict[str, ScoreUnit] = {}
    for metric, value in declared.items():
        folded = metric.casefold()
        if any(existing.casefold() == folded for existing in units):
            return None, "conflicting accuracy score unit declarations"
        try:
            units[metric] = ScoreUnit(value)
        except (TypeError, ValueError):
            return None, f"unsupported accuracy score unit {value!r} for {metric}"
    return units, None


def _unit_for_score_key(
    declared: Mapping[str, ScoreUnit] | None,
    score_key: str,
    *,
    native_scalar: bool,
) -> ScoreUnit | None:
    """Resolve one raw score key's declared unit case-insensitively."""
    if declared is None:
        return None
    lookup_key = "score" if native_scalar and set(declared) == {"score"} else score_key
    matching = [
        unit
        for key, unit in declared.items()
        if key.casefold() == lookup_key.casefold()
    ]
    if len(matching) > 1:
        return None
    return matching[0] if matching else None


def _accuracy_score_unit(
    native: Mapping[str, ScoreUnit] | None,
    explicit: Mapping[str, ScoreUnit] | None,
    provenance_problem: str | None,
    score_key: str,
    *,
    single_score: bool,
) -> tuple[ScoreUnit | None, str | None]:
    """Combine native and explicit evidence without inferring missing units."""
    if provenance_problem is not None:
        return None, provenance_problem
    native_unit = _unit_for_score_key(native, score_key, native_scalar=single_score)
    explicit_unit = _unit_for_score_key(explicit, score_key, native_scalar=False)
    if native_unit is not None and explicit_unit is not None:
        if native_unit is not explicit_unit:
            return None, "conflicting accuracy score unit declarations"
    unit = explicit_unit if explicit_unit is not None else native_unit
    if unit is None:
        return None, "no declared accuracy score unit"
    return unit, None


def _declared_issued_minimum(declared: Any) -> int | None:
    """Return a declared dataset's `unit_samples` times `num_repeats` minimum."""
    if not isinstance(declared, Mapping):
        return None
    samples = _accuracy_integer(declared.get("unit_samples"), positive=True)
    if samples is None:
        return None
    repeats = (
        1
        if "num_repeats" not in declared
        else _accuracy_integer(declared["num_repeats"], positive=True)
    )
    if repeats is None:
        return None
    return samples * repeats


def _accuracy_sample_misses(
    concurrency: int,
    entries: Sequence[_AccuracyItem],
    declared_sets: Mapping[str, Any],
) -> tuple[str, ...]:
    """Identify invalid counts and per-declared-set issued minimum failures."""
    misses: list[str] = []
    for name, entry, canonical in entries:
        label = name if name else "<unnamed>"
        invalid = _invalid_accuracy_sample_field(entry, canonical=canonical)
        if invalid is not None:
            if finite_accuracy_number(entry[invalid]) is None:
                misses.append(
                    f"c{concurrency}: {label}.{invalid} is not a finite number"
                )
            else:
                requirement = (
                    "a nonnegative" if invalid == "total_samples" else "a positive"
                )
                misses.append(
                    f"c{concurrency}: {label}.{invalid} is not {requirement} integer"
                )
        count = _accuracy_issued(entry, canonical=canonical)
        declared_key = _declared_accuracy_key(name, declared_sets)
        expected = _declared_issued_minimum(
            declared_sets.get(declared_key) if declared_key is not None else None
        )
        if expected is not None and invalid is None:
            if count is None:
                misses.append(
                    f"c{concurrency}: {label} has no usable issued "
                    "accuracy sample count"
                )
            elif count < expected:
                misses.append(
                    f"c{concurrency}: {label} has {count:.0f} issued accuracy "
                    f"samples < declared minimum {expected}"
                )
    return tuple(misses)


def _accuracy_entry_is_usable(item: _AccuracyItem) -> bool:
    """Return whether an entry has complete, finite validation evidence."""
    _, entry, canonical = item
    if "dataset_type" in entry and entry["dataset_type"] != "accuracy":
        return False
    if "complete" in entry and entry["complete"] is not True:
        return False
    if _invalid_accuracy_sample_field(entry, canonical=canonical) is not None:
        return False
    if _accuracy_score_problem(entry, canonical=canonical) is not None:
        return False
    scores = _accuracy_entry_scores(entry, canonical=canonical)
    return bool(scores) and all(math.isfinite(score) for score in scores.values())


def accuracy_band_carriers(pareto: Pareto) -> dict[RegionKind, tuple[Point, ...]]:
    """Assign each mandatory band every usable validation carrier in point order.

    A dedicated Offline point supplies no band role. An elected Offline point
    retains its fixed-concurrency role. Multiple points in one band remain
    visible so the cardinality derivation can report the ambiguity.

    Args:
        pareto (Pareto): The originating pareto.
    Returns:
        dict[RegionKind, tuple[Point, ...]]: Every mandatory region and its
            validation carriers in submission point order.
    """
    regions = pareto.regions()
    carriers: dict[RegionKind, list[Point]] = {kind: [] for kind in MANDATORY_REGIONS}
    for point in _accuracy_carrying_points(pareto):
        if point.offline == "dedicated":
            continue
        kind = regions.covers(point.concurrency)
        if kind in carriers:
            carriers[kind].append(point)
    return {kind: tuple(points) for kind, points in carriers.items()}


def accuracy_uncovered_regions(pareto: Pareto) -> tuple[str, ...]:
    """Return mandatory regions without a usable accuracy carrier.

    Args:
        pareto (Pareto): The originating pareto.
    Returns:
        tuple[str, ...]: The `region` wire values without accuracy coverage.
    """
    carriers = accuracy_band_carriers(pareto)
    return tuple(kind.value for kind in MANDATORY_REGIONS if not carriers[kind])


def accuracy_gate_misses(
    pareto: Pareto, catalog: Catalog | None, model_name: str | None
) -> tuple[str, ...]:
    """Report accuracy evidence and target misses for one pareto.

    Only complete entries with finite scores and positive integer weights
    contribute to an aggregate. Invalid present evidence produces a miss.
    Declared sets each supply every gated metric and their catalog sample
    minimum. Every gated metric requires native scorer provenance or explicit
    per-metric units. Fractions become percentages after their declared domain
    is checked. Percentages retain their values after their domain is checked.
    Raw values retain their unbounded domain. Each normalized score supplies
    both its declared-set gate and the model's cumulative gate.

    Args:
        pareto (Pareto): The originating pareto.
        catalog (Catalog | None): The catalog used to build the pareto's tree.
        model_name (str | None): The first model name declared by its points.
    Returns:
        tuple[str, ...]: One `c<N>`-prefixed line per miss. No declared targets
            or datasets produce no gate misses.
    Raises:
        ValueError: When a present target declaration is malformed.
    """
    if catalog is None or model_name is None:
        return ()
    model = catalog.models.get(model_name)
    if not isinstance(model, Mapping):
        return ()
    bounds = _accuracy_bounds(
        model.get("accuracy_targets"), present="accuracy_targets" in model
    )
    declared = model.get("accuracy_datasets")
    declared_sets = declared if isinstance(declared, Mapping) else {}
    dataset_bounds: dict[str, dict[str, tuple[float, float | None]]] = {}
    for dataset, declared_dataset in declared_sets.items():
        if not isinstance(declared_dataset, Mapping):
            continue
        if "targets" not in declared_dataset:
            continue
        dataset_bounds[dataset] = _accuracy_bounds(
            declared_dataset["targets"],
            context=f"accuracy_datasets.{dataset}.targets",
        )
    if not bounds and not any(dataset_bounds.values()) and not declared_sets:
        return ()
    misses: list[str] = []
    for point in pareto.points:
        entries = _accuracy_validation_entries(point)
        if not entries:
            continue
        point_miss_start = len(misses)
        selected_entries, missing_sets, duplicate_sets = _declared_accuracy_entries(
            entries, declared_sets
        )
        if missing_sets:
            misses.append(
                f"c{point.concurrency}: no accuracy entry for declared set(s) "
                f"{', '.join(missing_sets)}"
            )
        for duplicate_set in duplicate_sets:
            misses.append(
                f"c{point.concurrency}: multiple accuracy entries for declared set "
                f"{duplicate_set}"
            )
        misses.extend(
            _accuracy_sample_misses(point.concurrency, selected_entries, declared_sets)
        )
        weighted: dict[str, list[tuple[float, float]]] = {}
        unit_families: dict[str, bool] = {}
        conflicting_unit_metrics: set[str] = set()
        for name, entry, canonical in selected_entries:
            label = name if name else "<unnamed>"
            declared_key = _declared_accuracy_key(name, declared_sets)
            rejected = False
            if "dataset_type" in entry and entry["dataset_type"] != "accuracy":
                misses.append(
                    f"c{point.concurrency}: {label}.dataset_type is not accuracy"
                )
                rejected = True
            if "complete" in entry and entry["complete"] is not True:
                misses.append(f"c{point.concurrency}: {label}.complete is not true")
                rejected = True
            invalid_sample = _invalid_accuracy_sample_field(entry, canonical=canonical)
            if invalid_sample is not None:
                rejected = True
            score_problem = _accuracy_score_problem(entry, canonical=canonical)
            if score_problem is not None:
                misses.append(
                    f"c{point.concurrency}: {label}.{score_problem} has no usable "
                    "accuracy score"
                )
                rejected = True
            scores = _accuracy_entry_scores(entry, canonical=canonical)
            if any(not math.isfinite(score) for score in scores.values()):
                misses.append(
                    f"c{point.concurrency}: {label} has a non-finite accuracy score"
                )
                rejected = True
            weight = _accuracy_weight(entry)
            if weight is None:
                expected = _declared_issued_minimum(
                    declared_sets.get(declared_key)
                    if declared_key is not None
                    else None
                )
                issued = _accuracy_issued(entry, canonical=canonical)
                if invalid_sample is None and (issued is not None or expected is None):
                    misses.append(
                        f"c{point.concurrency}: {label} has no usable accuracy "
                        "sample weight"
                    )
                continue
            if rejected:
                continue
            own_bounds = (
                dataset_bounds.get(declared_key, {}) if declared_key is not None else {}
            )
            required_metrics: dict[str, str] = {}
            for metric in (*bounds, *own_bounds):
                required_metrics.setdefault(metric.casefold(), metric)
            scalar_metric = (
                next(iter(required_metrics))
                if list(scores) == ["score"] and len(required_metrics) == 1
                else None
            )
            native_units, native_problem = _native_accuracy_score_units(
                point, name, entry
            )
            explicit_units, explicit_problem = _explicit_accuracy_score_units(entry)
            provenance_problem = native_problem or explicit_problem
            normalized_scores: dict[str, tuple[ScoreUnit, float]] = {}
            for folded_metric, metric in required_metrics.items():
                if scalar_metric == folded_metric:
                    matching_names = ["score"]
                else:
                    matching_names = [
                        score_name
                        for score_name in scores
                        if score_name.casefold() == folded_metric
                    ]
                if len(matching_names) > 1:
                    misses.append(
                        f"c{point.concurrency}: {label}.{metric} has multiple "
                        "case-insensitive accuracy score keys"
                    )
                    continue
                if not matching_names:
                    if declared_key is not None:
                        misses.append(
                            f"c{point.concurrency}: {label}.{metric} has no usable "
                            "accuracy score"
                        )
                    continue
                score_key = matching_names[0]
                unit, unit_problem = _accuracy_score_unit(
                    native_units,
                    explicit_units,
                    provenance_problem,
                    score_key,
                    single_score=len(scores) == 1,
                )
                if unit_problem is not None:
                    misses.append(
                        f"c{point.concurrency}: {label}.{metric} {unit_problem}"
                    )
                    continue
                assert unit is not None
                score = scores[score_key]
                domain = (0.0, 1.0) if unit is ScoreUnit.FRACTION else None
                if unit is ScoreUnit.PERCENT:
                    domain = (0.0, 100.0)
                if domain is not None and not domain[0] <= score <= domain[1]:
                    misses.append(
                        f"c{point.concurrency}: {label}.{metric} {unit.value} "
                        f"accuracy score {score} outside [{domain[0]:g}, {domain[1]:g}]"
                    )
                    continue
                normalized = (
                    float(Decimal(str(score)) * 100)
                    if unit is ScoreUnit.FRACTION
                    else score
                )
                normalized_scores[folded_metric] = (unit, normalized)
            for metric, (lower, upper) in own_bounds.items():
                resolved = normalized_scores.get(metric.casefold())
                if resolved is None:
                    continue
                reported = resolved[1]
                if reported < lower or (upper is not None and reported > upper):
                    gate = (
                        f"[{lower:.4f}, {upper:.4f}]"
                        if upper is not None
                        else f">= {lower:.4f}"
                    )
                    misses.append(
                        f"c{point.concurrency}: {label}.{metric} {reported:.4f} "
                        f"outside {gate}"
                    )
            for metric in bounds:
                resolved = normalized_scores.get(metric.casefold())
                if resolved is None:
                    continue
                unit, normalized = resolved
                is_raw = unit is ScoreUnit.RAW
                if metric in conflicting_unit_metrics:
                    continue
                previous_family = unit_families.get(metric)
                if previous_family is not None and previous_family != is_raw:
                    misses.append(
                        f"c{point.concurrency}: {metric} has conflicting raw and "
                        "proportional accuracy score units"
                    )
                    conflicting_unit_metrics.add(metric)
                    weighted.pop(metric, None)
                    continue
                unit_families[metric] = is_raw
                weighted.setdefault(metric, []).append((normalized, weight))
        aggregate = {
            metric: _weighted_mean(pairs)
            for metric, pairs in weighted.items()
            if metric not in conflicting_unit_metrics
        }
        point_had_misses = len(misses) > point_miss_start
        for metric, (lower, upper) in bounds.items():
            aggregate_score = aggregate.get(metric)
            if aggregate_score is None:
                if selected_entries and not point_had_misses:
                    misses.append(
                        f"c{point.concurrency}: {metric} has no usable accuracy score"
                    )
                continue
            if not math.isfinite(aggregate_score):
                misses.append(
                    f"c{point.concurrency}: {metric} reads non-finite ({aggregate_score})"
                )
                continue
            if aggregate_score < lower or (
                upper is not None and aggregate_score > upper
            ):
                gate = (
                    f"[{lower:.4f}, {upper:.4f}]"
                    if upper is not None
                    else f">= {lower:.4f}"
                )
                misses.append(
                    f"c{point.concurrency}: {metric} {aggregate_score:.4f} "
                    f"outside {gate}"
                )
    return tuple(misses)


def offline_points_missing_accuracy(pareto: Pareto) -> tuple[int, ...]:
    """Return Offline points lacking complete, finite validation evidence.

    Args:
        pareto (Pareto): The originating pareto.
    Returns:
        tuple[int, ...]: The concurrency of each Offline point without usable
            validation evidence.
    """
    carrying = {id(point) for point in _accuracy_carrying_points(pareto)}
    return tuple(
        point.concurrency
        for point in pareto.offline_points()
        if id(point) not in carrying
    )


def excess_accuracy_results(pareto: Pareto) -> tuple[str, ...]:
    """Report validation results outside their permitted mandatory-point roles.

    Args:
        pareto (Pareto): The originating pareto.
    Returns:
        tuple[str, ...]: One line per submitter's-choice, margin, or duplicate
            mandatory-region result.
    """
    regions = pareto.regions()
    by_region = accuracy_band_carriers(pareto)
    excessive: list[str] = []
    for point in _accuracy_carrying_points(pareto):
        if point.offline == "dedicated":
            continue
        kind = regions.covers(point.concurrency)
        if kind not in by_region:
            excessive.append(
                f"c{point.concurrency}: accuracy result at a submitter's-choice point"
            )
    for kind, points in by_region.items():
        if len(points) > 1:
            concurrencies = ", ".join(f"c{point.concurrency}" for point in points)
            excessive.append(
                f"{kind.value}: {len(points)} accuracy results (expected 1; "
                f"carried by {concurrencies})"
            )
    return tuple(excessive)


def _accuracy_carrying_points(pareto: Pareto) -> tuple[Point, ...]:
    """Return points with at least one complete, usable validation entry."""
    return tuple(
        point
        for point in pareto.points
        if any(
            _accuracy_entry_is_usable(item)
            for item in _accuracy_validation_entries(point)
        )
    )


def entryless_accuracy_points(pareto: Pareto) -> tuple[int, ...]:
    """Return points whose document lacks complete validation score evidence.

    Missing and unreadable documents retain their direct artifact verdicts.
    Performance-only documents have no validation result but are not entryless.

    Args:
        pareto (Pareto): The originating pareto.
    Returns:
        tuple[int, ...]: Concurrencies whose readable accuracy document contains
            no complete, finite validation evidence.
    """
    entryless: list[int] = []
    for point in pareto.points:
        if point.node is None:
            continue
        value, error = point.node.read("accuracy_results.json")
        if error is not None or not isinstance(value, Mapping):
            continue
        document_entries = _accuracy_document_entries(value)
        if not document_entries:
            entryless.append(point.concurrency)
            continue
        entries = _entries_excluding_inline(document_entries)
        if entries and not any(_accuracy_entry_is_usable(item) for item in entries):
            entryless.append(point.concurrency)
    return tuple(entryless)
