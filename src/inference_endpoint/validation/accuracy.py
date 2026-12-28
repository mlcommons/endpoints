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
https://github.com/mlcommons/endpoints_policies/blob/aab7b22af6b969d279506dddf334288fbf8d94c9/endpoints_rules.md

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

from inference_endpoint.core.score_units import SCORER_SCORE_UNITS, ScoreUnit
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


def _accuracy_entry_name(name: str | None, entry: Mapping[str, Any]) -> str | None:
    """Return the persisted entry identity shared by set and scorer matching."""
    entry_name = entry.get("dataset_name")
    return entry_name if isinstance(entry_name, str) and entry_name else name


def _dataset_aliases(dataset: str, declared: Any) -> tuple[str, ...]:
    """Return explicit catalog aliases, rejecting an ambiguous declaration."""
    if not isinstance(declared, Mapping) or "aliases" not in declared:
        return ()
    aliases = declared["aliases"]
    if (
        not isinstance(aliases, Sequence)
        or isinstance(aliases, str | bytes)
        or any(not isinstance(alias, str) or not alias for alias in aliases)
    ):
        raise ValueError(
            f"accuracy_datasets.{dataset}.aliases must be a list of nonempty strings"
        )
    return tuple(aliases)


def _declared_accuracy_keys(
    name: str | None, declared: Mapping[str, Any]
) -> tuple[str, ...]:
    """Resolve all declarations whose canonical name or alias identifies an entry."""
    if name is None:
        return ()
    if name in declared:
        return (name,)
    candidates: list[str] = []
    for key, specification in declared.items():
        names = (key, *_dataset_aliases(key, specification))
        if any(name == item or name.startswith(f"{item}::") for item in names):
            candidates.append(key)
    return tuple(candidates)


def _declared_accuracy_key(name: str | None, declared: Mapping[str, Any]) -> str | None:
    """Return the one unambiguous declared set matched by an entry."""
    matches = _declared_accuracy_keys(name, declared)
    if len(matches) == 1:
        return next(iter(matches))
    return None


def _declared_accuracy_entries(
    entries: Sequence[_AccuracyItem],
    declared: Mapping[str, Any],
) -> tuple[
    list[_AccuracyItem],
    tuple[str, ...],
    tuple[str, ...],
    tuple[tuple[str, tuple[str, ...]], ...],
    tuple[str, ...],
]:
    """Select declared sets and identify missing, repeated, ambiguous, and extra entries."""
    if not declared:
        return list(entries), (), (), (), ()
    selected: list[_AccuracyItem] = []
    covered: set[str] = set()
    duplicates: set[str] = set()
    ambiguous: list[tuple[str, tuple[str, ...]]] = []
    extras: list[str] = []
    for item in entries:
        name, entry, _ = item
        name = _accuracy_entry_name(name, entry)
        matches = _declared_accuracy_keys(name, declared)
        label = name if name else "<unnamed>"
        if not matches:
            extras.append(label)
            continue
        if len(matches) > 1:
            ambiguous.append((label, matches))
            continue
        key = matches[0]
        if key in covered:
            duplicates.add(key)
            continue
        selected.append((name, entry, item[2]))
        covered.add(key)
    missing = set(declared) - covered
    for _, matches in ambiguous:
        missing.difference_update(matches)
    return (
        selected,
        tuple(sorted(missing)),
        tuple(sorted(duplicates)),
        tuple(ambiguous),
        tuple(extras),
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
        # Huge numeric spellings have no usable floating-point score.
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
        # A huge integer is not finite floating-point evidence.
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
        # The finite accumulator cannot accept an out-of-range count.
        return None
    return number if math.isfinite(number) else None


def _accuracy_artifact_samples(
    entry: Mapping[str, Any], *, canonical: bool
) -> int | None:
    """Return the artifact's unit count from its layout's preferred spelling."""
    key = "num_samples" if canonical and "num_samples" in entry else "unit_samples"
    return _accuracy_integer(entry[key], positive=True) if key in entry else None


def _accuracy_weight(
    entry: Mapping[str, Any],
    declared: Mapping[str, Any] | None,
    *,
    canonical: bool,
) -> float | None:
    """Use the catalog weight for a declared set, else its usable artifact weight."""
    weight = _declared_unit_samples(declared)
    if weight is None:
        weight = _accuracy_artifact_samples(entry, canonical=canonical)
    return None if weight is None else _accuracy_count_float(weight)


def _accuracy_issued(entry: Mapping[str, Any], *, canonical: bool) -> int | None:
    """Decode issued samples without repairing invalid count fields.

    An omitted repeat count defaults to one when deriving from unit samples. A
    present `total_samples` supplies the actual issued count instead.
    """
    if "total_samples" in entry:
        return _accuracy_integer(entry["total_samples"], positive=False)
    samples = _accuracy_artifact_samples(entry, canonical=canonical)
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
    return samples * repeats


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


_AccuracyBound = tuple[float, float | None, ScoreUnit]
_AccuracyBounds = dict[str, _AccuracyBound]


def _normalize_bound(value: float, unit: ScoreUnit, context: str) -> float:
    """Validate one catalog bound's declared domain and normalize fractions."""
    if unit is ScoreUnit.FRACTION:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{context} must be a fraction in [0, 1]")
        return float(Decimal(str(value)) * 100)
    if unit is ScoreUnit.PERCENT and not 0.0 <= value <= 100.0:
        raise ValueError(f"{context} must be a percentage in [0, 100]")
    return value


def _accuracy_bounds(
    targets: Any, *, context: str = "accuracy_targets", present: bool = True
) -> _AccuracyBounds:
    """Decode metric bounds and their explicit score units.

    Fractions and percentages normalize once to percentages. Raw bounds remain
    unchanged. A band is the final evaluated window and never accepts a factor.

    Args:
        targets (Any): The declared target-family value.
        context (str): Its catalog path, used in validation errors.
            (Default: "accuracy_targets")
        present (bool): Whether the catalog declared the target family.
            (Default: True)
    Returns:
        _AccuracyBounds: Each metric's lower bound, optional upper bound, and
            declared unit. An absent target family has no bounds.
    Raises:
        ValueError: When the declaration is malformed, non-finite, unordered,
            outside its declared domain, or omits its unit.
    """
    if not present:
        return {}
    if not isinstance(targets, Mapping):
        raise ValueError(f"{context} must be a mapping")
    bounds: _AccuracyBounds = {}
    for metric, declared in targets.items():
        if not isinstance(metric, str) or not metric:
            raise ValueError(f"{context} has invalid metric name {metric!r}")
        metric_context = f"{context}.{metric}"
        if not isinstance(declared, Mapping):
            raise ValueError(f"{metric_context} must be a target mapping")
        try:
            unit = ScoreUnit(declared["unit"])
        except KeyError:
            raise ValueError(f"{metric_context}.unit is required") from None
        except (TypeError, ValueError):
            raise ValueError(
                f"{metric_context}.unit must be fraction, percent, or raw"
            ) from None
        factor = 1.0
        if "factor" in declared:
            validated_factor = finite_accuracy_number(declared["factor"])
            if validated_factor is None or not 0.0 <= validated_factor <= 1.0:
                raise ValueError(
                    f"{metric_context}.factor must be finite and in [0, 1]"
                )
            factor = validated_factor
        has_lower = "lower" in declared
        has_band = "band" in declared
        if has_lower and has_band:
            raise ValueError(f"{metric_context} declares both lower and band")
        if not has_lower and not has_band:
            raise ValueError(f"{metric_context} must declare lower or band")
        if has_band:
            if "factor" in declared:
                raise ValueError(
                    f"{metric_context}.band is final; do not also declare factor"
                )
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
            bounds[metric] = (
                _normalize_bound(lower, unit, f"{metric_context}.band[0]"),
                _normalize_bound(upper, unit, f"{metric_context}.band[1]"),
                unit,
            )
            continue
        lower = finite_accuracy_number(declared["lower"])
        if lower is None:
            raise ValueError(f"{metric_context}.lower must be a finite number")
        lower = _normalize_bound(lower, unit, f"{metric_context}.lower")
        scaled_lower = lower * factor
        if not math.isfinite(scaled_lower):
            raise ValueError(f"{metric_context} has a non-finite scaled lower bound")
        bounds[metric] = (scaled_lower, None, unit)
    return bounds


def _accuracy_model_targets(
    model: Mapping[str, Any],
) -> tuple[_AccuracyBounds, Mapping[str, Any], dict[str, _AccuracyBounds], int | None]:
    """Validate the model's aggregate, declared-set, and count contracts."""
    bounds = _accuracy_bounds(
        model.get("accuracy_targets"), present="accuracy_targets" in model
    )
    raw_datasets = model.get("accuracy_datasets", {})
    if not isinstance(raw_datasets, Mapping):
        raise ValueError("accuracy_datasets must be a mapping")
    datasets: Mapping[str, Any] = raw_datasets
    dataset_bounds: dict[str, _AccuracyBounds] = {}
    for dataset, declared in datasets.items():
        context = f"accuracy_datasets.{dataset}"
        if not isinstance(dataset, str) or not dataset:
            raise ValueError(f"accuracy_datasets has invalid dataset name {dataset!r}")
        if not isinstance(declared, Mapping):
            raise ValueError(f"{context} must be a mapping")
        _dataset_aliases(dataset, declared)
        if "unit_samples" in declared and _declared_unit_samples(declared) is None:
            raise ValueError(f"{context}.unit_samples must be a positive integer")
        if "num_repeats" in declared and _declared_num_repeats(declared) is None:
            raise ValueError(f"{context}.num_repeats must be a positive integer")
        if "num_repeats" in declared and "unit_samples" not in declared:
            raise ValueError(f"{context}.num_repeats requires unit_samples")
        dataset_bounds.setdefault(dataset, {})
        if "targets" in declared:
            dataset_bounds[dataset] = _accuracy_bounds(
                declared["targets"], context=f"{context}.targets"
            )
        if bounds or "targets" in declared:
            if "unit_samples" not in declared:
                raise ValueError(f"{context}.unit_samples is required for weighting")
        for metric, (_, _, own_unit) in dataset_bounds[dataset].items():
            if metric in bounds:
                _, _, aggregate_unit = bounds[metric]
                if (own_unit is ScoreUnit.RAW) != (aggregate_unit is ScoreUnit.RAW):
                    raise ValueError(
                        f"{context}.targets.{metric} conflicts with the aggregate unit"
                    )
    fallback_min: int | None = None
    if bounds and not datasets:
        fallback_min = _accuracy_integer(model.get("min_queries"), positive=True)
        if fallback_min is None:
            raise ValueError(
                "min_queries must be a positive integer when accuracy targets have "
                "no accuracy_datasets"
            )
    return bounds, datasets, dataset_bounds, fallback_min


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
    raw_name = _accuracy_entry_name(name, entry)
    if raw_name is None:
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
        if entry_type is None and dataset_type != "accuracy":
            continue
        if entry_type is not None and dataset_type != entry_type:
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


def _declared_unit_samples(declared: Mapping[str, Any] | None) -> int | None:
    """Return a validated declared dataset's positive unit weight."""
    return (
        _accuracy_integer(declared.get("unit_samples"), positive=True)
        if isinstance(declared, Mapping)
        else None
    )


def _declared_num_repeats(declared: Mapping[str, Any] | None) -> int | None:
    """Return the declared repeats, defaulting to one when a unit is declared."""
    if not isinstance(declared, Mapping) or _declared_unit_samples(declared) is None:
        return None
    return (
        _accuracy_integer(declared["num_repeats"], positive=True)
        if "num_repeats" in declared
        else 1
    )


def _declared_issued_minimum(declared: Any) -> int | None:
    """Return a declared dataset's `unit_samples` times `num_repeats` minimum."""
    samples = _declared_unit_samples(declared)
    repeats = _declared_num_repeats(declared)
    return samples * repeats if samples is not None and repeats is not None else None


def _accuracy_sample_issues(
    entry: Mapping[str, Any],
    *,
    canonical: bool,
    declared: Mapping[str, Any] | None,
    fallback_min: int | None = None,
) -> tuple[tuple[str | None, str], ...]:
    """Validate count aliases, declared shapes, and complete scoring evidence."""
    issues: list[tuple[str | None, str]] = []
    invalid = _invalid_accuracy_sample_field(entry, canonical=canonical)
    if invalid is not None:
        if finite_accuracy_number(entry[invalid]) is None:
            issues.append((invalid, "is not a finite number"))
        else:
            requirement = (
                "a nonnegative" if invalid == "total_samples" else "a positive"
            )
            issues.append((invalid, f"is not {requirement} integer"))
    for first, second in (
        ("num_samples", "unit_samples"),
        ("num_repeats", "n_repeats"),
    ):
        if first in entry and second in entry:
            if _accuracy_integer(entry[first], positive=True) != _accuracy_integer(
                entry[second], positive=True
            ):
                issues.append((f"{first}/{second}", "declares conflicting counts"))
    artifact_samples = _accuracy_artifact_samples(entry, canonical=canonical)
    artifact_repeats = (
        _accuracy_integer(entry["num_repeats"], positive=True)
        if "num_repeats" in entry
        else _accuracy_integer(entry["n_repeats"], positive=True)
        if canonical and "n_repeats" in entry
        else None
    )
    declared_samples = _declared_unit_samples(declared)
    declared_repeats = _declared_num_repeats(declared)
    if (
        invalid is None
        and declared_samples is not None
        and artifact_samples is not None
        and artifact_samples != declared_samples
    ):
        issues.append(
            (f"unit_samples = {artifact_samples}", f"!= declared {declared_samples}")
        )
    if (
        invalid is None
        and declared_repeats is not None
        and artifact_repeats is not None
        and artifact_repeats != declared_repeats
    ):
        issues.append(
            (f"num_repeats = {artifact_repeats}", f"!= declared {declared_repeats}")
        )
    total_samples = (
        _accuracy_integer(entry["total_samples"], positive=False)
        if "total_samples" in entry
        else None
    )
    if (
        invalid is None
        and total_samples is not None
        and artifact_samples is not None
        and artifact_repeats is not None
        and total_samples != artifact_samples * artifact_repeats
    ):
        issues.append(
            (
                f"total_samples = {total_samples}",
                f"!= unit_samples x num_repeats ({artifact_samples} x {artifact_repeats})",
            )
        )
    response = entry.get("response_counts")
    counts: dict[str, int] = {}
    if isinstance(response, Mapping):
        for key in ("scored", "issued", "empty", "missing"):
            if key not in response:
                if key == "scored":
                    issues.append(
                        (
                            "response_counts.scored",
                            "must be a present nonnegative integer",
                        )
                    )
                continue
            count = _accuracy_integer(response[key], positive=False)
            if count is None:
                issues.append(
                    (
                        f"response_counts.{key}",
                        "must be a present nonnegative integer",
                    )
                )
            else:
                counts[key] = count
        if "scored" in counts:
            scored = counts["scored"]
            issued = counts.get("issued")
            empty = counts.get("empty", 0)
            missing = counts.get("missing", 0)
            measured = _accuracy_issued(entry, canonical=canonical)
            if issued is not None:
                if issued != scored + empty + missing:
                    issues.append(
                        (
                            "response_counts.issued",
                            f"{issued} != scored + empty + missing "
                            f"({scored + empty + missing})",
                        )
                    )
                if measured is not None and issued != measured:
                    issues.append(
                        (
                            "response_counts.issued",
                            f"{issued} != declared artifact issued count {measured}",
                        )
                    )
            if empty or missing or (measured is not None and scored != measured):
                issues.append(
                    (
                        "response_counts.scored",
                        f"is {scored}; complete scoring requires issued {measured}, "
                        f"empty 0, and missing 0 (got empty {empty}, missing {missing})",
                    )
                )
    elif "response_counts" in entry:
        issues.append(("response_counts", "must be a mapping of sample counts"))
    expected = _declared_issued_minimum(declared)
    if expected is None:
        expected = fallback_min
    count = _accuracy_issued(entry, canonical=canonical)
    if count is None and "scored" in counts:
        count = counts.get("issued", counts["scored"])
    if invalid is None and expected is not None:
        if count is None and _declared_unit_samples(declared) is None:
            issues.append((None, "has no usable issued accuracy sample count"))
        elif count is not None and count < expected:
            issues.append(
                (
                    None,
                    f"has {count:.0f} issued accuracy samples < declared minimum {expected}",
                )
            )
    return tuple(issues)


def _accuracy_sample_misses(
    concurrency: int,
    entries: Sequence[_AccuracyItem],
    declared_sets: Mapping[str, Any],
    *,
    fallback_min: int | None = None,
) -> tuple[str, ...]:
    """Identify invalid counts and declared minimum failures with stable labels."""
    misses: list[str] = []
    for name, entry, canonical in entries:
        label = name if name else "<unnamed>"
        key = _declared_accuracy_key(name, declared_sets)
        declared = declared_sets.get(key) if key is not None else None
        for field, problem in _accuracy_sample_issues(
            entry,
            canonical=canonical,
            declared=declared,
            fallback_min=fallback_min,
        ):
            target = f"{label}.{field}" if field else label
            misses.append(f"c{concurrency}: {target} {problem}")
    return tuple(misses)


def _accuracy_entry_is_usable(item: _AccuracyItem) -> bool:
    """Return whether an entry has complete, consistent, finite validation evidence."""
    _, entry, canonical = item
    if "dataset_type" in entry and entry["dataset_type"] != "accuracy":
        return False
    if "complete" in entry and entry["complete"] is not True:
        return False
    if _accuracy_sample_issues(entry, canonical=canonical, declared=None):
        return False
    if _accuracy_score_problem(entry, canonical=canonical) is not None:
        return False
    scores = _accuracy_entry_scores(entry, canonical=canonical)
    return bool(scores) and all(math.isfinite(score) for score in scores.values())


def _accuracy_mandatory_region(
    point: Point,
    pareto: Pareto,
    fixed_concurrencies: Sequence[int],
) -> tuple[RegionKind | None, str | None]:
    """Return a usable point's declared mandatory role or its placement problem."""
    if point.offline == "dedicated":
        return None, None
    if point.region in (None, "margin", "submitters_choice"):
        if point.region is None:
            return None, (
                f"c{point.concurrency}: accuracy result has no declared mandatory region"
            )
        return None, (
            f"c{point.concurrency}: accuracy result at a submitter's-choice point"
        )
    kind = next(
        (
            candidate
            for candidate in MANDATORY_REGIONS
            if candidate.value == point.region
        ),
        None,
    )
    if kind is None:
        return None, (
            f"c{point.concurrency}: accuracy result has unknown region {point.region!r}"
        )
    actual = pareto.regions().covers(point.concurrency)
    if actual is not kind:
        actual_name = actual.value if actual is not None else "no mandatory region"
        return None, (
            f"c{point.concurrency}: accuracy result declares {point.region}, "
            f"but its concurrency is in {actual_name}"
        )
    if (
        kind is RegionKind.ULTRA_LOW_CONCURRENCY
        and "c_min_override" not in point.system_desc
    ):
        c_min = min(fixed_concurrencies)
        if point.concurrency != c_min:
            return None, (
                f"c{point.concurrency}: accuracy result declares {kind.value} "
                f"but derives C_min={c_min}"
            )
    return kind, None


def accuracy_band_carriers(pareto: Pareto) -> dict[RegionKind, tuple[Point, ...]]:
    """Assign complete validation entries to their declared mandatory regions.

    A dedicated Offline point supplies no mandatory-region role. An elected
    Offline point retains its own region. Only the declared Ultra Low point
    may override the derived-C_min requirement.

    Args:
        pareto (Pareto): The originating pareto.
    Returns:
        dict[RegionKind, tuple[Point, ...]]: Every mandatory region and its
            eligible validation carriers in submission point order.
    """
    carriers: dict[RegionKind, list[Point]] = {kind: [] for kind in MANDATORY_REGIONS}
    fixed_concurrencies = [
        point.concurrency for point in pareto.points if point.offline != "dedicated"
    ]
    for point in _accuracy_carrying_points(pareto):
        kind, _ = _accuracy_mandatory_region(point, pareto, fixed_concurrencies)
        if kind is not None:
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

    Declared-set aliases and native scorer paths resolve through the configured
    dataset identity. Declared counts and units control official weighting,
    while present artifact count aliases must agree with them. Every declared
    bound supplies its own unit. Percent and fraction evidence and bounds are
    normalized once to percent. Raw bounds retain their raw domain.

    Args:
        pareto (Pareto): The originating pareto.
        catalog (Catalog | None): The catalog used to build the pareto's tree.
        model_name (str | None): The first model name declared by its points.
    Returns:
        tuple[str, ...]: One `c<N>`-prefixed line per miss. Invalid or
            ambiguous entries cannot supply aggregate evidence.
    Raises:
        ValueError: When the catalog's target, dataset, unit, or count
            declaration is malformed or ambiguous.
    """
    if catalog is None or model_name is None:
        return ()
    model = catalog.models.get(model_name)
    if not isinstance(model, Mapping):
        return ()
    bounds, declared_sets, dataset_bounds, fallback_min = _accuracy_model_targets(model)
    if not bounds and not any(dataset_bounds.values()) and not declared_sets:
        return ()
    misses: list[str] = []
    for point in pareto.points:
        entries = _accuracy_validation_entries(point)
        if not entries:
            continue
        selected_entries, missing_sets, duplicate_sets, ambiguous, extras = (
            _declared_accuracy_entries(entries, declared_sets)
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
        for name, candidates in ambiguous:
            misses.append(
                f"c{point.concurrency}: accuracy entry {name!r} ambiguously matches "
                f"declared set(s) {', '.join(candidates)}"
            )
        if extras:
            misses.append(
                f"c{point.concurrency}: undeclared accuracy entry name(s) "
                f"{', '.join(extras)}"
            )
        if fallback_min is not None and len(selected_entries) != 1:
            misses.append(
                f"c{point.concurrency}: aggregate accuracy gate requires exactly one "
                "entry when accuracy_datasets is empty"
            )
            continue
        if missing_sets or duplicate_sets or ambiguous or extras:
            continue
        sample_miss_start = len(misses)
        misses.extend(
            _accuracy_sample_misses(
                point.concurrency,
                selected_entries,
                declared_sets,
                fallback_min=fallback_min,
            )
        )
        weighted: dict[str, list[tuple[float, float]]] = {}
        for entry_name, entry, canonical in selected_entries:
            label = entry_name if entry_name else "<unnamed>"
            resolved_declared_set: str | None = _declared_accuracy_key(
                entry_name, declared_sets
            )
            declared = (
                declared_sets.get(resolved_declared_set)
                if resolved_declared_set
                else None
            )
            # Other sets still contribute their valid scores to aggregate bounds.
            rejected = False
            if "dataset_type" in entry and entry["dataset_type"] != "accuracy":
                misses.append(
                    f"c{point.concurrency}: {label}.dataset_type is not accuracy"
                )
                rejected = True
            if "complete" in entry and entry["complete"] is not True:
                misses.append(f"c{point.concurrency}: {label}.complete is not true")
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
            weight = _accuracy_weight(entry, declared, canonical=canonical)
            if weight is None:
                misses.append(
                    f"c{point.concurrency}: {label} has no usable accuracy sample weight"
                )
                continue
            if rejected:
                continue
            native_units, native_problem = _native_accuracy_score_units(
                point, entry_name, entry
            )
            explicit_units, explicit_problem = _explicit_accuracy_score_units(entry)
            provenance_problem = native_problem or explicit_problem
            if provenance_problem is not None:
                misses.append(f"c{point.concurrency}: {label} {provenance_problem}")
                continue
            own_bounds = (
                dataset_bounds.get(resolved_declared_set, {})
                if resolved_declared_set is not None
                else {}
            )
            required_metrics: dict[str, str] = {}
            for metric in (*bounds, *own_bounds):
                required_metrics.setdefault(metric.casefold(), metric)
            scalar_metric = (
                next(iter(required_metrics))
                if list(scores) == ["score"] and len(required_metrics) == 1
                else None
            )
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
                    if resolved_declared_set is not None:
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
                bound = bounds.get(metric) or own_bounds.get(metric)
                if bound is not None and (unit is ScoreUnit.RAW) != (
                    bound[2] is ScoreUnit.RAW
                ):
                    misses.append(
                        f"c{point.concurrency}: {label}.{metric} {unit.value} score "
                        f"unit conflicts with catalog {bound[2].value} bounds"
                    )
                    continue
                normalized = (
                    float(Decimal(str(score)) * 100)
                    if unit is ScoreUnit.FRACTION
                    else score
                )
                normalized_scores[folded_metric] = (unit, normalized)
            for metric, (lower, upper, _) in own_bounds.items():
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
                if resolved is not None:
                    weighted.setdefault(metric, []).append((resolved[1], weight))
        aggregate = {
            metric: _weighted_mean(pairs) for metric, pairs in weighted.items()
        }
        point_had_misses = len(misses) > sample_miss_start
        for metric, (lower, upper, _) in bounds.items():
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
    """Report inaccurate declarations, choice results, and duplicate region carriers."""
    by_region = accuracy_band_carriers(pareto)
    fixed_concurrencies = [
        point.concurrency for point in pareto.points if point.offline != "dedicated"
    ]
    excessive: list[str] = []
    for point in _accuracy_carrying_points(pareto):
        _, problem = _accuracy_mandatory_region(point, pareto, fixed_concurrencies)
        if problem is not None:
            excessive.append(problem)
    for kind, points in by_region.items():
        if len(points) > 1:
            concurrencies = ", ".join(
                f"c{point.concurrency}"
                for point in sorted(points, key=lambda item: item.concurrency)
            )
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
