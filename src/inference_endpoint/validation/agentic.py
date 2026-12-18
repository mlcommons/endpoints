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

"""Agentic model targets over inline, SWE-bench, and full-run OSL evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import TYPE_CHECKING, Any, cast

from inference_endpoint.evaluation.swe_bench_scorer import SWEBenchScorer
from inference_endpoint.validation.accuracy import (
    _accuracy_entry_is_usable,
    _AccuracyItem,
    accuracy_band_carriers,
    finite_accuracy_number,
    is_inline_accuracy_entry,
    load_accuracy_document_entries,
)
from inference_endpoint.validation.regions import MANDATORY_REGIONS, RegionKind

if TYPE_CHECKING:
    from inference_endpoint.validation.catalog import Catalog
    from inference_endpoint.validation.pareto import Pareto
    from inference_endpoint.validation.point import Point

_AGENTIC_SWEBENCH_OBSERVATIONS = 4
_HUNDRED = Decimal(100)


def _target_family(
    catalog: Catalog | None, model_name: str | None, family: str
) -> Mapping[str, Any] | None:
    """Return one model's declared target family, refusing malformed declarations.

    Args:
        catalog (Catalog | None): The catalog that owns the exact model entry.
        model_name (str | None): The model name declared by the pareto.
        family (str): The target family under `agentic_targets`.
    Returns:
        Mapping[str, Any] | None: The family declaration, or `None` when the model,
            target block, or family is absent.
    Raises:
        ValueError: When a present target block or family is not a mapping.
    """
    if catalog is None or model_name is None:
        return None
    model = catalog.models.get(model_name)
    if not isinstance(model, Mapping) or "agentic_targets" not in model:
        return None
    targets = model["agentic_targets"]
    if not isinstance(targets, Mapping):
        raise ValueError(f"{model_name} agentic_targets must be a mapping")
    if family not in targets:
        return None
    declaration = targets[family]
    if not isinstance(declaration, Mapping):
        raise ValueError(f"{model_name} agentic_targets.{family} must be a mapping")
    return declaration


def _declared_dataset(
    declaration: Mapping[str, Any], model_name: str | None, family: str
) -> str:
    """Read a target family's required nonblank dataset name.

    Args:
        declaration (Mapping[str, Any]): The family declaration to read.
        model_name (str | None): The exact model name used in diagnostics.
        family (str): The target family used in diagnostics.
    Returns:
        str: The declared dataset name.
    Raises:
        ValueError: When `dataset` is absent, empty, or not a string.
    """
    dataset = declaration.get("dataset")
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError(
            f"{model_name} agentic_targets.{family}.dataset must be a nonblank string"
        )
    return dataset


def _declared_lower(
    declaration: Mapping[str, Any], model_name: str | None, family: str
) -> float:
    """Read a target family's finite percent floor.

    Args:
        declaration (Mapping[str, Any]): The family declaration to read.
        model_name (str | None): The exact model name used in diagnostics.
        family (str): The target family used in diagnostics.
    Returns:
        float: The finite lower bound, expressed in percent.
    Raises:
        ValueError: When `lower` is absent or not a finite number.
    """
    lower = finite_accuracy_number(declaration.get("lower"))
    if lower is None:
        raise ValueError(
            f"{model_name} agentic_targets.{family}.lower must be a finite number"
        )
    return lower


def _score_declaration(
    declaration: Mapping[str, Any] | None, model_name: str | None, family: str
) -> tuple[str, float] | None:
    """Read one optional dataset score target's name and finite percent floor.

    Args:
        declaration (Mapping[str, Any] | None): The family declaration to read,
            or `None` when the family is absent.
        model_name (str | None): The exact model name used in diagnostics.
        family (str): The dataset-scored target family to read.
    Returns:
        tuple[str, float] | None: The declared dataset and lower bound, or
            `None` when the family is absent.
    Raises:
        ValueError: When the present declaration is malformed.
    """
    if declaration is None:
        return None
    return (
        _declared_dataset(declaration, model_name, family),
        _declared_lower(declaration, model_name, family),
    )


def _accuracy_fraction(entry: Mapping[str, Any]) -> float | None:
    """Read an agentic scalar score only as a finite fraction in `[0, 1]`.

    Agentic accuracy artifacts serialize raw fractions unconditionally. This reader
    performs no bound-dependent unit inference and accepts no bool, non-finite number,
    score mapping, or value outside the raw fraction interval.

    Args:
        entry (Mapping[str, Any]): One accuracy-result dataset entry.
    Returns:
        float | None: The finite raw fraction, or `None` when it is unusable.
    """
    score = finite_accuracy_number(entry.get("score"))
    return score if score is not None and 0.0 <= score <= 1.0 else None


def _decimal_fraction(score: float) -> Decimal:
    """Represent a decoded raw fraction without binary floating-point boundary drift."""
    return Decimal(str(score))


def agentic_inline_accuracy_misses(
    pareto: Pareto, catalog: Catalog | None, model_name: str | None
) -> tuple[str, ...]:
    """Check exactly one usable passing inline fraction at every performance point.

    Dataset role, not dataset-name preference, selects candidates. Native typed
    performance output and untyped legacy aliases supply inline evidence. A typed
    accuracy entry never supplies an inline observation, even under an inline alias.
    Each candidate's own completion and raw fraction are independently required.

    Args:
        pareto (Pareto): The originating pareto.
        catalog (Catalog | None): The exact-model catalog source.
        model_name (str | None): The exact model name to look up.
    Returns:
        tuple[str, ...]: Point-specific missing, duplicate, malformed, incomplete, or
            below-floor observations, empty when the family is absent or holds.
    Raises:
        ValueError: When the present inline declaration is malformed.
    """
    declared = _score_declaration(
        _target_family(catalog, model_name, "inline"), model_name, "inline"
    )
    if declared is None:
        return ()
    dataset, lower = declared
    misses: list[str] = []
    for point in pareto.points:
        candidates = tuple(
            entry
            for name, entry, _ in load_accuracy_document_entries(point)
            if is_inline_accuracy_entry(name, entry)
        )
        label = f"c{point.concurrency}"
        if len(candidates) != 1:
            misses.append(
                f"{label}: expected exactly one inline {dataset} entry, "
                f"found {len(candidates)}"
            )
            continue
        candidate = candidates[0]
        if "complete" in candidate and candidate["complete"] is not True:
            misses.append(f"{label}: inline {dataset} entry is not complete")
            continue
        score = _accuracy_fraction(candidate)
        if score is None:
            misses.append(
                f"{label}: inline {dataset} score is not a finite raw fraction "
                "in [0, 1]"
            )
            continue
        fraction = _decimal_fraction(score)
        if fraction < Decimal(str(lower)) / _HUNDRED:
            misses.append(
                f"{label}: inline {dataset} score {fraction * _HUNDRED:.4f}% "
                f"is below >= {lower:.4f}%"
            )
    return tuple(misses)


def _swebench_declaration(
    catalog: Catalog | None, model_name: str | None
) -> tuple[str, float] | None:
    """Read the optional SWE-bench target and its required observation count.

    Args:
        catalog (Catalog | None): The exact-model catalog source.
        model_name (str | None): The exact model name to look up.
    Returns:
        tuple[str, float] | None: The declared dataset and percent floor, or
            `None` when the family is absent.
    Raises:
        ValueError: When the present declaration is malformed or `mean_of_n`
            declares a policy other than exactly four mandatory-role observations.
    """
    declaration = _target_family(catalog, model_name, "swebench")
    if declaration is None:
        return None
    mean_of_n = declaration.get("mean_of_n")
    if (
        isinstance(mean_of_n, bool)
        or not isinstance(mean_of_n, int)
        or mean_of_n != _AGENTIC_SWEBENCH_OBSERVATIONS
    ):
        raise ValueError(
            f"{model_name} agentic_targets.swebench.mean_of_n must be "
            f"{_AGENTIC_SWEBENCH_OBSERVATIONS}. Other means need new policy "
            "semantics."
        )
    return _score_declaration(declaration, model_name, "swebench")


def _swebench_entries(point: Point, dataset: str) -> tuple[_AccuracyItem, ...]:
    """Return the point's non-inline entries belonging to the declared dataset.

    Args:
        point (Point): One actual mandatory-band carrier.
        dataset (str): The exact declared dataset name.
    Returns:
        tuple[_AccuracyItem, ...]: Every shared loader item in document order.
            Names, entries, and canonical-form flags remain available for shared
            usability validation.
    """
    return tuple(
        (name, entry, canonical)
        for name, entry, canonical in load_accuracy_document_entries(point)
        if name == dataset and not is_inline_accuracy_entry(name, entry)
    )


def _instance_count_miss(kind: RegionKind, point: Point, dataset: str) -> str | None:
    """Return a miss unless the declared dataset resolves to 200 instances."""
    prefix = f"c{point.concurrency} ({kind.value})"
    field = f"{dataset}.accuracy_config.extras.num_instances"
    if point.node is None:
        return None
    client_config, error = point.node.read("config.yaml")
    if error is not None or not isinstance(client_config, Mapping):
        return f"{prefix}: {field} must be set to 200 in config.yaml"
    dataset_config = next(
        (
            entry
            for entry in client_config.get("datasets") or ()
            if isinstance(entry, Mapping) and entry.get("name") == dataset
        ),
        None,
    )
    if dataset_config is None:
        return f"{prefix}: {field} requires a matching dataset entry"
    accuracy_config = dataset_config.get("accuracy_config") or {}
    extras = accuracy_config.get("extras") or {}
    if not isinstance(extras, Mapping):
        return f"{prefix}: {field} must be set to 200"
    count = SWEBenchScorer.external_sample_count(cast(dict[str, Any], extras))
    if count == 200:
        return None
    reported = count if count is not None else extras.get("num_instances")
    return f"{prefix}: {field} must equal 200 (got {reported!r})"


def _role_observation(
    kind: RegionKind, points: tuple[Point, ...], dataset: str
) -> tuple[float | None, str | None]:
    """Read one role's unique actual point and unique usable SWE-bench fraction.

    Args:
        kind (RegionKind): The mandatory role being read.
        points (tuple[Point, ...]): The shared accuracy assignment's carriers.
        dataset (str): The exact declared SWE-bench dataset name.
    Returns:
        tuple[float | None, str | None]: `(score, miss)`, exactly one of which is
            set. A duplicate, missing, incomplete, or malformed observation never
            becomes a shorter mean.
    """
    if len(points) != 1:
        return None, (
            f"{kind.value}: expected exactly one mandatory-band carrier for "
            f"{dataset}, found {len(points)}"
        )
    point = points[0]
    count_miss = _instance_count_miss(kind, point, dataset)
    if count_miss is not None:
        return None, count_miss
    entries = _swebench_entries(point, dataset)
    if len(entries) != 1:
        return None, (
            f"c{point.concurrency} ({kind.value}): expected exactly one {dataset} "
            f"validation entry, found {len(entries)}"
        )
    item = entries[0]
    _, entry, _ = item
    if "complete" in entry and entry["complete"] is not True:
        return None, (
            f"c{point.concurrency} ({kind.value}): {dataset} entry is not complete"
        )
    score = _accuracy_fraction(entry)
    if score is None:
        return None, (
            f"c{point.concurrency} ({kind.value}): {dataset} score is not a "
            "finite raw fraction in [0, 1]"
        )
    if not _accuracy_entry_is_usable(item):
        return None, (
            f"c{point.concurrency} ({kind.value}): {dataset} entry has no usable "
            "validation evidence"
        )
    return score, None


def agentic_swebench_accuracy_misses(
    pareto: Pareto, catalog: Catalog | None, model_name: str | None
) -> tuple[str, ...]:
    """Check the unweighted mean of four mandatory-role SWE-bench fractions.

    The shared `accuracy_band_carriers` assignment supplies one actual submitted
    point per role. Choice-point and inline evidence cannot enter this mean. An
    entry's sample counts and repeats do not change its single-observation weight.

    Args:
        pareto (Pareto): The originating pareto.
        catalog (Catalog | None): The exact-model catalog source.
        model_name (str | None): The exact model name to look up.
    Returns:
        tuple[str, ...]: Missing, duplicate, malformed, incomplete, or below-floor
            mean evidence, empty when the family is absent or holds. Evidence errors
            suppress the mean verdict rather than producing a shorter mean.
    Raises:
        ValueError: When the present SWE-bench declaration is malformed.
    """
    declared = _swebench_declaration(catalog, model_name)
    if declared is None:
        return ()
    dataset, lower = declared
    carriers = accuracy_band_carriers(pareto)
    scores: list[Decimal] = []
    misses: list[str] = []
    for kind in MANDATORY_REGIONS:
        score, miss = _role_observation(kind, carriers[kind], dataset)
        if miss is not None:
            misses.append(miss)
        elif score is not None:
            scores.append(_decimal_fraction(score))
    if misses:
        return tuple(misses)
    mean_fraction = sum(scores, Decimal(0)) / _AGENTIC_SWEBENCH_OBSERVATIONS
    if mean_fraction >= Decimal(str(lower)) / _HUNDRED:
        return ()
    return (
        f"{dataset} four-role mean {mean_fraction * _HUNDRED:.4f}% is below "
        f">= {lower:.4f}%",
    )


def _osl_declaration(
    catalog: Catalog | None, model_name: str | None
) -> tuple[str, float, float] | None:
    """Read the optional full-run summary field and inclusive OSL band.

    Args:
        catalog (Catalog | None): The exact-model catalog source.
        model_name (str | None): The exact model name to look up.
    Returns:
        tuple[str, float, float] | None: `(field, low, high)`, or `None` when the
            family is absent.
    Raises:
        ValueError: When the field is not a nonblank string or the band does not
            contain two finite ordered bounds.
    """
    declaration = _target_family(catalog, model_name, "osl")
    if declaration is None:
        return None
    field = declaration.get("field")
    if not isinstance(field, str) or not field.strip():
        raise ValueError(
            f"{model_name} agentic_targets.osl.field must be a nonblank string"
        )
    band = declaration.get("band")
    if (
        not isinstance(band, Sequence)
        or isinstance(band, str | bytes)
        or len(band) != 2
    ):
        raise ValueError(f"{model_name} agentic_targets.osl.band must be [low, high]")
    low = finite_accuracy_number(band[0])
    high = finite_accuracy_number(band[1])
    if low is None or high is None or low > high:
        raise ValueError(
            f"{model_name} agentic_targets.osl.band must contain finite "
            "ordered bounds [low, high]"
        )
    return field, low, high


def _full_run_osl_average(point: Point, field: str) -> float | None:
    """Read one complete, non-partial full-run OSL average from real summary data.

    Args:
        point (Point): The point whose summary artifact supplies the evidence.
        field (str): The catalog's top-level full-run summary field.
    Returns:
        float | None: The nested `output_sequence_lengths.avg`, or `None` for an
            incomplete report, unreadable structure, nonpositive or nonintegral
            counted turns, explicit partial evidence, or a non-finite average.
            Windowed OSL is never consulted.
    """
    if point.node is None:
        return None
    summary, error = point.node.read("result_summary.json")
    if error is not None or not isinstance(summary, Mapping):
        return None
    if summary.get("complete") is not True:
        return None
    full_run = summary.get(field)
    if not isinstance(full_run, Mapping):
        return None
    lengths = full_run.get("output_sequence_lengths")
    if not isinstance(lengths, Mapping):
        return None
    average = finite_accuracy_number(lengths.get("avg"))
    turns = finite_accuracy_number(full_run.get("n_turns_counted"))
    if average is None or turns is None or turns <= 0 or not turns.is_integer():
        return None
    if full_run.get("partial", False) is not False:
        return None
    return average


def agentic_osl_band_misses(
    pareto: Pareto, catalog: Catalog | None, model_name: str | None
) -> tuple[str, ...]:
    """Check every performance point's complete full-run OSL against its band.

    Args:
        pareto (Pareto): The originating pareto.
        catalog (Catalog | None): The exact-model catalog source.
        model_name (str | None): The exact model name to look up.
    Returns:
        tuple[str, ...]: Point-specific unusable full-run evidence or band
            misses, empty when the family is absent or every point holds. Both
            declared endpoints are inclusive.
    Raises:
        ValueError: When the present OSL declaration is malformed.
    """
    declared = _osl_declaration(catalog, model_name)
    if declared is None:
        return ()
    field, low, high = declared
    misses: list[str] = []
    for point in pareto.points:
        average = _full_run_osl_average(point, field)
        if average is None:
            misses.append(
                f"c{point.concurrency}: {field} has no usable complete, "
                "non-partial full-run OSL average"
            )
            continue
        if average < low or average > high:
            misses.append(
                f"c{point.concurrency}: {field} OSL average {average:.4f} is "
                f"outside [{low:.4f}, {high:.4f}]"
            )
    return tuple(misses)
