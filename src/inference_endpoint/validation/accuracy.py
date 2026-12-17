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

"""Readers for canonical and producer-shaped accuracy evidence documents."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from inference_endpoint.validation.refs import decode_number

if TYPE_CHECKING:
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
