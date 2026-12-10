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

"""Direct tests for canonical accuracy document and raw evidence contracts."""

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from inference_endpoint.validation.accuracy import (
    _accuracy_document_entries,
    _accuracy_entries,
    _accuracy_entry_is_usable,
    _accuracy_entry_scores,
    _accuracy_integer,
    _accuracy_score_problem,
    _accuracy_validation_entries,
    _declared_accuracy_key,
    _decoded_accuracy_score,
    _invalid_accuracy_sample_field,
    _raw_accuracy_scores,
    finite_accuracy_number,
    is_inline_accuracy_entry,
    load_accuracy_document_entries,
)
from inference_endpoint.validation.point import Point
from inference_endpoint.validation.tree import Node, RuleScopes

pytestmark = pytest.mark.unit

_OMITTED = object()


def _point(
    root: Path,
    document: Any = _OMITTED,
    *,
    raw_document: bytes | None = None,
) -> Point:
    """Build one point node with an optional accuracy artifact."""
    root.mkdir(parents=True, exist_ok=True)
    if document is not _OMITTED:
        (root / "accuracy_results.json").write_text(
            json.dumps(document), encoding="utf-8"
        )
    if raw_document is not None:
        (root / "accuracy_results.json").write_bytes(raw_document)
    return Point(
        offline=None,
        concurrency=16,
        system_tps=1.0,
        system_desc={},
        node=Node(RuleScopes.POINT, root),
    )


def _detached_point() -> Point:
    return Point(offline=None, concurrency=16, system_tps=1.0, system_desc={})


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        (
            {
                "accuracy_scores": [
                    {"dataset_name": "first", "score": "0.5"},
                    "not an entry",
                    {"dataset_name": 7, "score": None},
                    {"dataset_name": "second", "score": "bad"},
                ]
            },
            [("first", False), (None, False), ("second", False)],
        ),
        (
            {
                "accuracy_scores": {
                    "first": {"score": 0.5},
                    "not an entry": None,
                    "second": {"score": "bad"},
                }
            },
            [("first", False), ("second", False)],
        ),
        (
            {
                "complete": True,
                "first": {"exact_match": "0.5"},
                "not an entry": None,
                "second": {"score": "bad"},
                "breakdown": {"must_not_become": "an entry"},
            },
            [("first", True), ("second", True)],
        ),
    ],
    ids=["sequence", "mapping", "canonical"],
)
def test_document_forms_preserve_order_names_and_canonical_layout(
    tmp_path, document, expected
):
    items = load_accuracy_document_entries(_point(tmp_path, document))

    assert [(name, canonical) for name, _, canonical in items] == expected


def test_direct_entry_projection_drops_non_mapping_entries_and_string_roots():
    assert _accuracy_entries("not entries") == []
    assert _accuracy_entries([{"score": 1}, None, 2]) == [(None, {"score": 1}, False)]
    assert _accuracy_entries({1: {"score": 1}}, canonical=True) == [
        (None, {"score": 1}, True)
    ]


@pytest.mark.parametrize("marker", [False, None, 0, 1, "true", "false"])
def test_present_outer_completion_marker_requires_boolean_true(tmp_path, marker):
    document = {
        "complete": marker,
        "dataset": {"exact_match": 0.9},
    }

    assert load_accuracy_document_entries(_point(tmp_path, document)) == ()


def test_accuracy_scores_presence_prevents_canonical_direct_field_fallback(tmp_path):
    document = {
        "accuracy_scores": None,
        "dataset": {"exact_match": 0.9},
    }

    assert _accuracy_document_entries(document) == []
    assert load_accuracy_document_entries(_point(tmp_path, document)) == ()


@pytest.mark.parametrize("document", [None, [], "score", 1])
def test_non_mapping_documents_have_no_readable_entries(tmp_path, document):
    assert load_accuracy_document_entries(_point(tmp_path, document)) == ()


def test_missing_unreadable_and_detached_documents_have_no_readable_entries(tmp_path):
    assert load_accuracy_document_entries(_point(tmp_path / "missing")) == ()
    unreadable = _point(tmp_path / "unreadable", raw_document=b"{not json")
    assert load_accuracy_document_entries(unreadable) == ()
    assert load_accuracy_document_entries(_detached_point()) == ()


def test_present_null_score_does_not_read_direct_fields_or_writer_bookkeeping():
    entry = {
        "score": None,
        "exact_match": 95.0,
        "complete": True,
        "duration_s": 41.2,
        "num_repeats": 8,
        "n_osl_samples": 240,
        "n_missing_usage": 0,
        "output_sequence_lengths": {"mean": 12.0},
        "score_units": {"score": "percent"},
    }

    assert _raw_accuracy_scores(entry, canonical=False) == [("score", None)]
    assert _raw_accuracy_scores(entry, canonical=True) == [("score", None)]
    assert _accuracy_entry_scores(entry, canonical=False) == {}
    assert _accuracy_entry_scores(entry, canonical=True) == {}
    assert _accuracy_score_problem(entry, canonical=False) == "score"
    assert _accuracy_score_problem(entry, canonical=True) == "score"


def test_present_score_mapping_takes_precedence_over_every_direct_field():
    entry = {
        "score": {"exact_match": "95.5", "bad": None},
        "exact_match": 1.0,
        "duration_s": 20,
    }

    assert _raw_accuracy_scores(entry, canonical=True) == [
        ("exact_match", "95.5"),
        ("bad", None),
    ]
    assert _accuracy_entry_scores(entry, canonical=True) == {"exact_match": 95.5}
    assert _accuracy_score_problem(entry, canonical=True) == "bad"


def test_direct_metrics_require_the_canonical_layout():
    entry = {
        "dataset_name": "dataset",
        "complete": True,
        "exact_match": "95.0",
        "duration_s": 41.2,
        "n_repeats": "4",
        "score_units": {"exact_match": "percent"},
    }

    assert _raw_accuracy_scores(entry, canonical=False) == []
    assert _accuracy_entry_scores(entry) == {}
    assert _accuracy_score_problem(entry, canonical=False) == "score"
    assert _raw_accuracy_scores(entry, canonical=True) == [("exact_match", "95.0")]
    assert _accuracy_entry_scores(entry, canonical=True) == {"exact_match": 95.0}
    assert _accuracy_score_problem(entry, canonical=True) is None


def test_sequence_entry_direct_fields_are_not_an_implicit_score_slot(tmp_path):
    point = _point(
        tmp_path,
        {
            "accuracy_scores": [
                {"dataset_name": "dataset", "exact_match": 95.0, "duration_s": 4}
            ]
        },
    )

    items = load_accuracy_document_entries(point)
    assert len(items) == 1
    _, entry, canonical = items[0]
    assert canonical is False
    assert _raw_accuracy_scores(entry, canonical=canonical) == []
    assert _accuracy_entry_scores(entry, canonical=canonical) == {}
    assert _accuracy_score_problem(entry, canonical=canonical) == "score"
    assert _accuracy_entry_is_usable(items[0]) is False


@pytest.mark.parametrize("bad_score", ["n/a", None, {"exact_match": None}])
def test_undecodable_entries_survive_beside_valid_raw_evidence(tmp_path, bad_score):
    point = _point(
        tmp_path,
        {
            "accuracy_scores": [
                {"dataset_name": "valid", "score": "95.0"},
                {"dataset_name": "invalid", "score": bad_score},
            ]
        },
    )

    items = load_accuracy_document_entries(point)
    assert [(name, canonical) for name, _, canonical in items] == [
        ("valid", False),
        ("invalid", False),
    ]
    assert _accuracy_entry_scores(items[0][1]) == {"score": 95.0}
    assert _accuracy_entry_is_usable(items[0]) is True
    assert _accuracy_score_problem(items[1][1], canonical=False) == (
        "exact_match" if isinstance(bad_score, Mapping) else "score"
    )
    assert _accuracy_entry_is_usable(items[1]) is False


@pytest.mark.parametrize(
    ("name", "entry", "expected"),
    [
        (None, {"dataset_name": "agentic_combined"}, True),
        (None, {"dataset_name": "performance"}, True),
        ("performance", {}, True),
        ("other", {"dataset_type": "performance"}, True),
        ("performance", {"dataset_type": "accuracy"}, False),
        ("agentic_combined", {"dataset_type": "accuracy"}, False),
        ("agentic_combined", {"dataset_type": None}, False),
        (None, {"dataset_name": "swe_bench"}, False),
    ],
)
def test_inline_role_uses_present_dataset_type_before_legacy_aliases(
    name, entry, expected
):
    assert is_inline_accuracy_entry(name, entry) is expected


def test_validation_entry_selection_uses_the_same_role_precedence(tmp_path):
    point = _point(
        tmp_path,
        {
            "accuracy_scores": {
                "legacy_performance": {"dataset_name": "performance", "score": 1.0},
                "other": {"dataset_name": "agentic_combined", "score": 2.0},
                "performance": {"dataset_type": "accuracy", "score": 3.0},
                "agentic_combined": {"dataset_type": None, "score": 4.0},
                "combined": {"dataset_type": "performance", "score": 5.0},
                "dataset": {"dataset_type": "accuracy", "score": 6.0},
            }
        },
    )

    items = _accuracy_validation_entries(point)
    assert [name for name, _, _ in items] == [
        "performance",
        "agentic_combined",
        "dataset",
    ]
    assert [entry["score"] for _, entry, _ in items] == [3.0, 4.0, 6.0]
    assert _accuracy_validation_entries(_detached_point()) == ()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("12.5", 12.5), (0, 0.0), (-2, -2.0), (1.25, 1.25)],
)
def test_finite_accuracy_number_accepts_finite_numeric_evidence(raw, expected):
    assert finite_accuracy_number(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        None,
        True,
        False,
        "nan",
        "inf",
        float("nan"),
        float("inf"),
        float("-inf"),
        10**10000,
        {},
        [],
    ],
    ids=[
        "missing",
        "true",
        "false",
        "nan-text",
        "inf-text",
        "nan",
        "inf",
        "neg-inf",
        "huge-int",
        "mapping",
        "sequence",
    ],
)
def test_finite_accuracy_number_rejects_non_numeric_and_non_finite_evidence(raw):
    assert finite_accuracy_number(raw) is None


def test_raw_score_decoding_retains_numeric_non_finite_values_for_diagnosis():
    assert _decoded_accuracy_score("1e2") == 100.0
    assert math.isnan(_decoded_accuracy_score(float("nan")))
    assert _decoded_accuracy_score(float("inf")) == float("inf")
    assert _decoded_accuracy_score(float("-inf")) == float("-inf")
    assert _decoded_accuracy_score("nan") is None
    assert _decoded_accuracy_score(True) is None
    assert _decoded_accuracy_score(10**10000) is None
    assert _accuracy_score_problem({"score": float("inf")}, canonical=False) is None


@pytest.mark.parametrize(
    ("raw", "positive", "expected"),
    [
        ("2", True, 2),
        ("2.0", True, 2),
        (0, False, 0),
        (0, True, None),
        (-1, False, None),
        (True, False, None),
        (1.5, False, None),
        ("1.5", False, None),
        (10**1000, True, 10**1000),
        ("1e1000000000", True, None),
    ],
)
def test_accuracy_integer_enforces_integrality_and_the_selected_zero_boundary(
    raw, positive, expected
):
    assert _accuracy_integer(raw, positive=positive) == expected


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ({"num_samples": 0}, "num_samples"),
        ({"unit_samples": -1}, "unit_samples"),
        ({"total_samples": -1}, "total_samples"),
        ({"total_samples": 0}, None),
        ({"num_repeats": 0}, "num_repeats"),
        ({"n_repeats": 0}, None),
    ],
)
def test_invalid_sample_metadata_names_only_fields_active_for_its_layout(
    entry, expected
):
    assert _invalid_accuracy_sample_field(entry, canonical=False) == expected


@pytest.mark.parametrize("raw", [0, -1, True, 1.5, "1.5", None])
def test_canonical_n_repeats_must_be_a_positive_integer(raw):
    assert _invalid_accuracy_sample_field({"n_repeats": raw}, canonical=True) == (
        "n_repeats"
    )
    assert _invalid_accuracy_sample_field({"n_repeats": "2"}, canonical=True) is None


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        (("dataset", {"score": 0.9}, False), True),
        (
            (
                "dataset",
                {"dataset_type": "accuracy", "complete": True, "score": "0.9"},
                False,
            ),
            True,
        ),
        (("dataset", {"exact_match": 0.9}, True), True),
        (("dataset", {"exact_match": 0.9}, False), False),
        (("dataset", {"score": 0.9, "complete": False}, False), False),
        (("dataset", {"score": 0.9, "complete": 1}, False), False),
        (("dataset", {"score": 0.9, "dataset_type": None}, False), False),
        (("dataset", {"score": 0.9, "dataset_type": "performance"}, False), False),
        (("dataset", {"score": {}}, False), False),
        (("dataset", {"score": True}, False), False),
        (("dataset", {"score": float("nan")}, False), False),
        (("dataset", {"score": float("inf")}, False), False),
        (("dataset", {"score": 0.9, "unit_samples": 0}, False), False),
        (("dataset", {"score": 0.9, "total_samples": 0}, False), True),
        (("dataset", {"score": 0.9, "n_repeats": 0}, False), True),
        (("dataset", {"score": 0.9, "n_repeats": 0}, True), False),
    ],
)
def test_selected_entry_usability_checks_identity_scores_and_sample_metadata(
    item, expected
):
    assert _accuracy_entry_is_usable(item) is expected


@pytest.mark.parametrize("marker", [False, None, 0, 1, "true", "false"])
def test_entry_completion_marker_requires_boolean_true(marker):
    item = ("dataset", {"score": 0.9, "complete": marker}, False)

    assert _accuracy_entry_is_usable(item) is False


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (None, None),
        ("aime", None),
        ("aime25hard", None),
        ("aime25::hard", "aime25"),
    ],
    ids=["unnamed", "partial-name", "partial-suffix", "set-prefix"],
)
def test_declared_accuracy_key_preserves_name_boundaries(name, expected):
    assert _declared_accuracy_key(name, {"aime25": {}}) == expected


def test_declared_accuracy_key_prefers_exact_identity():
    declared = {"aime25": {}, "aime25::hard": {}}

    assert _declared_accuracy_key("aime25::hard", declared) == "aime25::hard"


def test_declared_accuracy_key_rejects_ambiguous_set_prefixes():
    declared = {"aime25": {}, "aime25::hard": {}}

    assert _declared_accuracy_key("aime25::hard::repeat-1", declared) is None
