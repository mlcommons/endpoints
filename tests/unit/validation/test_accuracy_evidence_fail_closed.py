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

"""Contract tests for fail-closed accuracy evidence handling."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from inference_endpoint.validation.accuracy import load_accuracy_document_entries
from inference_endpoint.validation.catalog import Catalog
from inference_endpoint.validation.pareto import Pareto
from submission_helpers import OMITTED, Run, write_run, write_upload

pytestmark = pytest.mark.unit

SYSTEM = ("sys", "model")
MODEL = "test-model"
DEFAULT_MODEL: dict[str, Any] = {
    "accuracy_targets": {
        "exact_match": {"lower": 50.0, "unit": "percent"},
    },
    "min_queries": 1,
}


def _entry(
    name: str = "dataset",
    *,
    score: Any = 0.9,
    unit_samples: Any = 100,
    total_samples: Any = 100,
    dataset_type: Any = OMITTED,
    complete: Any = OMITTED,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one producer-shaped accuracy entry."""
    entry = {
        "dataset_name": name,
        "score": score,
        "score_units": {"score": "fraction"},
    }
    for key, value in (
        ("unit_samples", unit_samples),
        ("total_samples", total_samples),
        ("dataset_type", dataset_type),
        ("complete", complete),
    ):
        if value is not OMITTED:
            entry[key] = value
    if extra is not None:
        entry.update(extra)
    return entry


def _document(*entries: Mapping[str, Any]) -> dict[str, Any]:
    return {"accuracy_scores": [dict(entry) for entry in entries]}


def _pareto(
    tmp_path: Path,
    document: Mapping[str, Any],
    *,
    model: Mapping[str, Any] | None = None,
) -> Pareto:
    """Write and walk one upload carrying `document`."""
    run = Run(
        concurrency=16,
        config_extra={"model_name": MODEL, "region": "low_latency"},
    )
    root = tmp_path / "upload"
    run_dir = root / "results" / SYSTEM[0] / SYSTEM[1] / run.name()
    write_run(run_dir, run)
    (run_dir / "accuracy_results.json").write_text(
        json.dumps(document), encoding="utf-8"
    )
    declared_model = DEFAULT_MODEL if model is None else dict(model)
    catalog = Catalog(models={MODEL: declared_model}, datasets={})
    return write_upload(root, {SYSTEM: [run]}, ruleset=catalog).paretos[0]


def _declared_model() -> dict[str, Any]:
    return {
        "accuracy_targets": {
            "exact_match": {"lower": 82.2987, "unit": "percent"},
        },
        "accuracy_datasets": {
            "aime25": {"unit_samples": 30, "num_repeats": 8},
            "gpqa": {"unit_samples": 198, "num_repeats": 5},
            "livecodebench": {"unit_samples": 1055, "num_repeats": 3},
        },
    }


def _declared_entries() -> list[dict[str, Any]]:
    return [
        _entry("aime25", unit_samples=30, total_samples=240),
        _entry("gpqa", unit_samples=198, total_samples=990),
        _entry("livecodebench", unit_samples=1055, total_samples=3165),
    ]


@pytest.mark.parametrize("bad_weight", [-1, 0, 1.5, True, float("nan"), float("inf")])
def test_invalid_weights_are_misses_and_cannot_supply_coverage(tmp_path, bad_weight):
    pareto = _pareto(
        tmp_path,
        _document(_entry(unit_samples=bad_weight)),
    )

    misses = pareto.derived()["accuracy_gate_misses"]
    assert any("dataset.unit_samples" in miss for miss in misses)
    assert pareto.entryless_accuracy_points() == (16,)
    assert "low_latency" in pareto.accuracy_uncovered_regions()


def test_invalid_num_samples_cannot_hide_behind_unit_samples(tmp_path):
    pareto = _pareto(
        tmp_path,
        _document(_entry(extra={"num_samples": -20})),
    )

    assert any("dataset.num_samples" in miss for miss in pareto.accuracy_gate_misses())
    assert pareto.entryless_accuracy_points() == (16,)


@pytest.mark.parametrize("bad_count", [-1, 1.5, True, float("nan"), float("inf")])
def test_invalid_issued_counts_are_named(tmp_path, bad_count):
    pareto = _pareto(
        tmp_path,
        _document(_entry(total_samples=bad_count)),
    )

    assert any(
        "dataset.total_samples" in miss for miss in pareto.accuracy_gate_misses()
    )
    assert pareto.entryless_accuracy_points() == (16,)


def test_zero_issued_count_is_valid_below_a_declared_per_set_minimum(tmp_path):
    model = {
        **DEFAULT_MODEL,
        "accuracy_datasets": {"dataset": {"unit_samples": 1}},
    }
    pareto = _pareto(tmp_path, _document(_entry(total_samples=0)), model=model)

    misses = pareto.accuracy_gate_misses()
    assert "c16: dataset has 0 issued accuracy samples < declared minimum 1" in misses
    assert not any("total_samples is not" in miss for miss in misses)


def test_explicit_null_score_does_not_read_writer_bookkeeping(tmp_path):
    entry = _entry(
        "dataset",
        score=None,
        total_samples=240,
        complete=True,
        dataset_type="accuracy",
        extra={
            "num_repeats": 8,
            "duration_s": 41.2,
            "n_osl_samples": 240,
            "n_osl_samples_client": 240,
            "n_missing_usage": 0,
            "output_sequence_lengths": {"mean": 12.0},
        },
    )
    asymmetric_model = {
        "accuracy_targets": {
            "exact_match": {"lower": 1, "unit": "percent"},
            "duration_s": {"lower": 1, "unit": "raw"},
        },
        "min_queries": 1,
    }
    pareto = _pareto(
        tmp_path,
        _document(entry),
        model=asymmetric_model,
    )

    misses = pareto.accuracy_gate_misses()
    assert any("dataset.score" in miss for miss in misses)
    assert not any(".num_repeats" in miss for miss in misses)
    assert pareto.entryless_accuracy_points() == (16,)
    assert "low_latency" in pareto.accuracy_uncovered_regions()


def test_sequence_direct_fields_are_not_an_implicit_score_slot(tmp_path):
    entry = _entry()
    del entry["score"]
    entry["exact_match"] = 95.0
    pareto = _pareto(tmp_path, _document(entry))

    assert any("dataset.score" in miss for miss in pareto.accuracy_gate_misses())
    assert pareto.entryless_accuracy_points() == (16,)


def test_lacking_score_slot_cannot_remap_multiple_gated_metrics(tmp_path):
    model = {
        "accuracy_targets": {
            "rouge1": {"lower": 1, "unit": "percent"},
            "rouge2": {"lower": 1, "unit": "percent"},
        },
        "min_queries": 1,
    }
    pareto = _pareto(tmp_path, _document(_entry(score=0.9)), model=model)

    misses = pareto.accuracy_gate_misses()
    assert sum("has no usable accuracy score" in miss for miss in misses) == 2


def test_declared_unit_weight_applies_when_artifact_weight_is_absent(tmp_path):
    entries = _declared_entries()
    entries[0]["score"] = {"exact_match": 100.0}
    entries[1]["score"] = {"exact_match": 80.0}
    entries[2]["score"] = {"exact_match": 74.0}
    for entry in entries:
        entry["score_units"] = {"exact_match": "percent"}
    del entries[0]["unit_samples"]
    pareto = _pareto(
        tmp_path,
        _document(*entries),
        model=_declared_model(),
    )

    # The catalog's 30/198/1055 weights produce 75.5339, not an unweighted mean.
    assert pareto.accuracy_gate_misses() == (
        "c16: exact_match 75.5339 outside >= 82.2987",
    )


def test_incomplete_score_cannot_pass_gate_or_supply_coverage(tmp_path):
    pareto = _pareto(tmp_path, _document(_entry(complete=False)))

    assert any(".complete" in miss for miss in pareto.accuracy_gate_misses())
    assert pareto.entryless_accuracy_points() == (16,)
    assert "low_latency" in pareto.accuracy_uncovered_regions()


@pytest.mark.parametrize(
    "document",
    [
        {
            "dataset": {
                "complete": True,
                "exact_match": 0.9,
                "score_units": {"exact_match": "fraction"},
                "unit_samples": 100,
                "total_samples": 100,
            }
        },
        {"accuracy_scores": {"dataset": _entry(complete=True)}},
        _document(_entry(complete=True)),
    ],
    ids=["canonical", "accuracy-scores-mapping", "accuracy-scores-sequence"],
)
def test_outer_incomplete_document_cannot_supply_accuracy_evidence(tmp_path, document):
    valid = _pareto(tmp_path / "valid", document)
    incomplete = _pareto(tmp_path / "incomplete", {**document, "complete": False})

    assert load_accuracy_document_entries(incomplete.points[0]) == ()
    assert incomplete.entryless_accuracy_points() == (16,)
    assert "low_latency" in incomplete.accuracy_uncovered_regions()

    assert len(load_accuracy_document_entries(valid.points[0])) == 1
    assert valid.accuracy_gate_misses() == ()
    assert valid.entryless_accuracy_points() == ()
    assert "low_latency" not in valid.accuracy_uncovered_regions()


@pytest.mark.parametrize("marker", [None, 0, 1, "false", "true"])
def test_outer_completion_marker_must_be_boolean_true(tmp_path, marker):
    pareto = _pareto(
        tmp_path,
        {**_document(_entry(complete=True)), "complete": marker},
    )

    assert load_accuracy_document_entries(pareto.points[0]) == ()
    assert pareto.entryless_accuracy_points() == (16,)
    assert "low_latency" in pareto.accuracy_uncovered_regions()


@pytest.mark.parametrize("bad_score", ["n/a", None, {"exact_match": None}])
def test_undecodable_entries_survive_beside_a_valid_score(tmp_path, bad_score):
    pareto = _pareto(
        tmp_path,
        _document(
            _entry(
                "valid",
                score=95.0,
                extra={"score_units": {"score": "percent"}},
            ),
            _entry("invalid", score=bad_score, unit_samples=50, total_samples=50),
        ),
        model={
            **DEFAULT_MODEL,
            "accuracy_datasets": {
                "valid": {"unit_samples": 100},
                "invalid": {"unit_samples": 50},
            },
        },
    )

    misses = pareto.accuracy_gate_misses()
    assert any(
        "invalid." in miss and "has no usable accuracy score" in miss for miss in misses
    )


def test_complete_valid_model_without_declared_targets_still_passes(tmp_path):
    pareto = _pareto(
        tmp_path,
        _document(_entry(dataset_type="accuracy", complete=True)),
        model={"accuracy_targets": {}},
    )

    assert pareto.accuracy_gate_misses() == ()
    assert pareto.entryless_accuracy_points() == ()
    assert "low_latency" not in pareto.accuracy_uncovered_regions()


def test_declared_sample_minimum_applies_without_metric_targets(tmp_path):
    model = {
        "accuracy_targets": {},
        "accuracy_datasets": {"dataset": {"unit_samples": 2, "num_repeats": 4}},
    }
    pareto = _pareto(
        tmp_path,
        _document(
            _entry(
                unit_samples=2,
                total_samples=1,
                dataset_type="accuracy",
                complete=True,
            )
        ),
        model=model,
    )

    assert pareto.accuracy_gate_misses() == (
        "c16: dataset has 1 issued accuracy samples < declared minimum 8",
    )


def test_missing_declared_set_is_reported_without_metric_targets(tmp_path):
    model = {
        "accuracy_targets": {},
        "accuracy_datasets": {"dataset": {}, "missing": {}},
    }
    pareto = _pareto(tmp_path, _document(_entry()), model=model)

    assert pareto.accuracy_gate_misses() == (
        "c16: no accuracy entry for declared set(s) missing",
    )


def test_duplicate_declared_set_is_reported_without_metric_targets(tmp_path):
    model = {
        "accuracy_targets": {},
        "accuracy_datasets": {"dataset": {}},
    }
    pareto = _pareto(tmp_path, _document(_entry(), _entry()), model=model)

    assert pareto.accuracy_gate_misses() == (
        "c16: multiple accuracy entries for declared set dataset",
    )


def test_every_declared_set_must_have_an_entry(tmp_path):
    pareto = _pareto(
        tmp_path,
        _document(_declared_entries()[0]),
        model=_declared_model(),
    )

    misses = pareto.accuracy_gate_misses()
    assert "c16: no accuracy entry for declared set(s) gpqa, livecodebench" in misses


def test_declared_dataset_must_supply_the_gated_metric(tmp_path):
    entries = _declared_entries()
    entries[0]["score"] = {"exact_match": 95.0}
    entries[1]["score"] = {"exact_match": 95.0}
    entries[2]["score"] = {"pass_at_1": 10.0}
    for entry in entries[:2]:
        entry["score_units"] = {"exact_match": "percent"}
    pareto = _pareto(
        tmp_path,
        _document(*entries),
        model=_declared_model(),
    )

    assert any(
        "livecodebench.exact_match" in miss for miss in pareto.accuracy_gate_misses()
    )


def test_declared_scalar_score_maps_to_one_unambiguous_metric(tmp_path):
    entries = _declared_entries()
    entries[0]["score"] = {"exact_match": 95.0}
    entries[1]["score"] = {"exact_match": 95.0}
    entries[2]["score"] = 10.0
    for entry in entries[:2]:
        entry["score_units"] = {"exact_match": "percent"}
    entries[2]["score_units"] = {"score": "percent"}
    pareto = _pareto(
        tmp_path,
        _document(*entries),
        model=_declared_model(),
    )

    misses = pareto.accuracy_gate_misses()
    assert not any("livecodebench.exact_match" in miss for miss in misses)
    assert any("exact_match" in miss and "outside" in miss for miss in misses)


def test_producer_num_repeats_supplies_issued_count(tmp_path):
    model = {
        **DEFAULT_MODEL,
        "accuracy_datasets": {
            "dataset": {"unit_samples": 100, "num_repeats": 8},
        },
    }
    pareto = _pareto(
        tmp_path,
        _document(_entry(total_samples=OMITTED, extra={"num_repeats": 8})),
        model=model,
    )

    assert pareto.accuracy_gate_misses() == ()


def test_canonical_n_repeats_supplies_issued_count(tmp_path):
    model = {
        **DEFAULT_MODEL,
        "accuracy_datasets": {
            "dataset": {"unit_samples": 100, "num_repeats": 8},
        },
    }
    pareto = _pareto(
        tmp_path,
        {
            "dataset": {
                "exact_match": 0.9,
                "score_units": {"exact_match": "fraction"},
                "num_samples": 100,
                "n_repeats": 8,
            }
        },
        model=model,
    )

    assert pareto.accuracy_gate_misses() == ()


@pytest.mark.parametrize("bad_repeats", [0, -1, 0.5, True, float("nan"), float("inf")])
def test_invalid_producer_repeats_are_not_clamped(tmp_path, bad_repeats):
    pareto = _pareto(
        tmp_path,
        _document(_entry(total_samples=OMITTED, extra={"num_repeats": bad_repeats})),
    )

    assert any("dataset.num_repeats" in miss for miss in pareto.accuracy_gate_misses())
    assert pareto.entryless_accuracy_points() == (16,)


def test_duplicate_declared_dataset_is_rejected(tmp_path):
    entries = [*_declared_entries(), _declared_entries()[0]]
    pareto = _pareto(
        tmp_path,
        _document(*entries),
        model=_declared_model(),
    )

    assert pareto.accuracy_gate_misses() == (
        "c16: multiple accuracy entries for declared set aime25",
    )


def test_each_declared_dataset_must_meet_its_own_issued_shape(tmp_path):
    entries = [
        _entry("aime25", unit_samples=2500, total_samples=2500),
        _entry("gpqa", unit_samples=990, total_samples=990),
        _entry("livecodebench", unit_samples=1000, total_samples=1000),
    ]
    pareto = _pareto(
        tmp_path,
        _document(*entries),
        model=_declared_model(),
    )

    misses = pareto.accuracy_gate_misses()
    assert any("livecodebench" in miss and "1000" in miss for miss in misses)


def test_null_dataset_type_is_rejected_as_accuracy_evidence(tmp_path):
    pareto = _pareto(
        tmp_path,
        _document(_entry(dataset_type=None)),
    )

    assert any("dataset_type" in miss for miss in pareto.accuracy_gate_misses())
    assert pareto.entryless_accuracy_points() == (16,)
    assert "low_latency" in pareto.accuracy_uncovered_regions()


def test_scored_samples_must_cover_the_declared_dataset(tmp_path):
    model = {
        "accuracy_targets": {
            "exact_match": {"lower": 80.0, "unit": "percent"},
        },
        "accuracy_datasets": {
            "deepseek_r1_accuracy": {
                "unit_samples": 4388,
                "aliases": ["legacy_mlperf_deepseek_r1"],
            },
        },
    }
    entry = _entry(
        "legacy_mlperf_deepseek_r1",
        score=81.0,
        unit_samples=4388,
        total_samples=4388,
        extra={
            "score_units": {"score": "percent"},
            "response_counts": {
                "issued": 4388,
                "scored": 100,
                "empty": 0,
                "missing": 4288,
            },
        },
    )
    pareto = _pareto(tmp_path, _document(entry), model=model)

    misses = pareto.accuracy_gate_misses()
    assert any("response_counts.scored" in miss for miss in misses)
    assert pareto.entryless_accuracy_points() == (16,)


@pytest.mark.parametrize(
    "counts",
    [
        None,
        [],
        {"issued": 100},
        {"issued": 100, "scored": 99, "empty": 0, "missing": 1},
        {"issued": 101, "scored": 90, "empty": 5, "missing": 4},
        {"issued": 100, "scored": 90, "empty": 0, "missing": 0},
    ],
    ids=[
        "null-block",
        "wrong-type",
        "missing-scored",
        "missing-output",
        "not-conserved",
        "partial-without-missing-count",
    ],
)
def test_present_response_counts_require_complete_scoring(tmp_path, counts):
    pareto = _pareto(
        tmp_path,
        _document(_entry(extra={"response_counts": counts})),
    )

    misses = pareto.accuracy_gate_misses()
    assert any("response_counts" in miss for miss in misses)
    assert not any("outside" in miss for miss in misses)


@pytest.mark.parametrize(
    "counts",
    [
        {"issued": 100, "scored": 100, "empty": 0, "missing": 0},
        {"scored": 100},
    ],
    ids=["full-counts", "legacy-scored-only"],
)
def test_complete_response_accounting_is_accepted(tmp_path, counts):
    pareto = _pareto(
        tmp_path,
        _document(_entry(extra={"response_counts": counts})),
    )

    assert pareto.accuracy_gate_misses() == ()


def test_catalog_weights_prevent_the_low_gpqa_weight_bypass(tmp_path):
    entries = _declared_entries()
    for entry, score in zip(entries, (0.90, 0.40, 0.88), strict=True):
        entry["score"] = score
        entry["score_units"] = {"score": "fraction"}
    # With the artifact unit weight omitted, only the catalog supplies weights.
    del entries[1]["unit_samples"]
    pareto = _pareto(
        tmp_path,
        _document(*entries),
        model=_declared_model(),
    )

    assert pareto.accuracy_gate_misses() == (
        "c16: exact_match 80.6391 outside >= 82.2987",
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {"num_samples": 1, "unit_samples": 100},
        {"num_repeats": 1, "n_repeats": 8, "num_samples": 100},
    ],
)
def test_present_count_aliases_must_not_disagree(tmp_path, metadata):
    document = (
        _document(_entry(extra=metadata))
        if "n_repeats" not in metadata
        else {"dataset": {"exact_match": 0.9, **metadata}}
    )
    pareto = _pareto(tmp_path, document)

    assert any("conflicting counts" in miss for miss in pareto.accuracy_gate_misses())


def test_only_one_entry_is_allowed_for_an_undeclared_aggregate(tmp_path):
    model = {
        "accuracy_targets": {"exact_match": {"lower": 50.0, "unit": "percent"}},
        "accuracy_datasets": {},
        "min_queries": 1,
    }
    pareto = _pareto(
        tmp_path,
        _document(
            _entry("first", extra={"score_units": {"score": "fraction"}}),
            _entry("second", extra={"score_units": {"score": "fraction"}}),
        ),
        model=model,
    )

    assert pareto.accuracy_gate_misses() == (
        "c16: aggregate accuracy gate requires exactly one entry when "
        "accuracy_datasets is empty",
    )
