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

"""Accuracy metrics normalize per dataset before weighted aggregation."""

import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from inference_endpoint.config.schema import ScorerMethod
from inference_endpoint.core.score_units import SCORER_SCORE_UNITS, ScoreUnit
from inference_endpoint.validation.accuracy import (
    _accuracy_bounds,
    _declared_accuracy_key,
    _weighted_mean,
    load_accuracy_document_entries,
)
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
    score: Any = 0.9,
    *,
    weight: int = 100,
    units: Any = OMITTED,
    dataset_type: Any = "accuracy",
) -> dict[str, Any]:
    """Build one complete producer-shaped accuracy entry."""
    entry: dict[str, Any] = {
        "dataset_name": name,
        "dataset_type": dataset_type,
        "complete": True,
        "score": score,
        "unit_samples": weight,
        "total_samples": weight,
    }
    if units is not OMITTED:
        entry["score_units"] = units
    return entry


def _document(*entries: Mapping[str, Any]) -> dict[str, Any]:
    return {"accuracy_scores": [dict(entry) for entry in entries]}


def _dataset(
    name: str, eval_method: str, *, dataset_type: str = "accuracy"
) -> dict[str, Any]:
    """Build the persisted `config.yaml` shape for one scored dataset."""
    return {
        "name": name,
        "type": dataset_type,
        "accuracy_config": {"eval_method": eval_method},
    }


def _pareto(
    root: Path,
    document: Mapping[str, Any],
    *,
    model: Mapping[str, Any] | None = None,
    client_config: Mapping[str, Any] | None = None,
) -> Pareto:
    """Write real run artifacts and walk the resulting one-point upload."""
    run = Run(
        concurrency=16,
        config_extra={"model_name": MODEL, "region": "low_latency"},
    )
    upload = root / "upload"
    run_dir = upload / "results" / SYSTEM[0] / SYSTEM[1] / run.name()
    write_run(run_dir, run)
    (run_dir / "accuracy_results.json").write_text(
        json.dumps(document), encoding="utf-8"
    )
    if client_config is not None:
        (run_dir / "config.yaml").write_text(
            json.dumps(client_config), encoding="utf-8"
        )
    declared_model = DEFAULT_MODEL if model is None else dict(model)
    catalog = Catalog(models={MODEL: declared_model}, datasets={})
    return write_upload(upload, {SYSTEM: [run]}, ruleset=catalog).paretos[0]


def test_every_configured_scorer_declares_native_metric_units():
    assert set(SCORER_SCORE_UNITS) == {method.value for method in ScorerMethod}
    for declarations in SCORER_SCORE_UNITS.values():
        assert declarations
        assert all(isinstance(unit, ScoreUnit) for unit in declarations.values())


def test_public_unit_values_are_stable_and_declarations_are_immutable():
    assert [unit.value for unit in ScoreUnit] == ["fraction", "percent", "raw"]
    mutable_units = cast(Any, SCORER_SCORE_UNITS)
    with pytest.raises(TypeError):
        mutable_units["pass_at_1"] = {"score": ScoreUnit.RAW}
    with pytest.raises(TypeError):
        cast(Any, SCORER_SCORE_UNITS["pass_at_1"])["score"] = ScoreUnit.RAW


def test_mixed_units_weighted_toward_fraction_pass(tmp_path):
    entries = [
        _entry("fraction", 0.9, weight=9, units={"score": "fraction"}),
        _entry("percent", 80.0, weight=1, units={"score": "percent"}),
    ]
    model = {
        "accuracy_targets": {"exact_match": {"lower": 85.0, "unit": "percent"}},
        "accuracy_datasets": {
            "fraction": {"unit_samples": 9},
            "percent": {"unit_samples": 1},
        },
    }

    pareto = _pareto(tmp_path, _document(*entries), model=model)

    assert pareto.accuracy_gate_misses() == ()


def test_mixed_units_weighted_toward_percent_fail_at_actual_mean(tmp_path):
    entries = [
        _entry("fraction", 0.9, weight=1, units={"score": "fraction"}),
        _entry("percent", 70.0, weight=9, units={"score": "percent"}),
    ]
    model = {
        "accuracy_targets": {"exact_match": {"lower": 85.0, "unit": "percent"}},
        "accuracy_datasets": {
            "fraction": {"unit_samples": 1},
            "percent": {"unit_samples": 9},
        },
    }

    pareto = _pareto(tmp_path, _document(*entries), model=model)

    assert pareto.accuracy_gate_misses() == (
        "c16: exact_match 72.0000 outside >= 85.0000",
    )


@pytest.mark.parametrize(
    ("score", "unit"),
    [(0.29, "fraction"), (29.0, "percent")],
    ids=["fraction", "percent"],
)
def test_equivalent_fraction_and_percent_pass_at_shared_floor(tmp_path, score, unit):
    model = {
        "accuracy_targets": {
            "exact_match": {"lower": 29.0, "unit": "percent"},
        },
        "min_queries": 1,
    }
    entry = _entry(score=score, weight=1, units={"score": unit})

    pareto = _pareto(tmp_path, _document(entry), model=model)

    assert pareto.accuracy_gate_misses() == ()


def test_declared_dataset_counts_supersede_cumulative_min_queries(tmp_path):
    model = {
        "accuracy_targets": {"exact_match": {"lower": 50.0, "unit": "percent"}},
        "min_queries": 100000,
        "accuracy_datasets": {"dataset": {"unit_samples": 1}},
    }
    entry = _entry(weight=1, units={"score": "fraction"})

    pareto = _pareto(tmp_path, _document(entry), model=model)

    assert pareto.accuracy_gate_misses() == ()


@pytest.mark.parametrize(
    ("eval_method", "score", "lower", "expected"),
    [
        ("pass_at_1", 1.0, 50.0, ()),
        (
            "legacy_mlperf_deepseek_r1",
            1.0,
            50.0,
            ("c16: exact_match 1.0000 outside >= 50.0000",),
        ),
        (
            "legacy_mlperf_deepseek_r1",
            0.009,
            0.01,
            ("c16: exact_match 0.0090 outside >= 0.0100",),
        ),
    ],
    ids=["fraction-one", "percent-one", "small-percent"],
)
def test_native_scalar_units_do_not_depend_on_magnitude(
    tmp_path, eval_method, score, lower, expected
):
    model = {
        "accuracy_targets": {"exact_match": {"lower": lower, "unit": "percent"}},
        "min_queries": 1,
    }
    config = {"datasets": [_dataset("dataset", eval_method)]}

    pareto = _pareto(
        tmp_path,
        _document(_entry(score=score)),
        model=model,
        client_config=config,
    )

    assert pareto.accuracy_gate_misses() == expected


def test_rouge_preserves_percent_and_raw_count_metrics(tmp_path):
    score = {
        "rouge1": 50.0,
        "rouge2": 20.0,
        "rougeL": 30.0,
        "rougeLsum": 40.0,
        "gen_len": 100,
        "gen_num": 2,
    }
    model = {
        "accuracy_targets": {
            "rouge1": {"lower": 50.0, "unit": "percent"},
            "rouge2": {"lower": 20.0, "unit": "percent"},
            "rougel": {"lower": 30.0, "unit": "percent"},
            "rougelsum": {"lower": 40.0, "unit": "percent"},
            "gen_len": {"band": [90.0, 110.0], "unit": "raw"},
            "gen_num": {"band": [1.5, 2.5], "unit": "raw"},
        },
        "min_queries": 1,
    }
    config = {"datasets": [_dataset("dataset", "rouge")]}

    pareto = _pareto(
        tmp_path,
        _document(_entry(score=score, weight=1)),
        model=model,
        client_config=config,
    )

    assert pareto.accuracy_gate_misses() == ()


def test_raw_count_never_acquires_percentage_conversion(tmp_path):
    model = {
        "accuracy_targets": {
            "rouge1": {"lower": 40.0, "unit": "percent"},
            "gen_len": {"lower": 50.0, "unit": "raw"},
        },
        "min_queries": 1,
    }
    config = {"datasets": [_dataset("dataset", "rouge")]}

    native = _pareto(
        tmp_path / "native",
        _document(_entry(score={"rouge1": 50.0, "gen_len": 1.0}, weight=1)),
        model=model,
        client_config=config,
    )
    explicit = _pareto(
        tmp_path / "explicit",
        _document(
            _entry(
                score={"rouge1": 50.0, "gen_len": 1.0},
                weight=1,
                units={"rouge1": "percent", "gen_len": "raw"},
            )
        ),
        model=model,
    )

    expected = ("c16: gen_len 1.0000 outside >= 50.0000",)
    assert native.accuracy_gate_misses() == expected
    assert explicit.accuracy_gate_misses() == expected


def test_explicit_raw_metric_missing_unit_fails_only_that_metric(tmp_path):
    model = {
        "accuracy_targets": {
            "rouge1": {"lower": 40.0, "unit": "percent"},
            "gen_len": {"lower": 50.0, "unit": "raw"},
        },
        "min_queries": 1,
    }
    entry = _entry(
        score={"rouge1": 50.0, "gen_len": 100.0},
        weight=1,
        units={"rouge1": "percent"},
    )

    misses = _pareto(tmp_path, _document(entry), model=model).accuracy_gate_misses()

    assert misses == ("c16: dataset.gen_len no declared accuracy score unit",)


@pytest.mark.parametrize(
    "document",
    [
        {
            "dataset": {
                "complete": True,
                "dataset_type": "accuracy",
                "exact_match": 0.9,
                "score_units": {"exact_match": "fraction"},
                "num_samples": 100,
            }
        },
        {
            "accuracy_scores": {
                "dataset": _entry(units={"score": "fraction"}, weight=100)
            }
        },
        _document(_entry(units={"score": "fraction"}, weight=100)),
    ],
    ids=["canonical", "accuracy-scores-mapping", "accuracy-scores-sequence"],
)
def test_explicit_units_support_every_accuracy_document_layout(tmp_path, document):
    assert _pareto(tmp_path, document).accuracy_gate_misses() == ()


def test_outer_complete_false_suppresses_all_score_and_unit_evidence(tmp_path):
    document = _document(_entry(units={"score": "fraction"}))
    valid = _pareto(tmp_path / "valid", document)
    incomplete = _pareto(tmp_path / "incomplete", {**document, "complete": False})

    assert valid.accuracy_gate_misses() == ()
    assert load_accuracy_document_entries(incomplete.points[0]) == ()
    assert incomplete.accuracy_gate_misses() == ()
    assert incomplete.entryless_accuracy_points() == (16,)


@pytest.mark.parametrize(
    ("units", "eval_method", "expected", "dataset_level"),
    [
        (OMITTED, None, "no declared accuracy score unit", False),
        ("fraction", None, "malformed accuracy score_units declaration", True),
        ({"score": "ratio"}, None, "unsupported accuracy score unit 'ratio'", True),
        (OMITTED, "unknown_scorer", "unsupported native accuracy scorer", True),
        (
            {"score": "fraction", "SCORE": "percent"},
            None,
            "conflicting accuracy score unit declarations",
            True,
        ),
        (
            {"score": "fraction"},
            "legacy_mlperf_deepseek_r1",
            "conflicting accuracy score unit declarations",
            False,
        ),
    ],
    ids=[
        "missing",
        "malformed",
        "unknown",
        "unsupported-native",
        "case-conflict",
        "conflicting",
    ],
)
def test_missing_unknown_and_conflicting_provenance_fail_closed(
    tmp_path, units, eval_method, expected, dataset_level
):
    config = (
        None
        if eval_method is None
        else {"datasets": [_dataset("dataset", eval_method)]}
    )

    misses = _pareto(
        tmp_path,
        _document(_entry(units=units)),
        client_config=config,
    ).accuracy_gate_misses()

    assert len(misses) == 1
    subject = "dataset" if dataset_level else "dataset.exact_match"
    assert misses[0].startswith(f"c16: {subject} ")
    assert expected in misses[0]
    assert "outside" not in misses[0]


def test_duplicate_dataset_config_cannot_choose_a_unit(tmp_path):
    config = {
        "datasets": [
            _dataset("dataset", "pass_at_1"),
            _dataset("dataset", "string_match"),
        ]
    }

    misses = _pareto(
        tmp_path, _document(_entry()), client_config=config
    ).accuracy_gate_misses()

    assert misses == ("c16: dataset conflicting native accuracy scorer declarations",)


def test_matching_dataset_without_eval_method_has_no_native_unit(tmp_path):
    config = {"datasets": [{"name": "dataset", "type": "accuracy"}]}

    misses = _pareto(
        tmp_path, _document(_entry()), client_config=config
    ).accuracy_gate_misses()

    assert misses == ("c16: dataset missing native accuracy scorer declaration",)


def test_catalog_binds_shared_metrics_to_their_declared_unit_family(tmp_path):
    model = {
        "accuracy_targets": {"shared": {"lower": 0.0, "unit": "raw"}},
        "accuracy_datasets": {
            "raw": {"unit_samples": 1},
            "fraction": {"unit_samples": 1},
        },
    }
    entries = [
        _entry("raw", {"shared": 1.0}, weight=1, units={"shared": "raw"}),
        _entry(
            "fraction",
            {"shared": 0.9},
            weight=1,
            units={"shared": "fraction"},
        ),
    ]

    misses = _pareto(tmp_path, _document(*entries), model=model).accuracy_gate_misses()

    assert misses == (
        "c16: fraction.shared fraction score unit conflicts with catalog raw bounds",
    )


def test_dataset_name_and_variant_suffix_select_native_scorer(tmp_path):
    config = {
        "datasets": [
            _dataset("other", "legacy_mlperf_deepseek_r1"),
            _dataset("dataset", "pass_at_1"),
        ]
    }
    named = _entry("dataset::submitter", 0.9)
    document = {"accuracy_scores": {"writer-key": named}}

    pareto = _pareto(tmp_path, document, client_config=config)

    assert pareto.accuracy_gate_misses() == ()


def test_exact_dataset_config_beats_base_prefix_config(tmp_path):
    config = {
        "datasets": [
            _dataset("dataset", "legacy_mlperf_deepseek_r1"),
            _dataset("dataset::gptoss", "pass_at_1"),
        ]
    }
    entry = _entry("dataset::gptoss", 0.9)

    pareto = _pareto(tmp_path, _document(entry), client_config=config)

    assert pareto.accuracy_gate_misses() == ()


def _target_model(
    metric: str, target: Mapping[str, Any], *, per_set: bool = False
) -> dict[str, Any]:
    """Put one target in the model or its declared dataset."""
    target_with_unit = {"unit": "percent", **target}
    if per_set:
        return {
            "accuracy_targets": {},
            "accuracy_datasets": {
                "dataset": {
                    "unit_samples": 1,
                    "targets": {metric: target_with_unit},
                },
            },
        }
    return {
        "accuracy_targets": {metric: target_with_unit},
        "min_queries": 1,
    }


@pytest.mark.parametrize("per_set", [False, True], ids=["cumulative", "per-set"])
@pytest.mark.parametrize(
    ("unit", "score", "lower", "domain_upper"),
    [
        ("fraction", 1.01, 0.0, 1),
        ("fraction", -0.01, 0.0, 1),
        ("percent", 100.01, 0.0, 100),
        ("percent", -0.01, 0.0, 100),
    ],
)
def test_score_values_must_stay_in_their_declared_unit_domain(
    tmp_path, per_set, unit, score, lower, domain_upper
):
    model = _target_model("exact_match", {"lower": lower}, per_set=per_set)
    entry = _entry(score=score, weight=1, units={"score": unit})

    misses = _pareto(tmp_path, _document(entry), model=model).accuracy_gate_misses()

    assert misses == (
        f"c16: dataset.exact_match {unit} accuracy score {score} "
        f"outside [0, {domain_upper}]",
    )


@pytest.mark.parametrize("per_set", [False, True], ids=["cumulative", "per-set"])
@pytest.mark.parametrize("score", [-1000.0, 1000.0])
def test_raw_scores_retain_their_unbounded_domain(tmp_path, per_set, score):
    model = _target_model("gen_len", {"lower": -2000.0, "unit": "raw"}, per_set=per_set)
    entry = _entry(
        score={"gen_len": score},
        weight=1,
        units={"gen_len": "raw"},
    )

    pareto = _pareto(tmp_path, _document(entry), model=model)

    assert pareto.accuracy_gate_misses() == ()


def test_declared_set_below_its_floor_cannot_hide_in_a_passing_mean(tmp_path):
    model = {
        "accuracy_targets": {"exact_match": {"lower": 85.0, "unit": "percent"}},
        "accuracy_datasets": {
            "low": {
                "unit_samples": 1,
                "targets": {"exact_match": {"lower": 85.0, "unit": "percent"}},
            },
            "high": {"unit_samples": 9},
        },
    }
    entries = [
        _entry("low", 0.8, weight=1, units={"score": "fraction"}),
        _entry("high", 1.0, weight=9, units={"score": "fraction"}),
    ]

    misses = _pareto(tmp_path, _document(*entries), model=model).accuracy_gate_misses()

    assert misses == ("c16: low.exact_match 80.0000 outside >= 85.0000",)


def test_exact_declared_dataset_controls_targets_and_sample_minimum(tmp_path):
    model = {
        "accuracy_targets": {},
        "accuracy_datasets": {
            "aime25": {
                "unit_samples": 20,
                "targets": {"exact_match": {"lower": 95.0, "unit": "percent"}},
            },
            "aime25::hard": {
                "unit_samples": 2,
                "targets": {"exact_match": {"lower": 85.0, "unit": "percent"}},
            },
        },
    }
    entry = _entry(
        "aime25::hard",
        score=90.0,
        weight=2,
        units={"score": "percent"},
    )

    misses = _pareto(tmp_path, _document(entry), model=model).accuracy_gate_misses()

    assert misses == ("c16: no accuracy entry for declared set(s) aime25",)


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.8, ("c16: dataset.exact_match 80.0000 outside >= 85.0000",)),
        (0.9, ()),
    ],
)
def test_per_set_targets_apply_without_cumulative_targets(tmp_path, score, expected):
    model = _target_model("exact_match", {"lower": 85.0}, per_set=True)
    entry = _entry(score=score, weight=1, units={"score": "fraction"})

    pareto = _pareto(tmp_path, _document(entry), model=model)

    assert pareto.accuracy_gate_misses() == expected


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (
            0.7,
            ("c16: dataset.exact_match 70.0000 outside [80.0000, 90.0000]",),
        ),
        (
            0.91,
            ("c16: dataset.exact_match 91.0000 outside [80.0000, 90.0000]",),
        ),
        (0.8, ()),
        (0.9, ()),
    ],
)
def test_per_set_band_uses_its_final_evaluated_window(tmp_path, score, expected):
    model = _target_model(
        "exact_match",
        {"band": [80.0, 90.0]},
        per_set=True,
    )
    entry = _entry(score=score, weight=1, units={"score": "fraction"})

    pareto = _pareto(tmp_path, _document(entry), model=model)

    assert pareto.accuracy_gate_misses() == expected


def test_per_set_target_requires_its_metric_without_cumulative_targets(tmp_path):
    model = _target_model("exact_match", {"lower": 85.0}, per_set=True)
    entry = _entry(
        score={"other": 0.9},
        weight=1,
        units={"other": "fraction"},
    )

    misses = _pareto(tmp_path, _document(entry), model=model).accuracy_gate_misses()

    assert misses == ("c16: dataset.exact_match has no usable accuracy score",)


def test_case_variant_score_keys_cannot_supply_one_gated_metric(tmp_path):
    entry = _entry(
        score={"ExAcT_MaTcH": 90.0, "exact_match": 80.0},
        weight=1,
        units={"ExAcT_MaTcH": "percent"},
    )
    model = _target_model("exact_match", {"lower": 0.0})

    misses = _pareto(tmp_path, _document(entry), model=model).accuracy_gate_misses()

    assert misses == (
        "c16: dataset.exact_match has multiple case-insensitive accuracy score keys",
    )


def test_weighted_mean_preserves_finite_extreme_values():
    maximum = sys.float_info.max

    result = _weighted_mean([(maximum, 2.0)])

    assert result == maximum
    assert math.isfinite(result)


def test_weighted_mean_handles_equal_extreme_values_with_asymmetric_weights():
    maximum = sys.float_info.max

    result = _weighted_mean([(maximum, 10**16), (maximum, 1)])

    assert result == maximum
    assert math.isfinite(result)


def test_weighted_mean_handles_opposite_signed_extreme_values():
    maximum = sys.float_info.max

    result = _weighted_mean([(maximum, 3.0), (-maximum, 1.0)])

    assert result == maximum / 2.0
    assert math.isfinite(result)


@pytest.mark.parametrize(
    "declaration",
    [
        None,
        True,
        {"lower": 1.0, "factor": None},
        {"lower": 1.0, "factor": True},
        {"lower": 1.0, "factor": float("nan")},
        {"lower": 1.0, "factor": float("inf")},
        {"lower": 1.0, "factor": -0.01},
        {"lower": 1.0, "factor": 1.01},
        {"lower": float("nan")},
        {"lower": float("inf")},
        {"lower": True},
        {"lower": 0.0, "band": [0.0, 1.0]},
        {"factor": 1.0},
        {"band": None},
        {"band": [0.0]},
        {"band": [1.0, 0.0]},
        {"band": [0.0, float("inf")]},
        {"band": [0.0, sys.float_info.max], "factor": 0.0},
        {"band": [-2.0, -1.0], "factor": 0.0},
    ],
    ids=[
        "null-target",
        "non-mapping-target",
        "null-factor",
        "bool-factor",
        "nan-factor",
        "infinite-factor",
        "negative-factor",
        "excess-factor",
        "nan-lower",
        "infinite-lower",
        "bool-lower",
        "lower-band-ambiguity",
        "missing-bound",
        "null-band",
        "short-band",
        "unordered-band",
        "infinite-band",
        "non-finite-scaled-band",
        "unordered-scaled-band",
    ],
)
def test_malformed_metric_targets_raise_with_metric_context(tmp_path, declaration):
    model = {"accuracy_targets": {"exact_match": declaration}}
    pareto = _pareto(
        tmp_path,
        _document(_entry(units={"score": "fraction"})),
        model=model,
    )

    with pytest.raises(ValueError, match=r"accuracy_targets\.exact_match"):
        pareto.accuracy_gate_misses()


@pytest.mark.parametrize("targets", [None, [], "targets"])
def test_malformed_present_target_families_raise(tmp_path, targets):
    pareto = _pareto(
        tmp_path,
        _document(_entry(units={"score": "fraction"})),
        model={"accuracy_targets": targets},
    )

    with pytest.raises(ValueError, match="accuracy_targets must be a mapping"):
        pareto.accuracy_gate_misses()


def test_malformed_per_set_target_names_its_dataset(tmp_path):
    model = _target_model(
        "exact_match",
        {"lower": 1.0, "factor": float("nan")},
        per_set=True,
    )
    pareto = _pareto(
        tmp_path,
        _document(_entry(units={"score": "fraction"})),
        model=model,
    )

    with pytest.raises(
        ValueError,
        match=r"accuracy_datasets\.dataset\.targets\.exact_match",
    ):
        pareto.accuracy_gate_misses()


@pytest.mark.parametrize("targets", [None, [], "targets"])
def test_malformed_per_set_target_families_are_refused(tmp_path, targets):
    model = {
        "accuracy_datasets": {"dataset": {"unit_samples": 100, "targets": targets}}
    }
    pareto = _pareto(tmp_path, _document(), model=model)

    with pytest.raises(
        ValueError,
        match=r"accuracy_datasets\.dataset\.targets must be a mapping",
    ):
        pareto.accuracy_gate_misses()


def test_metric_target_requires_an_explicit_unit(tmp_path):
    model = {
        "accuracy_targets": {"exact_match": {"lower": 0.8}},
        "min_queries": 1,
    }
    pareto = _pareto(tmp_path, _document(_entry()), model=model)

    with pytest.raises(ValueError, match="exact_match.unit is required"):
        pareto.accuracy_gate_misses()


def test_fraction_boundaries_are_inclusive(tmp_path):
    model = _target_model(
        "exact_match",
        {"lower": 0.8, "unit": "fraction"},
        per_set=True,
    )
    pareto = _pareto(
        tmp_path,
        _document(_entry(score=80.0, weight=1, units={"score": "percent"})),
        model=model,
    )

    assert pareto.accuracy_gate_misses() == ()


def test_extra_dataset_cannot_escape_declared_gate_validation(tmp_path):
    model = {
        "accuracy_targets": {"exact_match": {"lower": 85.0, "unit": "percent"}},
        "accuracy_datasets": {"valid": {"unit_samples": 1}},
    }
    pareto = _pareto(
        tmp_path,
        _document(
            _entry("valid", 0.9, weight=1, units={"score": "fraction"}),
            _entry("junk", 1.0, weight=9, units={"score": "fraction"}),
        ),
        model=model,
    )

    assert pareto.accuracy_gate_misses() == (
        "c16: undeclared accuracy entry name(s) junk",
    )


def test_absent_target_families_remain_unenforced(tmp_path):
    model = {"accuracy_datasets": {"dataset": {}}}
    pareto = _pareto(
        tmp_path,
        _document(_entry(units={"score": "fraction"})),
        model=model,
    )

    assert pareto.accuracy_gate_misses() == ()


def test_predefined_deepseek_id_resolves_declared_set_and_native_unit(tmp_path):
    model = {
        "accuracy_targets": {"exact_match": {"lower": 80.0, "unit": "percent"}},
        "accuracy_datasets": {
            "deepseek_r1_accuracy": {
                "unit_samples": 4388,
                "aliases": ["legacy_mlperf_deepseek_r1"],
            },
        },
    }
    config = {
        "datasets": [_dataset("legacy_mlperf_deepseek_r1", "legacy_mlperf_deepseek_r1")]
    }
    pareto = _pareto(
        tmp_path,
        _document(_entry("legacy_mlperf_deepseek_r1", score=81.0, weight=4388)),
        model=model,
        client_config=config,
    )

    assert pareto.accuracy_gate_misses() == ()


def test_untyped_entry_prefers_the_accuracy_dataset_native_scorer(tmp_path):
    config = {
        "datasets": [
            _dataset(
                "dataset",
                "legacy_mlperf_deepseek_r1",
                dataset_type="performance",
            ),
            _dataset("dataset", "pass_at_1"),
        ]
    }
    entry = _entry()
    del entry["dataset_type"]

    pareto = _pareto(tmp_path, _document(entry), client_config=config)

    assert pareto.accuracy_gate_misses() == ()


def test_band_must_not_combine_a_second_tolerance(tmp_path):
    model = _target_model(
        "exact_match",
        {"band": [80.0, 90.0], "factor": 0.9},
        per_set=True,
    )
    pareto = _pareto(tmp_path, _document(_entry()), model=model)

    with pytest.raises(ValueError, match="band is final"):
        pareto.accuracy_gate_misses()


def test_fraction_bound_is_normalized_to_percent_once(tmp_path):
    model = _target_model(
        "exact_match",
        {"lower": 0.8313, "unit": "fraction"},
        per_set=True,
    )
    entry = _entry(score=80.0, weight=1, units={"score": "percent"})

    pareto = _pareto(tmp_path, _document(entry), model=model)

    assert pareto.accuracy_gate_misses() == (
        "c16: dataset.exact_match 80.0000 outside >= 83.1300",
    )


def test_vbench_uses_its_native_percent_representation(tmp_path):
    model = {
        "accuracy_targets": {},
        "accuracy_datasets": {
            "wan22_vbench": {
                "unit_samples": 248,
                "targets": {
                    "vbench_score": {"lower": 70.48, "unit": "percent"},
                },
            },
        },
    }
    config = {"datasets": [_dataset("wan22_vbench", "vbench")]}
    pareto = _pareto(
        tmp_path,
        _document(_entry("wan22_vbench", score=70.48, weight=248)),
        model=model,
        client_config=config,
    )

    assert pareto.accuracy_gate_misses() == ()


def test_packaged_models_pin_dataset_weights_aliases_and_final_bands():
    root = Path(__file__).resolve().parents[3]
    for cohort in ("2026-10-C1", "2026-11-C0", "2026-11-C1", "2026-12-C0"):
        models = yaml.safe_load(
            (
                root
                / "src/inference_endpoint/config/cohorts"
                / cohort
                / "ruleset/models.yaml"
            ).read_text(encoding="utf-8")
        )
        llama = models["llama3_1-8b"]
        assert llama["accuracy_datasets"] == {
            "cnn_dailymail": {"unit_samples": 13368, "num_repeats": 1}
        }
        assert _accuracy_bounds(llama["accuracy_targets"])["gen_len"] == (
            7350879.6,
            8984408.4,
            ScoreUnit.RAW,
        )
        deepseek_sets = models["deepseek-r1"]["accuracy_datasets"]
        assert (
            _declared_accuracy_key("legacy_mlperf_deepseek_r1", deepseek_sets)
            == "deepseek_r1_accuracy"
        )
        gpt = models["gpt-oss-120b"]["accuracy_targets"]
        assert _accuracy_bounds(gpt)["exact_match"][0] == pytest.approx(82.2987)
