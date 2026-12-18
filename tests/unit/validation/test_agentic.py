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

"""Agentic target functions tested through real temporary run artifacts."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, cast

import inference_endpoint
import pytest
from inference_endpoint.validation.accuracy import (
    accuracy_band_carriers,
    load_accuracy_document_entries,
)
from inference_endpoint.validation.agentic import (
    agentic_inline_accuracy_misses,
    agentic_osl_band_misses,
    agentic_swebench_accuracy_misses,
)
from inference_endpoint.validation.catalog import Catalog
from inference_endpoint.validation.check import Check, Cohort
from inference_endpoint.validation.pareto import Pareto
from inference_endpoint.validation.regions import MANDATORY_REGIONS, RegionKind
from inference_endpoint.validation.runner import Finding
from inference_endpoint.validation.submission import Submission
from submission_helpers import Run, write_run, write_upload

pytestmark = pytest.mark.unit

COHORT = Path(inference_endpoint.__file__).parent / "config" / "cohorts" / "2026-10-C1"
SHIPPED_CATALOG = Catalog.from_directory(COHORT / "ruleset")
MANDATORY_CONCURRENCIES = (8, 16, 64, 2048)
CHOICE_CONCURRENCY = 2049
SECOND_HIGH_CONCURRENCY = 1200
C_MAX = 2048
_DEFAULT = object()
_DERIVATIONS = {
    "inline": agentic_inline_accuracy_misses,
    "swebench": agentic_swebench_accuracy_misses,
    "osl": agentic_osl_band_misses,
}

_AGENTIC_CHECK_IDS = {
    "inline": "pareto_agentic_inline_accuracy",
    "swebench": "pareto_agentic_swebench_accuracy",
    "osl": "pareto_agentic_osl_band",
}


@dataclass(frozen=True)
class EvidenceCase:
    """Published raw evidence values for one exact shipped model."""

    model: str
    inline_pass: float
    inline_fail: float
    swe_pass: tuple[float, float, float, float]
    swe_fail: tuple[float, float, float, float]
    swe_mean_fail: float
    osl_pass: float
    osl_low: float
    osl_high: float


CASES = (
    EvidenceCase(
        "kimi-k3",
        0.5832,
        0.5831,
        (0.90, 0.96, 0.96, 0.96),
        (0.96, 0.90, 0.90, 0.90),
        91.5,
        472,
        424,
        521,
    ),
    EvidenceCase(
        "qwen3_6-35b-a3b",
        0.5586,
        0.5585,
        (0.60, 0.72, 0.72, 0.72),
        (0.70, 0.68, 0.68, 0.68),
        68.5,
        383,
        343,
        423,
    ),
    EvidenceCase(
        "deepseek-v4_1-flash",
        0.5236,
        0.5235,
        (0.92, 0.98, 0.98, 0.98),
        (0.99, 0.95, 0.95, 0.95),
        96.0,
        882,
        792,
        971,
    ),
)


def _model_name(pareto: Pareto) -> str | None:
    """Return the first declared model name, as the public wrappers supply it."""
    return next(
        (point.model_name for point in pareto.points if point.model_name is not None),
        None,
    )


def _misses(pareto: Pareto, family: str) -> tuple[str, ...]:
    """Call a public function with the exact catalog and model carried by the pareto."""
    return _DERIVATIONS[family](pareto, pareto._catalog(), _model_name(pareto))


def _full_run_osl(average: Any) -> dict[str, Any]:
    """Build the full-run block written by the benchmark."""
    return {
        "output_sequence_lengths": {"avg": average},
        "n_turns_counted": 4,
        "n_empty": 0,
        "n_errors": 0,
        "n_undecodable": 0,
        "n_missing": 0,
        "partial": False,
    }


def _inline_entry(score: Any, *, legacy: bool = False) -> dict[str, Any]:
    """Build one typed inline entry or its untyped legacy alias."""
    entry = {
        "dataset_name": "agentic_combined" if legacy else "performance",
        "extractor": None,
        "ground_truth_column": None,
        "score": score,
        "unit_samples": 4,
        "num_repeats": 1,
        "total_samples": 4,
        "duration_s": 0.0,
        "complete": True,
    }
    if not legacy:
        entry["dataset_type"] = "performance"
    return entry


def _swe_entry(
    score: Any,
    *,
    legacy: bool = False,
    repeats: int = 1,
    name: str = "swe_bench",
) -> dict[str, Any]:
    """Build one scalar SWE-bench validation entry."""
    entry = {
        "dataset_name": name,
        "extractor": None,
        "ground_truth_column": None,
        "score": score,
        "unit_samples": 200,
        "num_repeats": repeats,
        "total_samples": 200 * repeats,
        "duration_s": 0.0,
        "complete": True,
    }
    if not legacy:
        entry["dataset_type"] = "accuracy"
    return entry


def _accuracy_document(
    entries: Sequence[Mapping[str, Any]],
    form: Literal["sequence", "mapping", "top_level"] = "sequence",
) -> dict[str, Any]:
    """Serialize entries in each supported accuracy-document layout."""
    copied = [deepcopy(dict(entry)) for entry in entries]
    if form == "sequence":
        return {"accuracy_scores": copied}
    keyed = {
        entry["dataset_name"]: {
            key: value for key, value in entry.items() if key != "dataset_name"
        }
        for entry in copied
    }
    return {"accuracy_scores": keyed} if form == "mapping" else keyed


def _point_value(value: Any, concurrency: int, default: Any) -> Any:
    """Resolve one scalar default, whole-curve override, or per-point override."""
    if value is _DEFAULT:
        return default
    if isinstance(value, Mapping):
        return value.get(concurrency, default)
    return value


def _targets(model: str) -> dict[str, Any]:
    """Return the exact shipped model's agentic target mapping."""
    return SHIPPED_CATALOG.models[model]["agentic_targets"]


def _catalog_with_targets(model: str, targets: Any) -> Catalog:
    """Copy the shipped catalog and replace one model's target block."""
    models = deepcopy(SHIPPED_CATALOG.models)
    models[model]["agentic_targets"] = targets
    return Catalog(models=models, datasets=deepcopy(SHIPPED_CATALOG.datasets))


def _catalog_with_family(model: str, family: str, declaration: Any) -> Catalog:
    """Replace only one declared target family."""
    targets = deepcopy(_targets(model))
    targets[family] = declaration
    return _catalog_with_targets(model, targets)


def _write_agentic_submission(
    tmp_path: Path,
    case: EvidenceCase,
    *,
    inline_scores: Any = _DEFAULT,
    swe_scores: Any = _DEFAULT,
    osl_averages: Any = _DEFAULT,
    document_form: Literal["sequence", "mapping", "top_level"] = "sequence",
    legacy: bool = False,
    extra_concurrencies: Sequence[int] = (),
    extra_validation_concurrencies: Sequence[int] = (),
    document_overrides: Mapping[int, Any] | None = None,
    full_run_overrides: Mapping[int, Mapping[str, Any]] | None = None,
    summary_overrides: Mapping[int, Mapping[str, Any]] | None = None,
    catalog: Catalog | None = None,
    declared_model: str | None = None,
    write_client_config: bool = True,
    num_instances: Any = 200,
) -> Submission:
    """Write four role carriers and an inline-only choice point."""
    root = tmp_path / "upload"
    model = declared_model or case.model
    regional_scores = case.swe_pass if swe_scores is _DEFAULT else tuple(swe_scores)
    swe_by_concurrency = dict(
        zip(MANDATORY_CONCURRENCIES, regional_scores, strict=True)
    )
    swe_by_concurrency.update(dict.fromkeys(extra_validation_concurrencies, 1.0))
    concurrencies = (*MANDATORY_CONCURRENCIES, CHOICE_CONCURRENCY, *extra_concurrencies)
    documents = document_overrides or {}
    run_overrides = full_run_overrides or {}
    summaries = summary_overrides or {}
    runs: list[Run] = []
    for concurrency in concurrencies:
        inline_score = _point_value(inline_scores, concurrency, case.inline_pass)
        entries = [_inline_entry(inline_score, legacy=legacy)]
        if concurrency in swe_by_concurrency:
            entries.append(
                _swe_entry(
                    swe_by_concurrency[concurrency],
                    legacy=legacy,
                    repeats=4 if concurrency == MANDATORY_CONCURRENCIES[0] else 1,
                )
            )
        average = _point_value(osl_averages, concurrency, case.osl_pass)
        full_run = _full_run_osl(average)
        full_run.update(deepcopy(run_overrides.get(concurrency, {})))
        summary = {
            "complete": True,
            "output_sequence_lengths": {"avg": 999999.0},
            "output_sequence_lengths_full_run": full_run,
        }
        summary.update(deepcopy(summaries.get(concurrency, {})))
        run = Run(
            concurrency=concurrency,
            max_supported_concurrency=C_MAX,
            config_extra={"model_name": model},
            summary_extra=summary,
        )
        run_dir = root / "results" / "sys" / model / run.name()
        write_run(run_dir, run)
        if write_client_config:
            client_config = {
                "datasets": [
                    {"name": "agentic_combined", "type": "performance"},
                    {
                        "name": "swe_bench",
                        "type": "accuracy",
                        "accuracy_config": {
                            "eval_method": "swe_bench_scorer",
                            "extras": {
                                "num_instances": _point_value(
                                    num_instances, concurrency, 200
                                )
                            },
                        },
                    },
                ]
            }
            (run_dir / "config.yaml").write_text(
                json.dumps(client_config), encoding="utf-8"
            )
        document = documents.get(
            concurrency, _accuracy_document(entries, document_form)
        )
        if document is not None:
            (run_dir / "accuracy_results.json").write_text(
                json.dumps(document), encoding="utf-8"
            )
        runs.append(run)
    return write_upload(
        root,
        {("sys", model): runs},
        ruleset=catalog or SHIPPED_CATALOG,
    )


def _pareto(tmp_path: Path, case: EvidenceCase, **kwargs: Any) -> Pareto:
    """Load the single real Pareto produced by the fixture."""
    submission = _write_agentic_submission(tmp_path, case, **kwargs)
    assert submission.refused == ()
    assert len(submission.paretos) == 1
    return submission.paretos[0]


def _agentic_findings(submission: Submission) -> tuple[Finding, ...]:
    """Collect three agentic derivation checks against real temporary artifacts."""
    cohort = Cohort.from_directory(COHORT)
    checks = tuple(
        Check.model_validate(
            {
                "id": check_id,
                "description": f"Agentic {family} evidence meets its target.",
                "rule": "Endpoints Policy §4.3, Accuracy Metric.",
                "fix": "Supply usable accuracy evidence that meets the declared target.",
                "severity": "fail",
                "scope": "pareto",
                "when": [{"left": "derived.agentic", "op": "eq", "right": True}],
                "assert": [
                    {
                        "over": f"derived.{_DERIVATIONS[family].__name__}",
                        "aggregate": "count",
                        "op": "eq",
                        "value": 0,
                    }
                ],
            }
        )
        for family, check_id in _AGENTIC_CHECK_IDS.items()
    )
    return Finding.collect(Cohort(checks, refs=cohort.refs), submission).findings


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.model)
def test_shipped_model_passes_all_scalar_targets_with_four_role_observations(
    tmp_path: Path, case: EvidenceCase
) -> None:
    """Exact inline floors, a four-role mean, and full-run OSL pass."""
    pareto = _pareto(tmp_path, case)

    assert _misses(pareto, "inline") == ()
    assert _misses(pareto, "swebench") == ()
    assert _misses(pareto, "osl") == ()
    carriers = accuracy_band_carriers(pareto)
    assert [carriers[kind][0].concurrency for kind in MANDATORY_REGIONS] == list(
        MANDATORY_CONCURRENCIES
    )
    choice = next(p for p in pareto.points if p.concurrency == CHOICE_CONCURRENCY)
    assert all(choice not in points for points in carriers.values())
    first = next(p for p in pareto.points if p.concurrency == 8)
    first_swe = next(
        entry
        for name, entry, _canonical in load_accuracy_document_entries(first)
        if name == "swe_bench"
    )
    assert first_swe["num_repeats"] == 4


def test_agentic_dispatch_passes_with_each_models_own_thresholds(
    tmp_path: Path,
) -> None:
    """Two exact models dispatch through all three derivation checks independently."""
    submission: Submission | None = None
    for case in CASES[:2]:
        submission = _write_agentic_submission(tmp_path, case)
    assert submission is not None

    outcomes = {
        (finding.node_directory.name, finding.check_id): finding.verdict.ok
        for finding in _agentic_findings(submission)
    }
    assert outcomes == {
        (case.model, check_id): True
        for case in CASES[:2]
        for check_id in _AGENTIC_CHECK_IDS.values()
    }


def test_agentic_dispatch_failures_match_each_models_own_thresholds(
    tmp_path: Path,
) -> None:
    """Below-floor evidence fails all three checks without borrowing another model."""
    submission: Submission | None = None
    for case in CASES[:2]:
        submission = _write_agentic_submission(
            tmp_path,
            case,
            inline_scores=case.inline_fail,
            swe_scores=case.swe_fail,
            osl_averages=case.osl_low,
        )
    assert submission is not None

    outcomes = {
        (finding.node_directory.name, finding.check_id): finding.verdict.ok
        for finding in _agentic_findings(submission)
    }
    assert outcomes == {
        (case.model, check_id): False
        for case in CASES[:2]
        for check_id in _AGENTIC_CHECK_IDS.values()
    }


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.model)
def test_inline_floor_is_enforced_per_point(tmp_path: Path, case: EvidenceCase) -> None:
    """A small raw-fraction shortfall fails only its own point."""
    pareto = _pareto(tmp_path, case, inline_scores={8: case.inline_fail})

    misses = _misses(pareto, "inline")
    assert len(misses) == 1
    assert misses[0].startswith("c8:")
    assert f"{100 * case.inline_fail:.4f}%" in misses[0]


def test_inline_gate_applies_to_an_additional_inline_only_point(tmp_path: Path) -> None:
    """Choice points require inline evidence without becoming a fifth role."""
    case = CASES[0]
    pareto = _pareto(
        tmp_path, case, inline_scores={CHOICE_CONCURRENCY: case.inline_fail}
    )

    misses = _misses(pareto, "inline")
    assert len(misses) == 1
    assert misses[0].startswith(f"c{CHOICE_CONCURRENCY}:")
    assert _misses(pareto, "swebench") == ()


def test_inline_only_choice_point_produces_no_validation_placement_evidence(
    tmp_path: Path,
) -> None:
    """A nonempty inline-only choice document is neither entryless nor excessive."""
    pareto = _pareto(tmp_path, CASES[0])

    assert pareto.entryless_accuracy_points() == ()
    assert pareto.excess_accuracy_results() == ()


def test_swebench_instance_count_must_be_200(tmp_path: Path) -> None:
    """A wrong count rejects only the affected mandatory point."""
    pareto = _pareto(tmp_path, CASES[0], num_instances={8: 100})

    misses = _misses(pareto, "swebench")

    assert len(misses) == 1
    assert misses[0].startswith("c8 (low_latency): ")
    assert "accuracy_config.extras.num_instances must equal 200" in misses[0]


def test_swebench_accepts_numeric_string_instance_count(tmp_path: Path) -> None:
    """The guard resolves counts with the scorer's public parser."""
    pareto = _pareto(tmp_path, CASES[0], num_instances="200")

    assert _misses(pareto, "swebench") == ()


def test_swebench_requires_client_config(tmp_path: Path) -> None:
    """A missing client config cannot prove the required evaluation coverage."""
    pareto = _pareto(tmp_path, CASES[0], write_client_config=False)

    misses = _misses(pareto, "swebench")

    assert len(misses) == len(MANDATORY_CONCURRENCIES)
    assert all("must be set to 200 in config.yaml" in miss for miss in misses)


@pytest.mark.parametrize(
    "raw",
    [58.9, 0.009, -0.001, 1.001, None, True, float("nan"), float("inf"), "bogus"],
)
def test_inline_rejects_unusable_or_percent_scaled_raw_evidence(
    tmp_path: Path, raw: Any
) -> None:
    """Raw score magnitude never selects a unit."""
    pareto = _pareto(tmp_path, CASES[0], inline_scores={8: raw})

    misses = _misses(pareto, "inline")
    assert len(misses) == 1
    assert misses[0].startswith("c8:")
    if raw == 0.009:
        assert "0.9000%" in misses[0]
        assert "90.0000%" not in misses[0]


def test_inline_zero_is_valid_but_fails_and_one_passes(tmp_path: Path) -> None:
    """Zero remains numeric evidence and one remains a complete fraction."""
    case = CASES[0]
    zero = _pareto(tmp_path / "zero", case, inline_scores={8: 0.0})
    one = _pareto(tmp_path / "one", case, inline_scores=1.0)

    misses = _misses(zero, "inline")
    assert len(misses) == 1
    assert "0.0000%" in misses[0]
    assert "raw fraction" not in misses[0]
    assert _misses(one, "inline") == ()


@pytest.mark.parametrize("completion", [False, None, 0, 1, "true"])
def test_inline_rejects_a_non_true_completion_marker(
    tmp_path: Path, completion: Any
) -> None:
    """A passing fraction cannot hide explicit incompleteness."""
    case = CASES[0]
    inline = _inline_entry(case.inline_pass)
    inline["complete"] = completion
    document = _accuracy_document([inline, _swe_entry(case.swe_pass[0], repeats=4)])
    pareto = _pareto(tmp_path, case, document_overrides={8: document})

    misses = _misses(pareto, "inline")
    assert len(misses) == 1
    assert "not complete" in misses[0]


def test_missing_inline_document_and_duplicate_candidates_fail(tmp_path: Path) -> None:
    """Missing evidence and duplicate role candidates never pass."""
    case = CASES[0]
    missing = _pareto(tmp_path / "missing", case, document_overrides={8: None})
    duplicate_document = _accuracy_document(
        [
            _inline_entry(case.inline_pass),
            _inline_entry(case.inline_pass, legacy=True),
            _swe_entry(case.swe_pass[0]),
        ]
    )
    duplicate = _pareto(
        tmp_path / "duplicate", case, document_overrides={8: duplicate_document}
    )

    assert "found 0" in _misses(missing, "inline")[0]
    assert "found 2" in _misses(duplicate, "inline")[0]


def test_typed_accuracy_alias_is_not_inline_evidence(tmp_path: Path) -> None:
    """A declared accuracy role overrides an inline dataset alias."""
    case = CASES[0]
    typed_validation = _inline_entry(case.inline_pass)
    typed_validation["dataset_type"] = "accuracy"
    document = _accuracy_document(
        [typed_validation, _swe_entry(case.swe_pass[0], repeats=4)]
    )
    pareto = _pareto(tmp_path, case, document_overrides={8: document})

    assert "found 0" in _misses(pareto, "inline")[0]
    assert _misses(pareto, "swebench") == ()


@pytest.mark.parametrize("legacy", [False, True], ids=["native", "legacy"])
@pytest.mark.parametrize("form", ["sequence", "mapping", "top_level"])
def test_native_and_legacy_entries_pass_in_all_document_families(
    tmp_path: Path, legacy: bool, form: Literal["sequence", "mapping", "top_level"]
) -> None:
    """Role and dataset selection survive all supported document shapes."""
    pareto = _pareto(tmp_path, CASES[0], legacy=legacy, document_form=form)

    assert _misses(pareto, "inline") == ()
    assert _misses(pareto, "swebench") == ()


def test_numeric_strings_follow_the_shared_finite_decoder(tmp_path: Path) -> None:
    """Exact numeric strings work without accepting booleans or non-finite text."""
    case = CASES[0]
    pareto = _pareto(
        tmp_path,
        case,
        inline_scores={8: str(case.inline_pass)},
        swe_scores=(str(score) for score in case.swe_pass),
        osl_averages={8: str(case.osl_pass)},
    )

    assert _misses(pareto, "inline") == ()
    assert _misses(pareto, "swebench") == ()
    assert _misses(pareto, "osl") == ()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.model)
def test_swebench_exact_floor_mean_passes(tmp_path: Path, case: EvidenceCase) -> None:
    """The exact unweighted mean floor passes."""
    lower = _targets(case.model)["swebench"]["lower"]
    floor = float(Decimal(str(lower)) / 100)
    pareto = _pareto(tmp_path, case, swe_scores=(floor, floor, floor, floor))

    assert _misses(pareto, "swebench") == ()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.model)
def test_swebench_unweighted_mean_passes_and_fails_independently_of_one_role(
    tmp_path: Path, case: EvidenceCase
) -> None:
    """One below-floor role can pass while an above-floor role cannot rescue a mean."""
    lower = _targets(case.model)["swebench"]["lower"]
    assert 100 * min(case.swe_pass) < lower
    assert 100 * max(case.swe_fail) > lower
    passing = _pareto(tmp_path / "passing", case)
    failing = _pareto(tmp_path / "failing", case, swe_scores=case.swe_fail)

    assert _misses(passing, "swebench") == ()
    misses = _misses(failing, "swebench")
    assert len(misses) == 1
    assert f"{case.swe_mean_fail:.4f}%" in misses[0]
    assert f">= {lower:.4f}%" in misses[0]


def test_inline_one_cannot_rescue_a_failing_swebench_mean(tmp_path: Path) -> None:
    """Inline performance never becomes a fifth validation observation."""
    case = CASES[0]
    pareto = _pareto(tmp_path, case, inline_scores=1.0, swe_scores=case.swe_fail)

    assert _misses(pareto, "inline") == ()
    assert "91.5000%" in _misses(pareto, "swebench")[0]


def test_short_swebench_role_set_is_not_a_shortened_mean(tmp_path: Path) -> None:
    """Three usable mandatory roles cannot produce a passing mean."""
    case = CASES[0]
    inline_only = _accuracy_document([_inline_entry(case.inline_pass)])
    pareto = _pareto(tmp_path, case, document_overrides={16: inline_only})

    misses = _misses(pareto, "swebench")
    assert len(misses) == 1
    assert misses[0].startswith("low_concurrency:")
    assert "found 0" in misses[0]
    assert "four-role mean" not in misses[0]


def test_selected_entry_is_resolved_by_dataset_not_document_order(
    tmp_path: Path,
) -> None:
    """A healthy sibling neither replaces nor changes the declared dataset result."""
    case = CASES[0]
    sibling = _swe_entry(0.0, name="other_validation")
    selected = _swe_entry(case.swe_pass[0], repeats=4)
    document = _accuracy_document([sibling, _inline_entry(case.inline_pass), selected])
    pareto = _pareto(tmp_path, case, document_overrides={8: document})

    assert len(accuracy_band_carriers(pareto)[RegionKind.ULTRA_LOW_CONCURRENCY]) == 1
    assert _misses(pareto, "swebench") == ()


def test_duplicate_selected_entries_are_ambiguous_despite_a_healthy_sibling(
    tmp_path: Path,
) -> None:
    """Two selected results cannot be resolved by physical ordering."""
    case = CASES[0]
    sibling = _swe_entry(1.0, name="other_validation")
    duplicate = _accuracy_document(
        [
            sibling,
            _inline_entry(case.inline_pass),
            _swe_entry(case.swe_pass[1]),
            _swe_entry(1.0),
        ]
    )
    pareto = _pareto(tmp_path, case, document_overrides={16: duplicate})

    misses = _misses(pareto, "swebench")
    assert len(misses) == 1
    assert misses[0].startswith("c16 (low_concurrency):")
    assert "found 2" in misses[0]


def test_duplicate_actual_high_role_points_are_ambiguous(tmp_path: Path) -> None:
    """Band cardinality remains distinct from selected-entry cardinality."""
    case = CASES[0]
    pareto = _pareto(
        tmp_path,
        case,
        extra_concurrencies=(SECOND_HIGH_CONCURRENCY,),
        extra_validation_concurrencies=(SECOND_HIGH_CONCURRENCY,),
    )

    misses = _misses(pareto, "swebench")
    assert len(misses) == 1
    assert misses[0].startswith("high_concurrency:")
    assert "found 2" in misses[0]


@pytest.mark.parametrize("raw", [94.0, -0.1, 1.1, None, True, float("nan"), "bogus"])
def test_malformed_swebench_score_never_enters_a_shorter_mean(
    tmp_path: Path, raw: Any
) -> None:
    """Raw percent, bool, null, non-finite, and out-of-range scores fail."""
    case = CASES[0]
    scores = list(case.swe_pass)
    scores[0] = raw
    pareto = _pareto(tmp_path, case, swe_scores=scores)

    misses = _misses(pareto, "swebench")
    assert len(misses) == 1
    assert "swe_bench" in misses[0]
    assert "four-role mean" not in misses[0]


@pytest.mark.parametrize("completion", [False, None, 0, 1, "true"])
def test_swebench_rejects_a_non_true_selected_completion_marker(
    tmp_path: Path, completion: Any
) -> None:
    """A complete sibling cannot repair selected evidence."""
    case = CASES[0]
    selected = _swe_entry(case.swe_pass[0], repeats=4)
    selected["complete"] = completion
    sibling = _swe_entry(1.0, name="other_validation")
    document = _accuracy_document([_inline_entry(case.inline_pass), selected, sibling])
    pareto = _pareto(tmp_path, case, document_overrides={8: document})

    misses = _misses(pareto, "swebench")
    assert len(misses) == 1
    assert "not complete" in misses[0]
    assert "four-role mean" not in misses[0]


@pytest.mark.parametrize("dataset_type", [None, "validation"])
def test_swebench_rejects_malformed_selected_dataset_type(
    tmp_path: Path, dataset_type: Any
) -> None:
    """Selected entries with invalid declared roles cannot pass."""
    case = CASES[0]
    selected = _swe_entry(case.swe_pass[0], repeats=4)
    selected["dataset_type"] = dataset_type
    sibling = _swe_entry(1.0, name="other_validation")
    document = _accuracy_document(
        [_inline_entry(case.inline_pass), selected, sibling], form="top_level"
    )
    pareto = _pareto(tmp_path, case, document_overrides={8: document})

    misses = _misses(pareto, "swebench")
    assert len(misses) == 1
    assert "no usable validation evidence" in misses[0]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("unit_samples", 0),
        ("total_samples", -1),
        ("num_repeats", 0),
        ("n_repeats", 0),
    ],
)
def test_swebench_rejects_malformed_selected_sample_evidence(
    tmp_path: Path, field: str, value: Any
) -> None:
    """Invalid present sample metadata invalidates only its own role."""
    case = CASES[0]
    selected = _swe_entry(case.swe_pass[0], repeats=4)
    selected[field] = value
    sibling = _swe_entry(1.0, name="other_validation")
    document = _accuracy_document(
        [_inline_entry(case.inline_pass), selected, sibling], form="top_level"
    )
    pareto = _pareto(tmp_path, case, document_overrides={8: document})

    misses = _misses(pareto, "swebench")
    assert len(misses) == 1
    assert "no usable validation evidence" in misses[0]
    assert "four-role mean" not in misses[0]


def test_untyped_legacy_entries_without_completion_markers_pass(
    tmp_path: Path,
) -> None:
    """Legacy entries retain the shared optional completion-marker contract."""
    case = CASES[0]
    inline = _inline_entry(case.inline_pass, legacy=True)
    selected = _swe_entry(case.swe_pass[0], legacy=True, repeats=4)
    del inline["complete"]
    del selected["complete"]
    document = _accuracy_document([inline, selected], form="top_level")
    pareto = _pareto(tmp_path, case, document_overrides={8: document})

    assert _misses(pareto, "inline") == ()
    assert _misses(pareto, "swebench") == ()


def test_canonical_legacy_n_repeats_remains_one_role_observation(
    tmp_path: Path,
) -> None:
    """Canonical repeat metadata neither reweights nor invalidates a valid role."""
    case = CASES[0]
    inline = _inline_entry(case.inline_pass, legacy=True)
    selected = _swe_entry(case.swe_pass[0], legacy=True, repeats=4)
    del selected["num_repeats"]
    selected["n_repeats"] = 4
    document = _accuracy_document([inline, selected], form="top_level")
    pareto = _pareto(tmp_path, case, document_overrides={8: document})

    assert _misses(pareto, "inline") == ()
    assert _misses(pareto, "swebench") == ()


def test_swebench_scope_requires_exact_non_inline_dataset_evidence(
    tmp_path: Path,
) -> None:
    """A subset alias or performance role cannot substitute for the declared entry."""
    case = CASES[0]
    wrong_name = _swe_entry(1.0, name="swe_bench::verified")
    sibling = _swe_entry(1.0, name="other_validation")
    name_document = _accuracy_document(
        [_inline_entry(case.inline_pass), wrong_name, sibling]
    )
    wrong_name_pareto = _pareto(
        tmp_path / "name", case, document_overrides={8: name_document}
    )
    wrong_role = _swe_entry(case.swe_pass[0], repeats=4)
    wrong_role["dataset_type"] = "performance"
    role_document = _accuracy_document(
        [_inline_entry(case.inline_pass), wrong_role, sibling]
    )
    wrong_role_pareto = _pareto(
        tmp_path / "role", case, document_overrides={8: role_document}
    )

    for pareto in (wrong_name_pareto, wrong_role_pareto):
        misses = _misses(pareto, "swebench")
        assert len(misses) == 1
        assert "found 0" in misses[0]


def test_choice_point_score_cannot_rescue_a_failing_role_mean(
    tmp_path: Path,
) -> None:
    """Additional validation files do not change mandatory-band selection."""
    case = CASES[1]
    pareto = _pareto(
        tmp_path,
        case,
        swe_scores=case.swe_fail,
        extra_validation_concurrencies=(CHOICE_CONCURRENCY,),
    )

    misses = _misses(pareto, "swebench")
    assert len(misses) == 1
    assert "68.5000%" in misses[0]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.model)
@pytest.mark.parametrize("endpoint", ["low", "high"])
def test_osl_inclusive_endpoints_pass(
    tmp_path: Path, case: EvidenceCase, endpoint: str
) -> None:
    """Both exact inclusive band endpoints pass."""
    band = _targets(case.model)["osl"]["band"]
    value = band[0] if endpoint == "low" else band[1]
    pareto = _pareto(tmp_path, case, osl_averages={8: value})

    assert _misses(pareto, "osl") == ()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.model)
@pytest.mark.parametrize("kind", ["low", "high"])
def test_osl_values_outside_the_band_fail_their_own_point(
    tmp_path: Path, case: EvidenceCase, kind: str
) -> None:
    """One-token-outside averages fail with the exact declared bounds."""
    value = case.osl_low if kind == "low" else case.osl_high
    pareto = _pareto(tmp_path, case, osl_averages={8: value})

    misses = _misses(pareto, "osl")
    assert len(misses) == 1
    assert misses[0].startswith("c8:")
    assert f"{value:.4f}" in misses[0]


def test_missing_full_run_osl_cannot_use_windowed_average(tmp_path: Path) -> None:
    """The windowed value cannot replace absent all-turn evidence."""
    case = CASES[0]
    pareto = _pareto(
        tmp_path,
        case,
        summary_overrides={
            8: {
                "output_sequence_lengths_full_run": None,
                "output_sequence_lengths": {"avg": case.osl_pass},
            }
        },
    )

    misses = _misses(pareto, "osl")
    assert len(misses) == 1
    assert misses[0].startswith("c8:")
    assert "no usable" in misses[0]


def test_absent_partial_marker_is_accepted(tmp_path: Path) -> None:
    """Only an explicitly non-false partial marker invalidates full-run evidence."""
    case = CASES[0]
    full_run = _full_run_osl(case.osl_pass)
    del full_run["partial"]
    pareto = _pareto(
        tmp_path,
        case,
        summary_overrides={8: {"output_sequence_lengths_full_run": full_run}},
    )

    assert _misses(pareto, "osl") == ()


@pytest.mark.parametrize(
    ("full_run", "summary"),
    [
        ({"n_turns_counted": 0}, {}),
        ({"n_turns_counted": True}, {}),
        ({"n_turns_counted": None}, {}),
        ({"n_turns_counted": 1.5}, {}),
        ({"n_turns_counted": -4}, {}),
        ({"partial": True}, {}),
        ({"partial": "false"}, {}),
        ({"partial": 0}, {}),
        ({"output_sequence_lengths": None}, {}),
        ({"output_sequence_lengths": []}, {}),
        ({"output_sequence_lengths": {"avg": None}}, {}),
        ({"output_sequence_lengths": {"avg": True}}, {}),
        ({"output_sequence_lengths": {"avg": float("nan")}}, {}),
        ({"output_sequence_lengths": {"avg": "inf"}}, {}),
        ({}, {"complete": False}),
        ({}, {"complete": None}),
    ],
)
def test_osl_rejects_zero_turns_partial_incomplete_and_malformed_evidence(
    tmp_path: Path, full_run: Mapping[str, Any], summary: Mapping[str, Any]
) -> None:
    """All-turn averages require complete and valid scalar evidence."""
    pareto = _pareto(
        tmp_path,
        CASES[0],
        full_run_overrides={8: full_run},
        summary_overrides={8: summary},
    )

    misses = _misses(pareto, "osl")
    assert len(misses) == 1
    assert misses[0].startswith("c8:")


@pytest.mark.parametrize(
    "document",
    [None, [], {}, {"accuracy_scores": None}, {"accuracy_scores": cast(Any, [])}],
)
def test_null_and_empty_accuracy_slices_are_not_inline_evidence(
    tmp_path: Path, document: Any
) -> None:
    """Null and empty document slices produce misses, not vacuous passes."""
    case = CASES[0]
    pareto = _pareto(tmp_path, case, document_overrides={8: document})

    misses = _misses(pareto, "inline")
    assert len(misses) == 1
    assert misses[0].startswith("c8:")
    assert "found 0" in misses[0]


def test_extreme_finite_osl_values_compare_without_overflow(tmp_path: Path) -> None:
    """Extreme finite endpoints remain valid when they equal the declared band."""
    case = CASES[0]
    extreme = sys.float_info.max
    catalog = _catalog_with_family(
        case.model,
        "osl",
        {"field": "output_sequence_lengths_full_run", "band": [extreme, extreme]},
    )
    passing = _pareto(tmp_path / "passing", case, catalog=catalog, osl_averages=extreme)
    failing = _pareto(
        tmp_path / "failing",
        case,
        catalog=_catalog_with_family(
            case.model,
            "osl",
            {"field": "output_sequence_lengths_full_run", "band": [-extreme, -extreme]},
        ),
        osl_averages=extreme,
    )

    assert _misses(passing, "osl") == ()
    misses = _misses(failing, "osl")
    assert {miss.partition(":")[0] for miss in misses} == {
        f"c{concurrency}"
        for concurrency in (*MANDATORY_CONCURRENCIES, CHOICE_CONCURRENCY)
    }
    assert all("outside" in miss for miss in misses)


@pytest.mark.parametrize("family", tuple(_DERIVATIONS))
def test_absent_target_family_is_unenforced(tmp_path: Path, family: str) -> None:
    """Removing one optional family skips only its own failing evidence."""
    case = CASES[0]
    targets = deepcopy(_targets(case.model))
    del targets[family]
    failing_evidence: dict[str, dict[str, Any]] = {
        "inline": {"inline_scores": case.inline_fail},
        "swebench": {"swe_scores": case.swe_fail},
        "osl": {"osl_averages": case.osl_low},
    }
    pareto = _pareto(
        tmp_path,
        case,
        catalog=_catalog_with_targets(case.model, targets),
        **failing_evidence[family],
    )

    assert _misses(pareto, family) == ()
    for other in (name for name in _DERIVATIONS if name != family):
        assert _misses(pareto, other) == ()


def test_absent_target_block_and_unknown_exact_model_are_unenforced(
    tmp_path: Path,
) -> None:
    """Model substrings and unrelated accuracy targets create no agentic gate."""
    case = CASES[0]
    failing_evidence: dict[str, Any] = {
        "inline_scores": case.inline_fail,
        "swe_scores": case.swe_fail,
        "osl_averages": case.osl_low,
    }
    catalog = Catalog(
        models={
            case.model: {
                "accuracy_targets": {"score": {"lower": 100.0}},
                "min_queries": 10**9,
            }
        },
        datasets={},
    )
    without_targets = _pareto(
        tmp_path / "without", case, catalog=catalog, **failing_evidence
    )
    unknown = _pareto(
        tmp_path / "unknown", case, declared_model="kimi", **failing_evidence
    )

    for pareto in (without_targets, unknown):
        assert _misses(pareto, "inline") == ()
        assert _misses(pareto, "swebench") == ()
        assert _misses(pareto, "osl") == ()


def test_mean_of_n_does_not_read_global_min_queries_or_repeats_as_new_roles(
    tmp_path: Path,
) -> None:
    """Declared role counts stay separate from global and entry sample counts."""
    case = CASES[0]
    models = deepcopy(SHIPPED_CATALOG.models)
    models[case.model]["min_queries"] = 10**9
    catalog = Catalog(models=models, datasets=deepcopy(SHIPPED_CATALOG.datasets))
    pareto = _pareto(tmp_path, case, catalog=catalog)

    assert _misses(pareto, "swebench") == ()


@pytest.mark.parametrize(
    ("family", "declaration", "detail"),
    [
        ("inline", {"dataset": "agentic_combined"}, "lower"),
        ("inline", {"lower": 58.32}, "dataset"),
        ("inline", {"dataset": "   ", "lower": 58.32}, "dataset"),
        ("inline", {"dataset": "agentic_combined", "lower": float("nan")}, "lower"),
        ("inline", {"dataset": "agentic_combined", "lower": True}, "lower"),
        (
            "swebench",
            {"dataset": "swe_bench", "mean_of_n": 3, "lower": 93.5},
            "mean_of_n",
        ),
        (
            "swebench",
            {"dataset": "swe_bench", "mean_of_n": True, "lower": 93.5},
            "mean_of_n",
        ),
        (
            "swebench",
            {"dataset": "swe_bench", "mean_of_n": "4", "lower": 93.5},
            "mean_of_n",
        ),
        (
            "swebench",
            {"dataset": "swe_bench", "mean_of_n": 4.0, "lower": 93.5},
            "mean_of_n",
        ),
        ("swebench", {"dataset": "swe_bench", "mean_of_n": 4}, "lower"),
        (
            "osl",
            {"field": "output_sequence_lengths_full_run", "band": [425]},
            "band",
        ),
        (
            "osl",
            {"field": "output_sequence_lengths_full_run", "band": [520, 425]},
            "band",
        ),
        (
            "osl",
            {"field": "output_sequence_lengths_full_run", "band": [425, None]},
            "band",
        ),
        (
            "osl",
            {"field": "output_sequence_lengths_full_run", "band": [425, True]},
            "band",
        ),
        ("osl", {"band": [425, 520]}, "field"),
        ("osl", {"field": "   ", "band": [425, 520]}, "field"),
    ],
)
def test_present_malformed_target_family_is_a_catalog_error(
    tmp_path: Path, family: str, declaration: Mapping[str, Any], detail: str
) -> None:
    """A malformed present declaration cannot silently disable enforcement."""
    case = CASES[0]
    pareto = _pareto(
        tmp_path,
        case,
        catalog=_catalog_with_family(case.model, family, declaration),
    )

    with pytest.raises(ValueError, match=rf"agentic_targets\.{family}.*{detail}"):
        _misses(pareto, family)


@pytest.mark.parametrize("family", tuple(_DERIVATIONS))
def test_null_family_and_nonmapping_target_block_fail_loudly(
    tmp_path: Path, family: str
) -> None:
    """Stored null is malformed presence while other families remain judgeable."""
    case = CASES[0]
    invalid = _pareto(
        tmp_path / "family",
        case,
        catalog=_catalog_with_family(case.model, family, None),
    )
    with pytest.raises(ValueError, match=rf"agentic_targets\.{family}"):
        _misses(invalid, family)
    for other in (name for name in _DERIVATIONS if name != family):
        assert _misses(invalid, other) == ()

    broken_block = _pareto(
        tmp_path / "block", case, catalog=_catalog_with_targets(case.model, [])
    )
    with pytest.raises(ValueError, match="agentic_targets must be a mapping"):
        _misses(broken_block, family)
