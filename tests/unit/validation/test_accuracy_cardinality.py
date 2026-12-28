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

"""Contract tests for accuracy cardinality and declared measurement regions."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from submission_helpers import OMITTED, Run, write_run

from inference_endpoint.validation.pareto import Pareto
from inference_endpoint.validation.regions import Regions
from inference_endpoint.validation.submission import Submission

pytestmark = pytest.mark.unit

SYSTEM = "sys"
MODEL = "model"
C_MAX = 1024
EXPECTED_CARRIERS = {
    "low_latency": (16,),
    "low_concurrency": (24,),
    "med_concurrency": (64,),
    "high_concurrency": (C_MAX,),
}


def _accuracy_entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "dataset_name": "dataset",
        "dataset_type": "accuracy",
        "complete": True,
        "score": 0.9,
        "score_units": {"score": "fraction"},
        "unit_samples": 100,
        "num_repeats": 1,
        "total_samples": 100,
        "response_counts": {
            "issued": 100,
            "scored": 100,
            "empty": 0,
            "missing": 0,
        },
    }
    entry.update(overrides)
    return entry


def _document(entry: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {"accuracy_scores": [dict(entry or _accuracy_entry())]}


def _run(
    concurrency: int,
    region: str | None,
    *,
    offline: Any = OMITTED,
    c_min_override: Any = OMITTED,
) -> Run:
    return Run(
        concurrency=concurrency,
        max_supported_concurrency=C_MAX,
        offline=offline,
        c_min_override=c_min_override,
        config_extra={} if region is None else {"region": region},
    )


def _mandatory_runs(
    *,
    offline: Any = OMITTED,
    c_min_override: Any = OMITTED,
) -> list[Run]:
    return [
        _run(16, "low_latency", c_min_override=c_min_override),
        _run(24, "low_concurrency", c_min_override=c_min_override),
        _run(64, "med_concurrency", c_min_override=c_min_override),
        _run(
            C_MAX,
            "high_concurrency",
            offline=offline,
            c_min_override=c_min_override,
        ),
    ]


def _documents(runs: Sequence[Run]) -> dict[int, dict[str, Any]]:
    return {run.concurrency: _document() for run in runs}


def _build_pareto(
    root: Path,
    runs: Sequence[Run],
    documents: Mapping[int, Mapping[str, Any]],
) -> Pareto:
    """Write one real upload and return its walked Pareto."""
    upload = root / "upload"
    for run in runs:
        run_dir = write_run(
            upload / "results" / SYSTEM / MODEL / run.name(),
            run,
        )
        document = documents.get(run.concurrency)
        if document is not None:
            (run_dir / "accuracy_results.json").write_text(
                json.dumps(document), encoding="utf-8"
            )
    return Submission.from_directory(upload).paretos[0]


def _carrier_concurrencies(pareto: Pareto) -> dict[str, tuple[int, ...]]:
    return {
        kind.value: tuple(point.concurrency for point in points)
        for kind, points in pareto.accuracy_band_carriers().items()
    }


def test_dedicated_offline_adds_one_document_but_no_region_or_c_min(tmp_path):
    runs = [*_mandatory_runs(), _run(8, None, offline="dedicated")]
    pareto = _build_pareto(tmp_path, runs, _documents(runs))

    assert pareto.regions() == Regions.for_bounds(c_min=16, c_max=C_MAX)
    assert pareto.accuracy_run_count() == 5
    assert pareto.accuracy_run_count_requirement() == 5
    assert _carrier_concurrencies(pareto) == EXPECTED_CARRIERS
    assert pareto.accuracy_uncovered_regions() == ()
    assert pareto.excess_accuracy_results() == ()
    assert pareto.offline_points_missing_accuracy() == ()


def test_elected_c_max_supplies_high_and_offline_with_four_documents(tmp_path):
    runs = _mandatory_runs(offline="elected")
    pareto = _build_pareto(tmp_path, runs, _documents(runs))

    assert pareto.accuracy_run_count() == 4
    assert pareto.accuracy_run_count_requirement() == 4
    assert _carrier_concurrencies(pareto) == EXPECTED_CARRIERS
    assert pareto.accuracy_uncovered_regions() == ()
    assert pareto.excess_accuracy_results() == ()
    assert pareto.offline_points_missing_accuracy() == ()


def test_elected_c_max_rejects_a_second_high_result(tmp_path):
    runs = _mandatory_runs(offline="elected")
    documents = _documents(runs)
    runs.append(_run(512, "high_concurrency"))
    documents[512] = _document()
    pareto = _build_pareto(tmp_path, runs, documents)

    assert pareto.accuracy_run_count() == 5
    assert pareto.accuracy_uncovered_regions() == ()
    assert any(
        "high_concurrency" in result and "2 accuracy results" in result
        for result in pareto.excess_accuracy_results()
    )


def test_choice_result_cannot_cover_its_computed_mandatory_band(tmp_path):
    runs = _mandatory_runs(offline="elected")
    documents = _documents(runs)
    runs.append(_run(32, "submitters_choice"))
    documents[32] = documents.pop(64)
    pareto = _build_pareto(tmp_path, runs, documents)

    # Both c32 and c64 compute to Medium with C_min=16 and C_max=1024.
    assert pareto.accuracy_run_count() == 4
    assert pareto.regions().covers(32) is pareto.regions().covers(64)
    assert pareto.accuracy_uncovered_regions() == ("med_concurrency",)
    assert any(
        "c32" in result and "choice" in result
        for result in pareto.excess_accuracy_results()
    )


@pytest.mark.parametrize(
    ("c_min_override", "expects_derived_c_min_miss"),
    [(OMITTED, True), (32, False)],
    ids=["derived-c-min-required", "override-permits-other-ultra-low-point"],
)
def test_ultra_low_result_requires_derived_c_min_without_an_override(
    tmp_path, c_min_override, expects_derived_c_min_miss
):
    runs = [
        _run(16, "submitters_choice", c_min_override=c_min_override),
        _run(32, "low_latency", c_min_override=c_min_override),
        _run(
            C_MAX,
            "high_concurrency",
            offline="elected",
            c_min_override=c_min_override,
        ),
    ]
    documents = {32: _document(), C_MAX: _document()}
    pareto = _build_pareto(tmp_path, runs, documents)

    uncovered = pareto.accuracy_uncovered_regions()
    assert ("low_latency" in uncovered) is expects_derived_c_min_miss
    if c_min_override is OMITTED:
        assert any(
            "c32" in result and "low_latency" in result and "med_concurrency" in result
            for result in pareto.excess_accuracy_results()
        )
    else:
        assert pareto.excess_accuracy_results() == ()


@pytest.mark.parametrize(
    "document",
    [
        _document(_accuracy_entry(dataset_type="performance")),
        _document(_accuracy_entry(complete=False)),
        _document(
            _accuracy_entry(
                response_counts={
                    "issued": 100,
                    "scored": 99,
                    "empty": 0,
                    "missing": 1,
                }
            )
        ),
    ],
    ids=["inline-only", "invalid", "response-partial"],
)
def test_only_usable_validation_documents_increment_the_count(tmp_path, document):
    runs = _mandatory_runs(offline="elected")
    documents = _documents(runs)
    documents[64] = document
    pareto = _build_pareto(tmp_path, runs, documents)

    assert pareto.accuracy_run_count() == 3
    assert pareto.accuracy_uncovered_regions() == ("med_concurrency",)
    assert pareto.excess_accuracy_results() == ()


def test_declared_region_must_match_the_computed_band(tmp_path):
    runs = _mandatory_runs(offline="elected")
    runs[2] = _run(64, "low_concurrency")
    pareto = _build_pareto(tmp_path, runs, _documents(runs))

    assert any(
        "c64" in result and "low_concurrency" in result and "med_concurrency" in result
        for result in pareto.excess_accuracy_results()
    )
