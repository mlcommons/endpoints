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

"""CLI activation tests for accuracy validation derivations."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from submission_helpers import (
    OMITTED,
    STANDARD_REFS,
    Run,
    write_cohort,
    write_run,
)

from inference_endpoint.validation.__main__ import main

pytestmark = pytest.mark.unit

SYSTEM = "sys"
GPT_OSS = "gpt-oss-120b"
DEEPSEEK = "deepseek-r1"
DEEPSEEK_SET = "deepseek_r1_accuracy"
DEEPSEEK_ALIAS = "legacy_mlperf_deepseek_r1"
C_MAX = 1024
DEDICATED_OFFLINE = 2048
REGION_POINTS = (
    (16, "low_latency"),
    (24, "low_concurrency"),
    (64, "med_concurrency"),
    (C_MAX, "high_concurrency"),
)
GPT_OSS_DATASETS = {
    "aime25": (30, 8),
    "gpqa": (198, 5),
    "livecodebench": (1055, 3),
}

PARETO_CHECKS = """
accuracy_run_count:
  description: The accuracy result count meets the mandatory role count.
  rule: "Endpoints Policy §4.3, Accuracy Metric."
  severity: fail
  when:
    - { left: derived.agentic, op: eq, right: false }
  assert:
    - left: derived.accuracy_run_count
      op: eq
      right: derived.accuracy_run_count_requirement

accuracy_uncovered_regions:
  description: Every mandatory band carries usable validation accuracy.
  rule: "Endpoints Policy §4.3, Accuracy Metric."
  severity: fail
  assert:
    - over: derived.accuracy_uncovered_regions
      aggregate: count
      op: eq
      value: 0

excess_accuracy_results:
  description: Accuracy results sit only at their permitted mandatory roles.
  rule: "Endpoints Policy §4.3, Accuracy Metric."
  severity: fail
  assert:
    - over: derived.excess_accuracy_results
      aggregate: count
      op: eq
      value: 0

offline_points_missing_accuracy:
  description: The Offline point carries usable validation accuracy.
  rule: "Endpoints Policy §4.3, Accuracy Metric."
  severity: fail
  assert:
    - over: derived.offline_points_missing_accuracy
      aggregate: count
      op: eq
      value: 0

entryless_accuracy_points:
  description: Every accuracy document carries a complete validation entry.
  rule: "Endpoints Policy §4.3, Accuracy Metric."
  severity: fail
  assert:
    - over: derived.entryless_accuracy_points
      aggregate: count
      op: eq
      value: 0

accuracy_gate_misses:
  description: Accuracy evidence is consistent and meets every catalog target.
  rule: "Endpoints Policy §4.3, Accuracy Metric."
  severity: fail
  assert:
    - over: derived.accuracy_gate_misses
      aggregate: count
      op: eq
      value: 0
"""

_REFS = yaml.safe_load(STANDARD_REFS)
_REFS["point"]["config"].update(
    {
        "model_name": {"type": "str"},
        "region": {
            "type": "str",
            "allowlist": [
                "low_latency",
                "low_concurrency",
                "med_concurrency",
                "high_concurrency",
                "margin",
                "submitters_choice",
            ],
        },
    }
)
_REFS["point"]["client_config"] = "dict"


def _model_catalog(model: str) -> dict[str, Any]:
    if model == DEEPSEEK:
        datasets = {
            DEEPSEEK_SET: {
                "unit_samples": 4388,
                "num_repeats": 1,
                "aliases": [DEEPSEEK_ALIAS],
            }
        }
        min_queries = 4388
    else:
        datasets = {
            name: {"unit_samples": unit_samples, "num_repeats": repeats}
            for name, (unit_samples, repeats) in GPT_OSS_DATASETS.items()
        }
        min_queries = sum(
            unit_samples * repeats
            for unit_samples, repeats in GPT_OSS_DATASETS.values()
        )
    return {
        "name": model,
        "agentic": False,
        "accuracy_targets": {
            "exact_match": {"lower": 80.0, "unit": "percent"},
        },
        "min_queries": min_queries,
        "accuracy_datasets": datasets,
    }


def _entry_datasets(model: str) -> dict[str, tuple[int, int]]:
    if model == DEEPSEEK:
        return {DEEPSEEK_ALIAS: (4388, 1)}
    return dict(GPT_OSS_DATASETS)


def _eval_method(model: str) -> str:
    return DEEPSEEK_ALIAS if model == DEEPSEEK else "pass_at_1"


def _client_config(
    model: str, *, missing_eval_method: str | None = None
) -> dict[str, Any]:
    datasets = []
    for name in _entry_datasets(model):
        accuracy_config = (
            {} if name == missing_eval_method else {"eval_method": _eval_method(model)}
        )
        datasets.append(
            {
                "name": name,
                "type": "accuracy",
                "accuracy_config": accuracy_config,
            }
        )
    return {"datasets": datasets}


def _run(
    model: str,
    concurrency: int,
    region: str | None,
    *,
    offline: Any = OMITTED,
    missing_eval_method: str | None = None,
) -> Run:
    config_extra: dict[str, Any] = {"model_name": model}
    if region is not None:
        config_extra["region"] = region
    return Run(
        concurrency=concurrency,
        max_supported_concurrency=C_MAX,
        offline=offline,
        config_extra=config_extra,
        client_config=_client_config(model, missing_eval_method=missing_eval_method),
    )


def _runs(model: str, *, dedicated: bool = False) -> list[Run]:
    runs = [
        _run(
            model,
            concurrency,
            region,
            offline="elected" if concurrency == C_MAX and not dedicated else OMITTED,
        )
        for concurrency, region in REGION_POINTS
    ]
    if dedicated:
        runs.append(_run(model, DEDICATED_OFFLINE, None, offline="dedicated"))
    return runs


def _accuracy_document(model: str, *, score: float | None = None) -> dict[str, Any]:
    if score is None:
        score = 85.0 if model == DEEPSEEK else 0.9
    entries = []
    for name, (unit_samples, repeats) in _entry_datasets(model).items():
        total_samples = unit_samples * repeats
        entries.append(
            {
                "dataset_name": name,
                "dataset_type": "accuracy",
                "complete": True,
                "score": score,
                "unit_samples": unit_samples,
                "num_repeats": repeats,
                "total_samples": total_samples,
                "response_counts": {
                    "issued": total_samples,
                    "scored": total_samples,
                    "empty": 0,
                    "missing": 0,
                },
            }
        )
    return {"token_count_source": "client", "accuracy_scores": entries}


def _documents(runs: Sequence[Run], model: str) -> dict[int, dict[str, Any]]:
    return {run.concurrency: _accuracy_document(model) for run in runs}


def _write_cohort(root: Path, model: str) -> Path:
    cohort = write_cohort(root, refs=_REFS, pareto=PARETO_CHECKS)
    (cohort / "cohort.yaml").write_text(
        "cohort: 2026-12-C0\nruleset_dir: ruleset\n", encoding="utf-8"
    )
    ruleset = cohort / "ruleset"
    ruleset.mkdir()
    (ruleset / "models.yaml").write_text(
        yaml.safe_dump({model: _model_catalog(model)}, sort_keys=False),
        encoding="utf-8",
    )
    dataset_catalog = {
        name if model != DEEPSEEK else DEEPSEEK_SET: {
            "description": name if model != DEEPSEEK else DEEPSEEK_SET,
            "accuracy_config": {"eval_method": _eval_method(model)},
        }
        for name in _entry_datasets(model)
    }
    (ruleset / "datasets.yaml").write_text(
        yaml.safe_dump(dataset_catalog, sort_keys=False), encoding="utf-8"
    )
    return cohort


def _write_case(
    root: Path,
    model: str,
    runs: Sequence[Run],
    documents: Mapping[int, Mapping[str, Any]],
) -> tuple[Path, Path]:
    cohort = _write_cohort(root / "cohort", model)
    upload = root / "upload"
    for run in runs:
        run_dir = write_run(
            upload / "results" / SYSTEM / model / run.name(),
            run,
        )
        document = documents.get(run.concurrency)
        if document is not None:
            (run_dir / "accuracy_results.json").write_text(
                json.dumps(document), encoding="utf-8"
            )
    return cohort, upload


def _assert_cli(
    capsys: pytest.CaptureFixture[str],
    cohort: Path,
    upload: Path,
    expected_failures: set[str] | None = None,
) -> None:
    expected_failures = expected_failures or set()
    assert main([str(cohort), str(upload)]) == (1 if expected_failures else 0)
    captured = capsys.readouterr()
    assert "refused:" not in captured.err
    failures = {
        line.split()[1]
        for line in captured.out.splitlines()
        if line.startswith("FAIL ")
    }
    assert failures == expected_failures
    assert captured.out.splitlines()[-1] == (
        f"6 finding(s), {len(expected_failures)} failing "
        f"({len(expected_failures)} blocking)"
    )


def test_healthy_dedicated_offline_five_results_exits_zero(tmp_path, capsys):
    runs = _runs(GPT_OSS, dedicated=True)
    cohort, upload = _write_case(tmp_path, GPT_OSS, runs, _documents(runs, GPT_OSS))

    _assert_cli(capsys, cohort, upload)


def test_healthy_elected_offline_four_results_exits_zero(tmp_path, capsys):
    runs = _runs(GPT_OSS)
    cohort, upload = _write_case(tmp_path, GPT_OSS, runs, _documents(runs, GPT_OSS))

    _assert_cli(capsys, cohort, upload)


def test_missing_mandatory_band_result_fails_count_and_coverage(tmp_path, capsys):
    runs = _runs(GPT_OSS)
    documents = _documents(runs, GPT_OSS)
    del documents[64]
    cohort, upload = _write_case(tmp_path, GPT_OSS, runs, documents)

    _assert_cli(
        capsys,
        cohort,
        upload,
        {"accuracy_run_count", "accuracy_uncovered_regions"},
    )


def test_choice_point_result_cannot_replace_mandatory_result(tmp_path, capsys):
    runs = _runs(GPT_OSS)
    documents = _documents(runs, GPT_OSS)
    documents[512] = documents.pop(64)
    runs.append(_run(GPT_OSS, 512, "submitters_choice"))
    cohort, upload = _write_case(tmp_path, GPT_OSS, runs, documents)

    _assert_cli(
        capsys,
        cohort,
        upload,
        {"accuracy_uncovered_regions", "excess_accuracy_results"},
    )


def test_dedicated_offline_without_validation_fails_offline_requirement(
    tmp_path, capsys
):
    runs = _runs(GPT_OSS, dedicated=True)
    documents = _documents(runs, GPT_OSS)
    del documents[DEDICATED_OFFLINE]
    cohort, upload = _write_case(tmp_path, GPT_OSS, runs, documents)

    _assert_cli(
        capsys,
        cohort,
        upload,
        {"accuracy_run_count", "offline_points_missing_accuracy"},
    )


def test_empty_accuracy_scores_fails_entryless_handling(tmp_path, capsys):
    runs = _runs(GPT_OSS)
    documents = _documents(runs, GPT_OSS)
    documents[64] = {"token_count_source": "client", "accuracy_scores": []}
    cohort, upload = _write_case(tmp_path, GPT_OSS, runs, documents)

    _assert_cli(
        capsys,
        cohort,
        upload,
        {
            "accuracy_run_count",
            "accuracy_uncovered_regions",
            "entryless_accuracy_points",
        },
    )


def test_missing_eval_method_fails_only_accuracy_gate(tmp_path, capsys):
    runs = _runs(GPT_OSS)
    runs[2] = _run(
        GPT_OSS,
        64,
        "med_concurrency",
        missing_eval_method="aime25",
    )
    cohort, upload = _write_case(tmp_path, GPT_OSS, runs, _documents(runs, GPT_OSS))

    _assert_cli(capsys, cohort, upload, {"accuracy_gate_misses"})


def test_below_floor_score_fails_gate_with_valid_counts_and_units(tmp_path, capsys):
    runs = _runs(GPT_OSS)
    documents = _documents(runs, GPT_OSS)
    documents[64] = _accuracy_document(GPT_OSS, score=0.7)
    cohort, upload = _write_case(tmp_path, GPT_OSS, runs, documents)

    _assert_cli(capsys, cohort, upload, {"accuracy_gate_misses"})


def test_deepseek_alias_uses_native_percent_units_through_cli(tmp_path, capsys):
    runs = _runs(DEEPSEEK)
    cohort, upload = _write_case(tmp_path, DEEPSEEK, runs, _documents(runs, DEEPSEEK))

    _assert_cli(capsys, cohort, upload)
