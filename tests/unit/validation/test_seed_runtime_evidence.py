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

"""Runtime seed checks over optional point and resolved client artifacts."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from inference_endpoint.config.seed_policy import SeedSet, load_seedset
from inference_endpoint.validation.catalog import Catalog
from inference_endpoint.validation.point import Point
from inference_endpoint.validation.seed_checks import _runtime_seeds_match
from inference_endpoint.validation.submission import Submission
from inference_endpoint.validation.tree import Node, RuleScopes

from tests.unit.validation.submission_helpers import Run, write_run

pytestmark = pytest.mark.unit

_SEED_SET = load_seedset().seed_sets[0]
_OMITTED = object()


def _point_config(seed_set: SeedSet, *, client_spelling: bool = False) -> dict:
    scheduler = "scheduler_random_seed" if client_spelling else "scheduler_rng_seed"
    sample = "dataloader_random_seed" if client_spelling else "sample_index_rng_seed"
    runtime = {
        scheduler: seed_set.scheduler_rng_seed,
        sample: seed_set.sample_index_rng_seed,
    }
    if seed_set.model_seed is not None:
        runtime["model_seed"] = seed_set.model_seed
    return {"runtime_settings": {"runtime": runtime, "load_pattern": "concurrency"}}


def _client_config(seed_set: SeedSet, *, warmup: Any = _OMITTED) -> dict:
    config: dict[str, Any] = {
        "model_params": {"name": "model"},
        "settings": {
            "runtime": {
                "scheduler_random_seed": seed_set.scheduler_rng_seed,
                "dataloader_random_seed": seed_set.sample_index_rng_seed,
            }
        },
    }
    if seed_set.model_seed is not None:
        config["model_params"]["seed"] = seed_set.model_seed
    if warmup is not _OMITTED:
        config["settings"]["warmup"] = warmup
    return config


def _pareto(
    root: Path,
    *,
    client_config: dict | None = None,
    raw_client_config: str | None = None,
    point_config: dict | None = None,
    model_name: str = "model",
    models: dict | None = None,
    summary_extra: dict | None = None,
):
    declared = {
        "seed_set": _SEED_SET.id,
        "target_cohort": _SEED_SET.cohorts[0],
        "model_name": model_name,
        **(point_config if point_config is not None else _point_config(_SEED_SET)),
    }
    run_dir = write_run(
        root / "results" / "system" / model_name / "r16",
        Run(
            concurrency=16,
            config_extra=declared,
            client_config=client_config,
            summary_extra=summary_extra or {},
        ),
    )
    if raw_client_config is not None:
        (run_dir / "config.yaml").write_text(raw_client_config, encoding="utf-8")
    submission = Submission.from_directory(
        root,
        ruleset=Catalog(
            models=models or {},
            datasets={},
            initial_cohort=_SEED_SET.cohorts[0],
        ),
    )
    assert len(submission.paretos) == 1
    return submission.paretos[0]


@pytest.mark.parametrize("client_spelling", [False, True], ids=["policy", "client"])
@pytest.mark.parametrize("client_present", [False, True], ids=["legacy", "resolved"])
def test_matching_declared_and_actual_seed_values_validate(
    client_spelling, client_present
):
    assert _runtime_seeds_match(
        _point_config(_SEED_SET, client_spelling=client_spelling),
        _client_config(_SEED_SET) if client_present else None,
        _SEED_SET,
    )


def test_exact_numeric_strings_match_without_uint64_float_coercion():
    point = _point_config(_SEED_SET)
    client = _client_config(_SEED_SET)
    point_runtime = point["runtime_settings"]["runtime"]
    client_runtime = client["settings"]["runtime"]
    for key in ("scheduler_rng_seed", "sample_index_rng_seed", "model_seed"):
        point_runtime[key] = str(point_runtime[key])
    for key in ("scheduler_random_seed", "dataloader_random_seed"):
        client_runtime[key] = str(client_runtime[key])
    client["model_params"]["seed"] = str(client["model_params"]["seed"])

    assert _runtime_seeds_match(point, client, _SEED_SET)


@pytest.mark.parametrize(
    "field",
    ["scheduler_random_seed", "dataloader_random_seed"],
)
@pytest.mark.parametrize(
    "value", [None, True, _OMITTED], ids=["null", "bool", "absent"]
)
def test_unusable_or_partial_actual_runtime_seed_pairs_do_not_match(field, value):
    client = _client_config(_SEED_SET)
    if value is _OMITTED:
        client["settings"]["runtime"].pop(field)
    else:
        client["settings"]["runtime"][field] = value

    assert not _runtime_seeds_match(_point_config(_SEED_SET), client, _SEED_SET)


@pytest.mark.parametrize("field", ["scheduler_rng_seed", "sample_index_rng_seed"])
@pytest.mark.parametrize(
    "value", [None, True, _OMITTED], ids=["null", "bool", "absent"]
)
def test_actual_config_cannot_mask_invalid_declared_seed_pairs(field, value):
    point = _point_config(_SEED_SET)
    if value is _OMITTED:
        point["runtime_settings"]["runtime"].pop(field)
    else:
        point["runtime_settings"]["runtime"][field] = value

    assert not _runtime_seeds_match(point, _client_config(_SEED_SET), _SEED_SET)


@pytest.mark.parametrize("actual", [True, False], ids=["actual", "declared"])
@pytest.mark.parametrize(
    "value", [None, True, _OMITTED], ids=["null", "bool", "absent"]
)
def test_model_seed_is_required_in_actual_config_and_matched_when_declared(
    actual, value
):
    """Point summaries may omit a model seed that an actual config must declare."""
    point = _point_config(_SEED_SET)
    client = _client_config(_SEED_SET)
    target = client["model_params"] if actual else point["runtime_settings"]["runtime"]
    key = "seed" if actual else "model_seed"
    if value is _OMITTED:
        target.pop(key)
    else:
        target[key] = value

    expected = not actual and value is _OMITTED
    assert _runtime_seeds_match(point, client, _SEED_SET) is expected


def test_manifest_without_model_seed_requires_neither_model_field():
    seed_set = replace(_SEED_SET, model_seed=None)

    assert _runtime_seeds_match(
        _point_config(seed_set), _client_config(seed_set), seed_set
    )


@pytest.mark.parametrize(
    ("warmup", "expected"),
    [
        (_OMITTED, True),
        (None, True),
        ({}, True),
        ({"enabled": False, "warmup_random_seed": 0}, True),
        ({"enabled": "true", "warmup_random_seed": 0}, True),
        (
            {"enabled": True, "warmup_random_seed": _SEED_SET.sample_index_rng_seed},
            True,
        ),
        (
            {
                "enabled": True,
                "warmup_random_seed": str(_SEED_SET.sample_index_rng_seed),
            },
            True,
        ),
        ({"enabled": True}, False),
        ({"enabled": True, "warmup_random_seed": None}, False),
        ({"enabled": True, "warmup_random_seed": False}, False),
        (
            {"enabled": True, "warmup_random_seed": _SEED_SET.scheduler_rng_seed},
            False,
        ),
    ],
    ids=[
        "absent",
        "null",
        "default-disabled",
        "explicitly-disabled",
        "non-boolean-enabled",
        "enabled-matching-integer",
        "enabled-matching-string",
        "enabled-missing-seed",
        "enabled-null-seed",
        "enabled-boolean-seed",
        "enabled-wrong-seed",
    ],
)
def test_warmup_seed_is_required_only_for_enabled_warmup(warmup, expected):
    assert (
        _runtime_seeds_match(
            _point_config(_SEED_SET),
            _client_config(_SEED_SET, warmup=warmup),
            _SEED_SET,
        )
        is expected
    )


@pytest.mark.parametrize("client_config", [{}, {"settings": None}, {"settings": {}}])
def test_present_evidence_less_actual_config_has_no_legacy_fallback(client_config):
    assert not _runtime_seeds_match(_point_config(_SEED_SET), client_config, _SEED_SET)


def test_real_client_config_seed_mismatch_reaches_public_validation(tmp_path):
    client = _client_config(_SEED_SET)
    client["settings"]["runtime"]["dataloader_random_seed"] += 1
    pareto = _pareto(tmp_path, client_config=client)

    assert pareto.seed_runtime_mismatch_points() == (16,), (
        "a config.yaml dataloader seed that disagrees with the declared set "
        "must identify the affected point"
    )


def test_absent_optional_client_config_preserves_legacy_matching(tmp_path):
    pareto = _pareto(tmp_path)

    assert pareto.seed_runtime_mismatch_points() == ()


@pytest.mark.parametrize(
    ("client_config", "raw_client_config"),
    [({}, None), (None, "{"), (None, "[]")],
    ids=["empty-document", "invalid-yaml", "non-mapping"],
)
def test_present_unreadable_client_config_is_missing_actual_evidence(
    tmp_path, client_config, raw_client_config
):
    pareto = _pareto(
        tmp_path,
        client_config=client_config,
        raw_client_config=raw_client_config,
    )

    assert pareto.seed_runtime_mismatch_points() == (16,)


def test_frame_classified_profile_skips_token_runtime_seed_checks(tmp_path):
    pareto = _pareto(
        tmp_path,
        model_name="video",
        models={"video": {"frames_per_sample": 81}},
        summary_extra={
            "qps": 1.0,
            "n_samples_completed": 1,
            "n_samples_failed": 0,
        },
        point_config={"runtime_settings": {"load_pattern": "concurrency"}},
        client_config={},
    )

    assert not pareto.token_output()
    assert pareto.seed_runtime_mismatch_points() == ()


@pytest.mark.parametrize(
    ("client_config", "declared_pattern", "expected"),
    [
        (
            {"settings": {"load_pattern": {"type": "concurrency"}}},
            "max_throughput",
            "concurrency",
        ),
        (
            {"settings": {"load_pattern": {"type": "max_throughput"}}},
            "concurrency",
            "max_throughput",
        ),
        (None, "agentic_inference", "agentic_inference"),
        ({}, "agentic_inference", "agentic_inference"),
        (None, _OMITTED, "concurrency"),
    ],
    ids=[
        "resolved-concurrency-overrides-declaration",
        "resolved-max-throughput-overrides-declaration",
        "absent-client-uses-declaration",
        "config-without-load-pattern-uses-declaration",
        "missing-load-pattern-uses-default",
    ],
)
def test_point_load_pattern_prefers_resolved_client_value(
    tmp_path, client_config, declared_pattern, expected
):
    declared = (
        {} if declared_pattern is _OMITTED else {"load_pattern": declared_pattern}
    )
    run_dir = write_run(
        tmp_path / "run",
        Run(
            config_extra={"runtime_settings": declared},
            client_config=client_config,
        ),
    )

    point = Point.from_node(Node(RuleScopes.POINT, run_dir))

    assert point.load_pattern == expected
