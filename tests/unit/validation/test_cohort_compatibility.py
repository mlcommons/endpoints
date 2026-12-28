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

"""Compatibility contracts shared by the packaged validation cohorts."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from inference_endpoint.validation.__main__ import main
from inference_endpoint.validation.check import Cohort
from inference_endpoint.validation.refs import RefTable
from inference_endpoint.validation.submission import Submission

from tests.unit.validation.test_shipped_cohort_golden import (
    COHORT,
    COHORT_ROOT,
    MODEL,
    PACKAGED_COHORT_IDS,
    SYSTEM,
    T2V_REFERENCE,
    _build_upload,
    _to_t2v,
)

_PARALLELISM_FIELDS = (
    "tensor_parallel",
    "pipeline_parallel",
    "expert_parallel",
    "data_parallel",
)
_STEADY_STATE_STATUSES = (
    "windowable",
    "insufficient duration",
    "insufficient passes",
    "partial dataset",
    "insufficient_duration",
    "insufficient_passes",
    "partial_dataset",
)


def _edit_point(path: Path, edit: Callable[[dict[str, Any]], None]) -> None:
    point = yaml.safe_load(path.read_text(encoding="utf-8"))
    edit(point)
    path.write_text(yaml.safe_dump(point, sort_keys=True), encoding="utf-8")


@pytest.mark.unit
@pytest.mark.parametrize("cohort_id", PACKAGED_COHORT_IDS)
@pytest.mark.parametrize("field", _PARALLELISM_FIELDS)
def test_explicit_null_parallelism_is_accepted(cohort_id, field):
    refs = RefTable.from_yaml(COHORT_ROOT / cohort_id / "valid_refs.yaml")

    assert refs.validate_values("point", {"system_desc": {field: None}}) == ()


@pytest.mark.unit
@pytest.mark.parametrize("cohort_id", PACKAGED_COHORT_IDS)
@pytest.mark.parametrize("status", _STEADY_STATE_STATUSES)
def test_policy_and_legacy_steady_state_spellings_are_accepted(cohort_id, status):
    refs = RefTable.from_yaml(COHORT_ROOT / cohort_id / "valid_refs.yaml")

    assert (
        refs.validate_values("point", {"config": {"steady_state": {"status": status}}})
        == ()
    )


@pytest.mark.unit
@pytest.mark.parametrize("cohort_id", PACKAGED_COHORT_IDS)
@pytest.mark.parametrize("load_pattern", ["poisson", "max_throughput"])
def test_non_offline_points_reject_paced_and_offline_patterns(
    tmp_path, capsys, cohort_id, load_pattern
):
    root = tmp_path / "upload"
    _build_upload(root, target_cohort=cohort_id)
    point_path = root / "results" / SYSTEM / MODEL / "r8" / "point.yaml"
    _edit_point(
        point_path,
        lambda point: point["runtime_settings"].update(load_pattern=load_pattern),
    )

    assert main([str(COHORT_ROOT / cohort_id), str(root)]) == 1
    assert "FAIL point_non_offline_load_pattern" in capsys.readouterr().out


@pytest.mark.unit
def test_client_runtime_poisson_conflicts_with_declared_concurrency(tmp_path, capsys):
    root = tmp_path / "upload"
    _build_upload(root)
    config_path = root / "results" / SYSTEM / MODEL / "r8" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["settings"]["load_pattern"]["type"] = "poisson"
    config_path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")

    assert main([str(COHORT), str(root)]) == 1
    out = capsys.readouterr().out
    assert "FAIL point_non_offline_client_load_pattern" in out
    assert "FAIL point_non_offline_load_pattern " not in out


@pytest.mark.unit
def test_missing_client_config_skips_only_the_client_backed_rule(tmp_path, capsys):
    root = tmp_path / "upload"
    _build_upload(root)
    (root / "results" / SYSTEM / MODEL / "r8" / "config.yaml").unlink()

    main([str(COHORT), str(root)])
    out = capsys.readouterr().out
    assert "point_non_offline_client_load_pattern ran at 6 instance(s)" in out
    assert "FAIL point_non_offline_client_load_pattern" not in out
    assert "FAIL point_non_offline_load_pattern" not in out


@pytest.mark.unit
@pytest.mark.parametrize("cohort_id", PACKAGED_COHORT_IDS)
def test_legacy_load_pattern_omission_defaults_to_concurrency(
    tmp_path, capsys, cohort_id
):
    root = tmp_path / "upload"
    _build_upload(root, target_cohort=cohort_id)
    for point_path in root.glob("results/*/*/r*/point.yaml"):
        point = yaml.safe_load(point_path.read_text(encoding="utf-8"))
        if point.get("offline") == "dedicated":
            continue
        _edit_point(
            point_path,
            lambda point: point["runtime_settings"].pop("load_pattern"),
        )

    main([str(COHORT_ROOT / cohort_id), str(root)])
    out = capsys.readouterr().out
    assert "point_non_offline_load_pattern ran at 7 instance(s)" in out
    assert "point_non_offline_client_load_pattern ran at 7 instance(s)" in out
    assert "FAIL point_non_offline_load_pattern" not in out
    assert "FAIL point_non_offline_client_load_pattern" not in out


@pytest.mark.unit
def test_agentic_load_patterns_are_accepted_for_a_fixed_point(tmp_path, capsys):
    root = tmp_path / "upload"
    _build_upload(root)
    run_dir = root / "results" / SYSTEM / MODEL / "r8"
    _edit_point(
        run_dir / "point.yaml",
        lambda point: point["runtime_settings"].update(
            load_pattern="agentic_inference"
        ),
    )
    config_path = run_dir / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["settings"]["load_pattern"]["type"] = "agentic_inference"
    config_path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")

    main([str(COHORT), str(root)])
    out = capsys.readouterr().out
    assert "point_non_offline_load_pattern ran at 7 instance(s)" in out
    assert "point_non_offline_client_load_pattern ran at 7 instance(s)" in out
    assert "FAIL point_non_offline_load_pattern" not in out
    assert "FAIL point_non_offline_client_load_pattern" not in out


@pytest.mark.unit
def test_video_points_skip_the_token_load_pattern_rule(tmp_path, capsys):
    root = tmp_path / "upload"
    _build_upload(root)
    _to_t2v(root, score=T2V_REFERENCE)
    for point_path in root.glob("results/*/*/r*/point.yaml"):
        point = yaml.safe_load(point_path.read_text(encoding="utf-8"))
        if point.get("offline") == "dedicated":
            continue
        _edit_point(
            point_path,
            lambda point: point["runtime_settings"].update(load_pattern="poisson"),
        )

    assert main([str(COHORT), str(root)]) == 0
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "NEVER-RAN point_non_offline_load_pattern" in output
    assert "NEVER-RAN point_non_offline_client_load_pattern" in output


@pytest.mark.unit
def test_video_points_do_not_require_token_runtime_seed_evidence(tmp_path):
    root = tmp_path / "upload"
    _build_upload(root)
    _to_t2v(root, score=T2V_REFERENCE)
    for point_path in root.glob("results/*/*/r*/point.yaml"):
        _edit_point(
            point_path,
            lambda point: point["runtime_settings"].pop("runtime"),
        )
        (point_path.parent / "config.yaml").unlink()

    cohort = Cohort.from_directory(COHORT)
    submission = Submission.from_directory(root, ruleset=cohort.catalog())
    assert submission.refused == ()
    assert len(submission.paretos) == 1
    pareto = submission.paretos[0]
    assert not pareto.token_output()
    assert pareto.seed_runtime_mismatch_points() == ()
