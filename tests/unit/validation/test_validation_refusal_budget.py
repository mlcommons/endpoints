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

"""Submission-local artifact budget regressions using real upload trees."""

import json
from pathlib import Path

import pytest
from submission_helpers import Run, write_run

import inference_endpoint.validation.tree as tree_module
from inference_endpoint.validation.check import Check, Cohort
from inference_endpoint.validation.runner import Finding, submission_verdicts
from inference_endpoint.validation.submission import Submission

_RUN_FILES = ("point.yaml", "system_desc.json", "result_summary.json")


def _point_artifact_bytes(run_dir: Path) -> int:
    """Return the exact bytes charged for one helper-written point."""
    return sum((run_dir / name).stat().st_size for name in _RUN_FILES)


def _literal_check() -> Check:
    """Build one mandatory point check that holds on every judged point."""
    return Check.model_validate(
        {
            "id": "healthy_point",
            "description": "The judged point remains collectible.",
            "rule": "A pool sibling keeps its own verdict.",
            "severity": "fail",
            "scope": "point",
            "assert_": [{"left": 1, "op": "eq", "right": 1}],
        }
    )


class TestSubmissionArtifactBudget:
    """Per-tuple budgets keep healthy pool siblings collectible."""

    @pytest.mark.unit
    def test_over_budget_tuple_does_not_consume_or_abort_healthy_siblings(
        self, tmp_path, monkeypatch
    ):
        root = tmp_path / "upload"
        run_dirs = {}
        for model in ("good-a", "good-b", "zbig"):
            run_dir = root / "results" / "sys" / model / "r16"
            write_run(run_dir, Run(concurrency=16))
            run_dirs[model] = run_dir
        budget = _point_artifact_bytes(run_dirs["good-a"])
        assert _point_artifact_bytes(run_dirs["good-b"]) == budget
        big_summary = run_dirs["zbig"] / "result_summary.json"
        big_summary.write_text(
            big_summary.read_text(encoding="utf-8") + " " * (budget + 1),
            encoding="utf-8",
        )
        monkeypatch.setattr(tree_module, "_MAX_TREE_BYTES", budget)

        submission = Submission.from_directory(root)
        collected = Finding.collect(Cohort((_literal_check(),)), submission)
        verdicts = {
            verdict.path.name: verdict
            for verdict in submission_verdicts(submission, collected)
        }

        assert len(submission.paretos) == 2
        assert len(collected.findings) == 2
        assert all(
            finding.node_directory.parent.name in {"good-a", "good-b"}
            for finding in collected.findings
        )
        assert verdicts["good-a"].accepted
        assert verdicts["good-b"].accepted
        assert verdicts["good-a"].refusal is None
        assert verdicts["good-b"].refusal is None
        assert "tree budget" in (verdicts["zbig"].refusal or "")

    @pytest.mark.unit
    def test_system_directory_does_not_double_charge_its_shared_artifacts(
        self, tmp_path, monkeypatch
    ):
        root = tmp_path / "system"
        run_dir = root / "model" / "r16"
        write_run(run_dir, Run(concurrency=16))
        system_power = root / "system_power.json"
        system_power.write_text(
            json.dumps({"provisioned_power_kw": 1.0}), encoding="utf-8"
        )
        budget = max(system_power.stat().st_size, _point_artifact_bytes(run_dir))
        monkeypatch.setattr(tree_module, "_MAX_TREE_BYTES", budget)

        submission = Submission.from_directory(root)
        collected = Finding.collect(Cohort((_literal_check(),)), submission)
        verdict = submission_verdicts(submission, collected)[0]

        assert verdict.accepted
        assert verdict.refusal is None
        assert submission.tree.artifacts == {}
