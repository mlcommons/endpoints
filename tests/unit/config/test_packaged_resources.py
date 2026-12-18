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

"""Verify that validation's static policy and cohort data ship in the wheel."""

import subprocess
import zipfile
from pathlib import Path

import pytest
from inference_endpoint.config.seed_policy import POLICY_MANIFEST_PATH

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_COHORT_IDS = ("2026-10-C1", "2026-11-C0", "2026-11-C1", "2026-12-C0")
_COHORT_FILES = (
    "cohort.yaml",
    "pareto.yaml",
    "point.yaml",
    "system.yaml",
    "valid_refs.yaml",
    "ruleset/datasets.yaml",
    "ruleset/models.yaml",
)


@pytest.mark.unit
def test_wheel_packages_the_exact_seed_and_cohort_data(tmp_path: Path) -> None:
    """The wheel contains every static validation file without modifying it."""
    result = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    wheels = tuple(tmp_path.glob("*.whl"))
    assert len(wheels) == 1

    with zipfile.ZipFile(wheels[0]) as package:
        policy_member = "inference_endpoint/config/policies/seedset.yaml"
        assert package.read(policy_member) == POLICY_MANIFEST_PATH.read_bytes()
        for cohort_id in _COHORT_IDS:
            cohort_dir = (
                _PROJECT_ROOT / "src" / "inference_endpoint/config/cohorts" / cohort_id
            )
            for filename in _COHORT_FILES:
                member = f"inference_endpoint/config/cohorts/{cohort_id}/{filename}"
                assert package.read(member) == (cohort_dir / filename).read_bytes()
