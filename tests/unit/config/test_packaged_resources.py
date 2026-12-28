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

import shutil
import stat
import subprocess
import zipfile
from pathlib import Path

import pytest
from inference_endpoint.config.seed_policy import POLICY_MANIFEST_PATH

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_COHORT_ROOT = _PROJECT_ROOT / "src" / "inference_endpoint/config/cohorts"
_COHORT_DIRS = tuple(sorted(_COHORT_ROOT.glob("*/cohort.yaml")))
_COHORT_FILES = (
    "cohort.yaml",
    "pareto.yaml",
    "point.yaml",
    "system.yaml",
    "valid_refs.yaml",
    "ruleset/datasets.yaml",
    "ruleset/models.yaml",
)


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is required to build wheels")
@pytest.mark.unit
def test_wheel_packages_the_exact_seed_and_cohort_data(tmp_path: Path) -> None:
    """The wheel carries every static validation file as a regular file."""
    assert _COHORT_DIRS
    result = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    wheels = tuple(tmp_path.glob("*.whl"))
    assert len(wheels) == 1

    expected = {"inference_endpoint/config/policies/seedset.yaml": POLICY_MANIFEST_PATH}
    for manifest in _COHORT_DIRS:
        cohort_dir = manifest.parent
        for filename in _COHORT_FILES:
            member = f"inference_endpoint/config/cohorts/{cohort_dir.name}/{filename}"
            expected[member] = cohort_dir / filename

    with zipfile.ZipFile(wheels[0]) as package:
        policy_prefix = "inference_endpoint/config/policies/"
        policy_payload = {
            name
            for name in package.namelist()
            if name.startswith(policy_prefix) and not name.endswith("/")
        }
        assert policy_payload == {"inference_endpoint/config/policies/seedset.yaml"}
        for member, source in expected.items():
            info = package.getinfo(member)
            assert stat.S_ISREG(info.external_attr >> 16), member
            assert package.read(member) == source.read_bytes(), member
