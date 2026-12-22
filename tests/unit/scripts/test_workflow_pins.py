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

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_WORKFLOWS = Path(__file__).resolve().parents[3] / ".github" / "workflows"


def read(name: str) -> str:
    return (_WORKFLOWS / name).read_text()


def all_uses(workflow: dict) -> Iterator[str]:
    for job in workflow["jobs"].values():
        if "uses" in job:
            yield job["uses"]
        for step in job.get("steps", []):
            if "uses" in step:
                yield step["uses"]


@pytest.mark.parametrize("wf", ["release.yml", "publish-image.yml"])
def test_actions_pinned_to_full_sha(wf):
    uses = list(all_uses(yaml.safe_load(read(wf))))
    assert uses
    for ref in uses:
        assert ref.startswith("./") or re.fullmatch(
            r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", ref
        ), ref


def test_release_workflow_shape():
    wf = yaml.safe_load(read("release.yml"))
    assert wf[True]["push"]["tags"] == ["v*"]  # PyYAML reads `on:` as True
    assert wf["permissions"] == {"contents": "read"}
    assert wf["jobs"]["image"]["permissions"]["packages"] == "write"
    assert "packages" not in wf["jobs"]["check"].get("permissions", {})
    assert wf["jobs"]["image"]["uses"] == "./.github/workflows/publish-image.yml"


def test_publish_image_is_callable_with_dispatch_defaults():
    on = yaml.safe_load(read("publish-image.yml"))[True]
    called = on["workflow_call"]["inputs"]
    dispatched = on["workflow_dispatch"]["inputs"]
    assert set(called) == set(dispatched)
    for name, spec in called.items():
        assert spec["type"] == "string"
        assert spec.get("default", "") == dispatched[name].get("default", "")


def test_test_workflow_build_job_fetches_tags():
    build = yaml.safe_load(read("test.yml"))["jobs"]["build"]
    assert build["steps"][0]["with"]["fetch-depth"] == 0
