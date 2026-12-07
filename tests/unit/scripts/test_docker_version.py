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

import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
DOCKERFILE = _REPO_ROOT / "scripts" / "Dockerfile.dev"
PUSH_SCRIPT = _REPO_ROOT / "scripts" / "push_docker_image.sh"
PUBLISH_WF = _REPO_ROOT / ".github" / "workflows" / "publish-image.yml"
PYPROJECT = _REPO_ROOT / "pyproject.toml"


def build_system_requires() -> list[str]:
    with PYPROJECT.open("rb") as f:
        return tomllib.load(f)["build-system"]["requires"]


def index_of(lines: list[str], needle: str, start: int = 0) -> int:
    for i in range(start, len(lines)):
        if needle in lines[i]:
            return i
    raise AssertionError(f"{needle!r} not found at or after line {start}")


def test_dockerfile_pretends_version_after_dependency_layer():
    lines = DOCKERFILE.read_text().splitlines()
    deps = index_of(lines, "uv sync --frozen --no-install-project")
    arg = index_of(lines, "ARG VERSION=0+unknown")
    env = index_of(
        lines,
        "ENV SETUPTOOLS_SCM_PRETEND_VERSION_FOR_INFERENCE_ENDPOINT=${VERSION}",
    )
    copy_build_files = index_of(lines, "setup.py setup.cfg MANIFEST.in", start=deps + 1)
    project = index_of(lines, "uv sync --frozen --extra dev", start=deps + 1)
    assert deps < arg < env < project
    assert deps < copy_build_files < project


def test_push_script_passes_pinned_version():
    text = PUSH_SCRIPT.read_text()
    assert '--build-arg "VERSION=${VERSION_VALUE}"' in text
    pins = [
        pin
        for pin in build_system_requires()
        if pin.startswith(("setuptools-scm", "vcs-versioning"))
    ]
    assert len(pins) == 2
    for pin in pins:
        assert pin in text


def test_publish_workflow_installs_pinned_uv():
    assert (
        "astral-sh/setup-uv@e58605a9b6da7c637471fab8847a5e5a6b8df081"
        in PUBLISH_WF.read_text()
    )
