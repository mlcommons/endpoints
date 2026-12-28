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

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_POLICY_PATH = Path("src/inference_endpoint/config/policies")


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.stdout.strip()


def _commit(repo: Path, message: str) -> None:
    _git(
        repo,
        "-c",
        "user.name=Test User",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-m",
        message,
    )


@pytest.mark.unit
def test_image_build_refuses_a_source_archive_nested_in_another_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exported script cannot operate on an enclosing, unrelated checkout."""
    outer = tmp_path / "outer"
    outer.mkdir()
    _git(outer, "init", "-b", "main")
    scripts = outer / "archive" / "scripts"
    scripts.mkdir(parents=True)
    for filename in ("push_docker_image.sh", "lib_registry.sh"):
        shutil.copy2(_PROJECT_ROOT / "scripts" / filename, scripts / filename)

    stub = tmp_path / "stub"
    stub.mkdir()
    docker = stub / "docker"
    docker.write_text('#!/usr/bin/env bash\ntouch "$DOCKER_MARKER"\nexit 99\n')
    docker.chmod(0o755)
    marker = tmp_path / "docker-called"
    monkeypatch.setenv("DOCKER_MARKER", str(marker))
    monkeypatch.setenv("PATH", f"{stub}{os.pathsep}{os.environ['PATH']}")

    result = subprocess.run(
        ["bash", str(scripts / "push_docker_image.sh"), "--no-push"],
        cwd=outer / "archive",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1
    assert "run this script from the root of its git checkout" in result.stderr
    assert not marker.exists()


@pytest.mark.unit
def test_image_build_materializes_selected_policy_and_restores_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ref build uses its policy pin and restores the original pin afterward."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.delenv("GIT_DIR", raising=False)
    monkeypatch.delenv("GIT_WORK_TREE", raising=False)

    policy = tmp_path / "policy"
    policy.mkdir()
    _git(policy, "init", "-b", "main")
    manifest = policy / "seedset.yaml"
    manifest.write_text("policy: original\n")
    _git(policy, "add", "seedset.yaml")
    _commit(policy, "Original policy")
    original_policy_sha = _git(policy, "rev-parse", "HEAD")
    manifest.write_text("policy: selected\n")
    _git(policy, "add", "seedset.yaml")
    _commit(policy, "Selected policy")
    selected_policy_sha = _git(policy, "rev-parse", "HEAD")

    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    for filename in ("push_docker_image.sh", "lib_registry.sh"):
        shutil.copy2(_PROJECT_ROOT / "scripts" / filename, scripts / filename)
    _git(repo, "add", "scripts")
    _commit(repo, "Image scripts")

    _git(repo, "submodule", "add", str(policy), str(_POLICY_PATH))
    policy_checkout = repo / _POLICY_PATH
    _git(policy_checkout, "checkout", "--quiet", original_policy_sha)
    _git(repo, "add", ".gitmodules", str(_POLICY_PATH))
    _commit(repo, "Original image input")

    _git(repo, "checkout", "--quiet", "-b", "selected")
    _git(policy_checkout, "checkout", "--quiet", selected_policy_sha)
    _git(repo, "add", str(_POLICY_PATH))
    _commit(repo, "Selected image input")
    _git(repo, "checkout", "--quiet", "main")
    _git(repo, "submodule", "update", "--init", "--recursive")

    capture = tmp_path / "capture"
    capture.mkdir()
    stub = tmp_path / "stub"
    stub.mkdir()
    docker = stub / "docker"
    docker.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
case "${1:-} ${2:-}" in
    "buildx version" | "buildx inspect") exit 0 ;;
    "buildx build")
        git -C src/inference_endpoint/config/policies rev-parse HEAD \
            > "$CAPTURE_DIR/built-policy-sha"
        cp src/inference_endpoint/config/policies/seedset.yaml \
            "$CAPTURE_DIR/built-seedset.yaml"
        ;;
    *) printf 'unexpected docker invocation: %s\n' "$*" >&2; exit 1 ;;
esac
"""
    )
    docker.chmod(0o755)
    monkeypatch.setenv("CAPTURE_DIR", str(capture))
    monkeypatch.setenv("PATH", f"{stub}{os.pathsep}{os.environ['PATH']}")

    result = subprocess.run(
        [
            "bash",
            str(scripts / "push_docker_image.sh"),
            "--ref",
            "selected",
            "--no-push",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (capture / "built-policy-sha").read_text().strip() == selected_policy_sha
    assert (capture / "built-seedset.yaml").read_text() == "policy: selected\n"
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert _git(policy_checkout, "rev-parse", "HEAD") == original_policy_sha
    assert (policy_checkout / "seedset.yaml").read_text() == "policy: original\n"
