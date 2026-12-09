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

"""Packaging: the built version comes from release tags (setuptools-scm)."""

import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pytest
from inference_endpoint.utils import version as version_mod

from tests.test_helpers import git, hermetic_git_env

pytestmark = pytest.mark.integration

if shutil.which("uv") is None:
    pytest.skip("uv not available", allow_module_level=True)

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_INPUTS = (
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "MANIFEST.in",
    "README.md",
    "src/",
)
TAG, LAUNCH = "v2026.12.0.0", "v1.0.0-launch"
EGG_INFO = "inference_endpoint.egg-info"
PRETEND_VAR = "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_INFERENCE_ENDPOINT"

_build_cache: dict[tuple[Path, str, bool, str | None], Path] = {}


def _build_input_files() -> list[str]:
    """Tracked and untracked-not-ignored files under the build inputs."""
    out = subprocess.run(
        [
            "git",
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            *BUILD_INPUTS,
        ],
        cwd=REPO_ROOT,
        env=hermetic_git_env(),
        capture_output=True,
        check=True,
    ).stdout
    rels = (p.decode() for p in out.split(b"\0") if p)
    return [rel for rel in rels if (REPO_ROOT / rel).is_file()]


@pytest.fixture(scope="module")
def build_tree(tmp_path_factory) -> Path:
    """A git repo holding a copy of the build inputs, tagged ``TAG`` then ``LAUNCH``."""
    tree = tmp_path_factory.mktemp("build_tree")
    for rel in _build_input_files():
        target = tree / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, target)
    git("init", "-q", "-b", "main", cwd=tree)
    git("add", "-A", cwd=tree)
    git("commit", "-q", "-m", "init", cwd=tree)
    git("tag", "-a", TAG, "-m", TAG, cwd=tree)
    git("commit", "-q", "--allow-empty", "-m", "launch", cwd=tree)
    git("tag", "-a", LAUNCH, "-m", LAUNCH, cwd=tree)
    return tree


def copy_without_git(tree: Path, dest_root: Path, *, egg_info: bool = False) -> Path:
    """Copy the tree's tracked files only: no ``.git`` and no build artifacts.

    ``egg_info`` also copies the root egg-info an earlier build left behind, as
    ``rsync --exclude .git`` or ``cp -r`` of a built checkout does.
    """
    dest = dest_root / "plain"
    for rel in git("ls-files", cwd=tree).splitlines():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tree / rel, target)
    if egg_info:
        shutil.copytree(tree / EGG_INFO, dest / EGG_INFO)
    return dest


def build(
    tree: Path, *, ref: str, wheel_only: bool, pretend: str | None = None
) -> Path:
    key = (tree, ref, wheel_only, pretend)
    if key not in _build_cache:
        if (tree / ".git").exists():
            git("checkout", "-q", "--detach", ref, cwd=tree)
        out = Path(tempfile.mkdtemp(prefix="dist", dir=tree.parent))
        cmd = ["uv", "build", "--out-dir", str(out)]
        if wheel_only:
            cmd.append("--wheel")
        env = hermetic_git_env()
        if pretend is not None:
            env[PRETEND_VAR] = pretend
        subprocess.run(
            cmd,
            cwd=tree,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        # uv drops a .gitignore into the output directory; only artifacts remain.
        (out / ".gitignore").unlink(missing_ok=True)
        _build_cache[key] = out
    return _build_cache[key]


def only_wheel(dist: Path) -> Path:
    (wheel,) = dist.glob("*.whl")
    return wheel


def wheel_names(wheel: Path) -> set[str]:
    """Member names, without the version-named ``.dist-info`` directory."""
    with zipfile.ZipFile(wheel) as zf:
        return {n for n in zf.namelist() if ".dist-info/" not in n}


def read_version_module(wheel: Path) -> dict[str, object]:
    with zipfile.ZipFile(wheel) as zf:
        source = zf.read("inference_endpoint/_version.py").decode()
    namespace: dict[str, object] = {}
    exec(compile(source, "_version.py", "exec"), namespace)
    return namespace


def test_tag_builds_tag_version(build_tree):
    names = sorted(
        p.name for p in build(build_tree, ref=TAG, wheel_only=False).iterdir()
    )
    assert names == [
        "inference_endpoint-2026.12.0.0-py3-none-any.whl",
        "inference_endpoint-2026.12.0.0.tar.gz",
    ]


@pytest.mark.parametrize("wheel_only", [False, True], ids=["sdist-wheel", "direct"])
def test_wheel_bakes_commit(build_tree, wheel_only):
    info = read_version_module(
        only_wheel(build(build_tree, ref=TAG, wheel_only=wheel_only))
    )
    assert info["__version__"] == "2026.12.0.0"
    assert info["__commit_id__"] == "g" + git(
        "rev-parse", f"{TAG}^{{commit}}", cwd=build_tree
    )
    assert info["__dirty__"] is False


@pytest.mark.parametrize("wheel_only", [False, True], ids=["sdist-wheel", "direct"])
def test_wheel_excludes_isolated_code(build_tree, wheel_only):
    names = wheel_names(only_wheel(build(build_tree, ref=TAG, wheel_only=wheel_only)))
    assert "inference_endpoint/evaluation/livecodebench/_server.py" not in names
    assert not any(
        "/evaluation/legacy_mlperf_deepseek_r1/" in n
        or "/evaluation/swebench_service/" in n
        for n in names
    )
    assert "inference_endpoint/_version.py" in names


def test_launch_tag_is_ignored(build_tree):
    wheel = only_wheel(build(build_tree, ref=LAUNCH, wheel_only=True))
    assert wheel.name.startswith("inference_endpoint-2026.12.0.1.dev1+g")


def test_tree_without_git_reports_unknown_with_same_files(build_tree, tmp_path):
    with_git = only_wheel(build(build_tree, ref=TAG, wheel_only=True))
    plain = only_wheel(
        build(copy_without_git(build_tree, tmp_path), ref=TAG, wheel_only=True)
    )
    assert plain.name == "inference_endpoint-0+unknown-py3-none-any.whl"
    assert wheel_names(plain) == wheel_names(with_git)


def stale_copy(build_tree: Path, dest_root: Path) -> Path:
    """A git-less copy carrying the egg-info of an earlier build of a tagged commit."""
    build(build_tree, ref=TAG, wheel_only=True)
    stale = copy_without_git(build_tree, dest_root, egg_info=True)
    recorded = json.loads((stale / EGG_INFO / "scm_version.json").read_text())
    assert recorded["node"].startswith("g")
    return stale


@pytest.mark.parametrize("wheel_only", [False, True], ids=["sdist-wheel", "direct"])
def test_tree_without_git_ignores_stale_egg_info(build_tree, tmp_path, wheel_only):
    stale = stale_copy(build_tree, tmp_path)
    wheel = only_wheel(build(stale, ref=TAG, wheel_only=wheel_only))
    assert wheel.name == "inference_endpoint-0+unknown-py3-none-any.whl"
    info = read_version_module(wheel)
    assert info["__version__"] == "0+unknown"
    assert info["__commit_id__"] is None


def test_pretend_version_wins_over_stale_egg_info(build_tree, tmp_path):
    """The image build sets the version through the environment."""
    stale = stale_copy(build_tree, tmp_path)
    wheel = only_wheel(build(stale, ref=TAG, wheel_only=True, pretend="2026.12.0.3"))
    assert wheel.name == "inference_endpoint-2026.12.0.3-py3-none-any.whl"
    assert read_version_module(wheel)["__commit_id__"] is None


def scm_version(tree: Path) -> str:
    """The version the pinned setuptools-scm computes for ``tree``."""
    return subprocess.run(
        [
            "uvx",
            "--from",
            "setuptools-scm==10.3.4",
            "--with",
            "vcs-versioning==2.6.0",
            "python",
            "-m",
            "setuptools_scm",
        ],
        cwd=tree,
        env=hermetic_git_env(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.mark.parametrize("ref", [TAG, LAUNCH], ids=["tag", "past-tag"])
def test_live_version_matches_setuptools_scm(build_tree, monkeypatch, ref):
    git("checkout", "-q", "--detach", ref, cwd=build_tree)
    monkeypatch.setattr(version_mod, "_REPO_ROOT", build_tree.resolve())
    assert version_mod.get_git_version() == scm_version(build_tree)


@pytest.mark.parametrize("dirty", [False, True], ids=["clean", "dirty"])
def test_live_version_matches_setuptools_scm_without_tags(tmp_path, monkeypatch, dirty):
    tree = tmp_path / "untagged"
    source = tree / "src/inference_endpoint/mod.py"
    source.parent.mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "pyproject.toml", tree / "pyproject.toml")
    source.write_text("x = 1\n")
    git("init", "-q", "-b", "main", cwd=tree)
    git("add", "-A", cwd=tree)
    git("commit", "-q", "-m", "init", cwd=tree)
    git("commit", "-q", "--allow-empty", "-m", "second", cwd=tree)
    if dirty:
        source.write_text("x = 2\n")
    monkeypatch.setattr(version_mod, "_REPO_ROOT", tree.resolve())
    assert version_mod.get_git_version() == scm_version(tree)
