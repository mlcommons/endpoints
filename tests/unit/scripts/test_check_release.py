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

import importlib.util
import os
import sys
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.test_helpers import git, hermetic_git_env

pytestmark = pytest.mark.unit

_SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
_SERVER = "inference_endpoint/evaluation/livecodebench/_server.py"


def _load(name: str):
    """Load scripts/<name>.py as a module (scripts are not a package)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rt = _load("release_tag")
cr = _load("check_release")


@pytest.fixture(autouse=True)
def hermetic_process_env(monkeypatch):
    monkeypatch.setattr(os, "environ", hermetic_git_env())


def fake_dist(
    directory: Path,
    version: str,
    commit: str,
    *,
    dirty: bool = False,
    server: bool = False,
    extra: str | None = None,
    wheel_version: str | None = None,
) -> Path:
    """Write an sdist stub and a wheel whose ``_version.py`` carries the given facts."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"inference_endpoint-{version}.tar.gz").write_bytes(b"")
    (directory / ".gitignore").write_text("*\n")  # as written by `uv build`
    version_py = (
        f"__version__ = {(wheel_version or version)!r}\n"
        f"__commit_id__ = {'g' + commit!r}\n"
        f"__dirty__ = {dirty!r}\n"
    )
    wheel = directory / f"inference_endpoint-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as zf:
        zf.writestr("inference_endpoint/_version.py", version_py)
        if server:
            zf.writestr(_SERVER, "")
    if extra:
        (directory / extra).write_bytes(b"")
    return directory


def commit(repo: Path, name: str) -> str:
    (repo / name).write_text(name)
    git("add", name, cwd=repo)
    git("commit", "-m", name, cwd=repo)
    return git("rev-parse", "HEAD", cwd=repo)


def tag(repo: Path, name: str, rev: str, *, annotated: bool = True) -> None:
    if annotated:
        git("tag", "-a", name, rev, "-m", name, cwd=repo)
    else:
        git("tag", name, rev, cwd=repo)


@dataclass
class Released:
    """Work repo whose ``origin`` holds ``main`` and ``release/2026-12-C0``.

    ``v2026.12.0.0`` sits on ``main`` (``c1``) and ``v2026.12.0.1`` on the
    release branch (``c2``); ``main`` has moved on to ``c3``.
    """

    repo: Path
    tmp: Path
    c1: str
    c2: str
    c3: str

    def sha(self, rev: str) -> str:
        return git("rev-parse", f"{rev}^{{commit}}", cwd=self.repo)

    def dist(self, name: str, **kwargs) -> Path:
        return fake_dist(
            self.tmp / f"dist-{name}", name.removeprefix("v"), self.sha(name), **kwargs
        )

    def push(self) -> None:
        git("push", "origin", "--all", cwd=self.repo)


@pytest.fixture
def released(tmp_path) -> Released:
    repo = tmp_path / "repo"
    repo.mkdir()
    git("init", "-b", "main", cwd=repo)
    c1 = commit(repo, "c1")
    tag(repo, "v2026.12.0.0", c1)
    git("checkout", "-b", "release/2026-12-C0", cwd=repo)
    c2 = commit(repo, "c2")
    tag(repo, "v2026.12.0.1", c2)
    git("checkout", "main", cwd=repo)
    c3 = commit(repo, "c3")
    origin = tmp_path / "origin.git"
    git("init", "--bare", "-b", "main", str(origin), cwd=tmp_path)
    git("remote", "add", "origin", str(origin), cwd=repo)
    git("push", "origin", "--all", cwd=repo)
    return Released(repo, tmp_path, c1, c2, c3)


Mutation = Callable[[Released], tuple[str, Path]]


def tag_v2027_01_0_0(r: Released):
    return "v2027.01.0.0", r.dist("v2026.12.0.0")


def extra_dist_file(r: Released):
    return "v2026.12.0.0", r.dist("v2026.12.0.0", extra="stray.txt")


def wrong_version_in_wheel(r: Released):
    return "v2026.12.0.0", r.dist("v2026.12.0.0", wheel_version="2026.12.0.0.dev1")


def wrong_commit_in_wheel(r: Released):
    return "v2026.12.0.0", fake_dist(r.tmp / "d", "2026.12.0.0", r.c3)


def dirty_wheel(r: Released):
    return "v2026.12.0.0", r.dist("v2026.12.0.0", dirty=True)


def wheel_with_server(r: Released):
    return "v2026.12.0.0", r.dist("v2026.12.0.0", server=True)


def second_release_tag_on_commit(r: Released):
    tag(r.repo, "v0.9", r.c1, annotated=False)
    return "v2026.12.0.0", r.dist("v2026.12.0.0")


def dot_zero_off_main(r: Released):
    git("checkout", "-b", "side", r.c3, cwd=r.repo)
    side = commit(r.repo, "side")
    tag(r.repo, "v2027.1.0.0", side)
    return "v2027.1.0.0", r.dist("v2027.1.0.0")


def dot_zero_older_cohort(r: Released):
    tag(r.repo, "v2026.11.1.0", r.c3)
    return "v2026.11.1.0", r.dist("v2026.11.1.0")


def fix_off_release_branch(r: Released):
    git("checkout", "-b", "side", r.c2, cwd=r.repo)
    side = commit(r.repo, "side")
    tag(r.repo, "v2026.12.0.2", side)
    return "v2026.12.0.2", r.dist("v2026.12.0.2")


def fix_not_from_dot_zero(r: Released):
    tag(r.repo, "v2026.12.1.0", r.c3)
    git("checkout", "-b", "release/2026-12-C1", r.c1, cwd=r.repo)
    fix = commit(r.repo, "fix")
    r.push()
    tag(r.repo, "v2026.12.1.1", fix)
    return "v2026.12.1.1", r.dist("v2026.12.1.1")


def fix_not_above_existing(r: Released):
    git("checkout", "release/2026-12-C0", cwd=r.repo)
    newer = commit(r.repo, "newer")
    r.push()
    tag(r.repo, "v2026.12.0.2", newer)
    return "v2026.12.0.1", r.dist("v2026.12.0.1")


def test_accepts_new_cohort_release(released):
    dist = released.dist("v2026.12.0.0")
    assert cr.check_release(released.repo, "v2026.12.0.0", dist) == []


def test_accepts_later_release(released):
    dist = released.dist("v2026.12.0.1")
    assert cr.check_release(released.repo, "v2026.12.0.1", dist) == []


def test_dist_ignores_dotfiles_but_not_other_extras(released):
    dist = released.dist("v2026.12.0.0")
    assert (dist / ".gitignore").exists()
    assert cr.check_release(released.repo, "v2026.12.0.0", dist) == []
    (dist / "stray.txt").write_bytes(b"")
    assert any(
        "dist" in f for f in cr.check_release(released.repo, "v2026.12.0.0", dist)
    )


def test_remote_name_is_configurable(released):
    git("remote", "rename", "origin", "upstream", cwd=released.repo)
    dist = released.dist("v2026.12.0.0")
    assert (
        cr.check_release(released.repo, "v2026.12.0.0", dist, remote="upstream") == []
    )
    assert any(
        "not on main" in f
        for f in cr.check_release(released.repo, "v2026.12.0.0", dist)
    )


@pytest.mark.parametrize(
    ("mutate", "keyword"),
    [
        (tag_v2027_01_0_0, "not a CalVer tag"),
        (extra_dist_file, "dist"),
        (wrong_version_in_wheel, "_version.py"),
        (wrong_commit_in_wheel, "_version.py"),
        (dirty_wheel, "_version.py"),
        (wheel_with_server, "_server.py"),
        (second_release_tag_on_commit, "also carries"),
        (dot_zero_off_main, "not on main"),
        (dot_zero_older_cohort, "not newer"),
        (fix_off_release_branch, "not on release/"),
        (fix_not_from_dot_zero, "does not descend"),
        (fix_not_above_existing, "not above"),
    ],
)
def test_rejects(released, mutate: Mutation, keyword):
    tag_name, dist = mutate(released)
    failures = cr.check_release(released.repo, tag_name, dist)
    assert any(keyword in f for f in failures), failures


def test_main_exit_codes(released, capsys):
    dist = released.dist("v2026.12.0.0")
    repo = ["--repo", str(released.repo)]
    assert cr.main(["v2026.12.0.0", str(dist), *repo]) == 0
    assert capsys.readouterr().out.splitlines() == ["ok: v2026.12.0.0"]

    bad = released.dist("v2026.12.0.1", dirty=True, server=True)
    assert cr.main(["v2026.12.0.1", str(bad), *repo]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert len(lines) == 2 and all(line.startswith("error: ") for line in lines)
