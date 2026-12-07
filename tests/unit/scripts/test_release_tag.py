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
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from tests.test_helpers import git, hermetic_git_env

pytestmark = pytest.mark.unit

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "release_tag.py"


def _load_release_tag():
    """Load scripts/release_tag.py as a module (it is not a package)."""
    if "release_tag" in sys.modules:
        return sys.modules["release_tag"]
    spec = importlib.util.spec_from_file_location("release_tag", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["release_tag"] = module
    spec.loader.exec_module(module)
    return module


rt = _load_release_tag()


@pytest.mark.parametrize(
    ("day", "cohort"),
    [
        (date(2026, 12, 1), "2026-11-C1"),
        (date(2026, 12, 2), "2026-12-C0"),
        (date(2026, 12, 15), "2026-12-C0"),
        (date(2026, 12, 16), "2026-12-C1"),
        (date(2027, 1, 5), "2026-12-C1"),
        (date(2027, 1, 6), "2027-01-C0"),
    ],
)
def test_cohort_for(day, cohort):
    assert str(rt.cohort_for(day)) == cohort


def test_pacific_today_uses_pacific_date():
    now = datetime(2026, 12, 16, 3, 0, tzinfo=UTC)  # Tue 19:00 PT
    assert rt.pacific_today(now) == date(2026, 12, 15)
    assert str(rt.cohort_for(rt.pacific_today(now))) == "2026-12-C0"


def test_cohort_strings():
    c = rt.Cohort.parse("2027-01-C1")
    assert (c, str(c), c.branch, c.tag(0)) == (
        rt.Cohort(2027, 1, 1),
        "2027-01-C1",
        "release/2027-01-C1",
        "v2027.1.1.0",
    )
    assert rt.Cohort.from_branch("release/2027-01-C1") == c
    assert rt.Cohort.from_branch("release/v0.5") is None
    assert rt.Cohort(2026, 12, 1) > rt.Cohort(2026, 12, 0) > rt.Cohort(2026, 11, 1)


@pytest.mark.parametrize("bad", ["2026-12-C2", "2026-1-C0", "2026-13-C0", "2026-12-c0"])
def test_cohort_parse_rejects(bad):
    with pytest.raises(ValueError):
        rt.Cohort.parse(bad)


def test_parse_calver_tag():
    assert rt.parse_calver_tag("v2026.12.0.3") == (rt.Cohort(2026, 12, 0), 3)
    for bad in [
        "v2027.01.0.0",
        "v2026.13.0.0",
        "v2026.12.2.0",
        "v2026.12.0.00",
        "v2026.12.0.0\n",
        "2026.12.0.0",
        "v1.0.0-launch",
    ]:
        assert rt.parse_calver_tag(bad) is None


def test_release_tags():
    assert rt.is_release_tag("v0.5") and rt.is_release_tag("v2026.12.0.0")
    assert not rt.is_release_tag("v1.0.0-launch") and not rt.is_release_tag("archive/x")


def test_next_release():
    tags = ["v2026.12.0.0", "v2026.12.0.1", "v2026.12.1.0", "v0.5", "v1.0.0-launch"]
    assert rt.next_release(rt.Cohort(2026, 12, 0), tags) == 2
    assert rt.next_release(rt.Cohort(2027, 1, 0), tags) == 0


def make_repo(path: Path) -> Path:
    path.mkdir(parents=True)
    git("init", "-b", "main", cwd=path)
    commit(path, "init")
    return path


def commit(repo: Path, name: str) -> None:
    (repo / name).write_text(name)
    git("add", name, cwd=repo)
    git("commit", "-m", name, cwd=repo)


def refs(repo: Path) -> tuple[str, str]:
    return git("tag", cwd=repo), git("branch", "--format=%(refname)", cwd=repo)


@pytest.fixture(autouse=True)
def hermetic_process_env(monkeypatch):
    """Run the script under a git environment free of the user's config."""
    monkeypatch.setattr(os, "environ", hermetic_git_env())


def push_all(repo: Path) -> None:
    git("push", "origin", "--all", cwd=repo)


@pytest.fixture
def repo(tmp_path) -> Path:
    """A repo whose ``origin`` (a bare repo) holds its ``main``."""
    path = make_repo(tmp_path / "repo")
    origin = tmp_path / "origin.git"
    git("init", "--bare", "-b", "main", str(origin), cwd=tmp_path)
    git("remote", "add", "origin", str(origin), cwd=path)
    push_all(path)
    return path


def run(repo: Path, today: str = "2026-12-06", *argv: str) -> int:
    return rt.main(["--repo", str(repo), "--today", today, *argv])


def test_new_cohort_tags_main_and_branches(repo, capsys):
    assert run(repo) == 0
    assert git("cat-file", "-t", "v2026.12.0.0", cwd=repo) == "tag"
    message = git("tag", "-l", "--format=%(contents)", "v2026.12.0.0", cwd=repo)
    assert message == ("inference-endpoint 2026.12.0.0 (cohort 2026-12-C0, release 0)")
    head = git("rev-parse", "HEAD", cwd=repo)
    assert git("rev-parse", "release/2026-12-C0", cwd=repo) == head
    assert capsys.readouterr().out.splitlines() == [
        "tag: v2026.12.0.0",
        "branch: release/2026-12-C0",
        "version: 2026.12.0.0",
        "push: git push origin v2026.12.0.0 release/2026-12-C0",
    ]


def test_dry_run_creates_nothing(repo, capsys):
    before = refs(repo)
    assert run(repo, "2026-12-06", "--dry-run") == 0
    dry = capsys.readouterr().out
    assert "tag: v2026.12.0.0" in dry
    assert refs(repo) == before
    assert run(repo) == 0
    assert capsys.readouterr().out == dry


def test_cohort_override(repo):
    assert run(repo, "2026-12-06", "--cohort", "2026-12-C1") == 0
    assert git("cat-file", "-t", "v2026.12.1.0", cwd=repo) == "tag"
    assert git("rev-parse", "release/2026-12-C1", cwd=repo)


def test_later_release_on_cohort_branch(repo, capsys):
    assert run(repo) == 0
    git("checkout", "release/2026-12-C0", cwd=repo)
    commit(repo, "fix1")
    push_all(repo)
    capsys.readouterr()
    assert run(repo) == 0
    assert capsys.readouterr().out.splitlines() == [
        "tag: v2026.12.0.1",
        "version: 2026.12.0.1",
        "push: git push origin v2026.12.0.1",
    ]
    message = git("tag", "-l", "--format=%(contents)", "v2026.12.0.1", cwd=repo)
    assert message == "inference-endpoint 2026.12.0.1 (cohort 2026-12-C0, release 1)"
    assert git("rev-list", "-n1", "v2026.12.0.1", cwd=repo) == git(
        "rev-parse", "HEAD", cwd=repo
    )
    assert git("branch", "--format=%(refname)", cwd=repo).count("release/") == 1
    commit(repo, "fix2")
    push_all(repo)
    assert run(repo) == 0
    assert git("cat-file", "-t", "v2026.12.0.2", cwd=repo) == "tag"


def test_earlier_cohort_branch_still_releases(repo):
    assert run(repo) == 0
    commit(repo, "more")
    push_all(repo)
    assert run(repo, "2026-12-20") == 0
    git("checkout", "release/2026-12-C0", cwd=repo)
    commit(repo, "fix")
    push_all(repo)
    assert run(repo, "2026-12-20") == 0
    assert git("cat-file", "-t", "v2026.12.0.1", cwd=repo) == "tag"


def dirty_tracked_file(repo):
    (repo / "init").write_text("changed")
    return []


def detach_head(repo):
    git("checkout", "--detach", cwd=repo)
    return []


def behind_upstream(repo):
    other = repo.parent / "other-clone"
    git("clone", str(repo.parent / "origin.git"), str(other), cwd=repo.parent)
    commit(other, "upstream-only")
    git("push", "origin", "main", cwd=other)
    git("fetch", "origin", cwd=repo)
    return []


def ahead_of_remote(repo):
    commit(repo, "unpushed")
    return []


def branch_missing_on_remote(repo):
    git("remote", "remove", "origin", cwd=repo)
    return []


def stale_release_branch(repo):
    """Another clone pushed a fix to the release branch; this one is stale."""
    assert rt.main(["--repo", str(repo), "--today", "2026-12-06"]) == 0
    push_all(repo)
    other = repo.parent / "other-clone"
    git("clone", str(repo.parent / "origin.git"), str(other), cwd=repo.parent)
    git("checkout", "release/2026-12-C0", cwd=other)
    commit(other, "remote-fix")
    git("push", "origin", "release/2026-12-C0", cwd=other)
    git("fetch", "origin", cwd=repo)
    git("checkout", "release/2026-12-C0", cwd=repo)
    commit(repo, "local-fix")
    return []


def branch_already_exists(repo):
    git("branch", "release/2026-12-C1", cwd=repo)
    return []


def cohort_already_tagged(repo):
    git("tag", "-a", "v2026.12.1.0", "-m", "x", cwd=repo)
    commit(repo, "later")
    push_all(repo)
    return []


def older_than_tagged_cohort(repo):
    git("tag", "-a", "v2027.1.0.0", "-m", "x", cwd=repo)
    commit(repo, "later")
    push_all(repo)
    return []


def head_already_tagged(repo):
    git("tag", "-a", "v0.5", "-m", "x", cwd=repo)
    return []


def fix_tag_merged_into_main(repo):
    git("tag", "-a", "v2026.12.0.1", "-m", "x", cwd=repo)
    commit(repo, "later")
    push_all(repo)
    return []


def cohort_flag_on_branch(repo):
    git("tag", "-a", "v2026.12.0.0", "-m", "x", cwd=repo)
    git("checkout", "-b", "release/2026-12-C0", cwd=repo)
    commit(repo, "fix")
    return ["--cohort", "2026-12-C0"]


def branch_without_dot_zero(repo):
    git("checkout", "-b", "release/2026-12-C0", cwd=repo)
    push_all(repo)
    return []


def branch_not_from_dot_zero(repo):
    commit(repo, "later")
    push_all(repo)
    git("tag", "-a", "v2026.12.0.0", "-m", "x", cwd=repo)
    git("checkout", "-b", "release/2026-12-C0", "HEAD~1", cwd=repo)
    commit(repo, "fix")
    push_all(repo)
    return []


@pytest.mark.parametrize(
    ("setup", "keyword"),
    [
        (dirty_tracked_file, "uncommitted"),
        (detach_head, "main or a release/"),
        (behind_upstream, "behind"),
        (ahead_of_remote, "ahead"),
        (branch_missing_on_remote, "not on origin"),
        (stale_release_branch, "ahead"),
        (branch_already_exists, "already exists"),
        (cohort_already_tagged, "already has"),
        (older_than_tagged_cohort, "not newer"),
        (head_already_tagged, "already carries"),
        (fix_tag_merged_into_main, "cherry-pick"),
        (cohort_flag_on_branch, "--cohort"),
        (branch_without_dot_zero, "does not descend"),
        (branch_not_from_dot_zero, "does not descend"),
    ],
)
def test_refuses(repo, capsys, setup, keyword):
    argv = setup(repo)
    before = refs(repo)
    assert run(repo, "2026-12-20", *argv) == 1
    assert keyword in capsys.readouterr().err
    assert refs(repo) == before


def test_ignores_stray_git_location_env(repo, tmp_path, monkeypatch):
    other = make_repo(tmp_path / "other")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    assert run(repo) == 0
    assert git("tag", cwd=other) == ""
    assert git("tag", cwd=repo) == "v2026.12.0.0"


def test_allow_merged_release_overrides_cherry_pick_refusal(repo):
    fix_tag_merged_into_main(repo)
    push_all(repo)
    assert run(repo, "2026-12-20") == 1
    assert run(repo, "2026-12-20", "--allow-merged-release") == 0
    assert git("cat-file", "-t", "v2026.12.1.0", cwd=repo) == "tag"
    assert git("rev-parse", "release/2026-12-C1", cwd=repo)


def test_remote_flag_names_the_remote(repo, capsys):
    git("remote", "rename", "origin", "upstream", cwd=repo)
    assert run(repo, "2026-12-06", "--remote", "upstream") == 0
    assert "push: git push upstream v2026.12.0.0 release/2026-12-C0" in (
        capsys.readouterr().out
    )


def test_branch_failure_rolls_back_the_tag(repo, monkeypatch):
    plan = rt.plan_release(repo, today=date(2026, 12, 6))
    real_git = rt.git

    def failing_git(repo_path, *args):
        if args[0] == "branch":
            raise rt.ReleaseError("branch creation failed")
        return real_git(repo_path, *args)

    monkeypatch.setattr(rt, "git", failing_git)
    with pytest.raises(rt.ReleaseError, match="branch creation failed"):
        rt.create_release(repo, plan)
    assert git("tag", cwd=repo) == ""
