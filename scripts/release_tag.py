#!/usr/bin/env python3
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

"""Cohort calendar, CalVer tag rules and release tagging for client releases.

Stdlib only (usable before ``uv sync``): map a Pacific-time date to its cohort,
build and parse ``vYYYY.M.<C idx>.<release>`` tags, and number the next release
of a cohort. Run on ``main`` it creates a new cohort's ``.0`` tag and
``release/YYYY-MM-CN`` branch; run on a cohort branch it creates the next
``.F`` tag. It refuses a dirty tree, a branch whose HEAD is not exactly the
tip of ``<remote>/<branch>`` as of the last fetch (CI only accepts tags on
commits that are on that branch), and tag numbering that would break the
cohort rules. It never pushes.
"""

from __future__ import annotations

import argparse
import datetime
import os
import re
import subprocess
import sys
import zoneinfo
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

PACIFIC = zoneinfo.ZoneInfo("America/Los_Angeles")

CALVER_TAG_RE = re.compile(
    r"v(?P<year>\d{4})\.(?P<month>[1-9]|1[0-2])\.(?P<index>[01])\.(?P<release>0|[1-9]\d*)"
)
RELEASE_TAG_RE = re.compile(r"v\d+(?:\.\d+)*")
_COHORT_RE = re.compile(r"(\d{4})-(\d{2})-C([01])")
_BRANCH_PREFIX = "release/"
_WEDNESDAY = 2


@dataclass(frozen=True, order=True)
class Cohort:
    year: int
    month: int
    index: int

    @classmethod
    def parse(cls, value: str) -> Cohort:
        m = _COHORT_RE.fullmatch(value)
        if not m or not 1 <= int(m.group(2)) <= 12:
            raise ValueError(f"invalid cohort {value!r}; expected YYYY-MM-C0 or -C1")
        return cls(int(m.group(1)), int(m.group(2)), int(m.group(3)))

    def __str__(self) -> str:
        return f"{self.year:04d}-{self.month:02d}-C{self.index}"

    @property
    def branch(self) -> str:
        return f"{_BRANCH_PREFIX}{self}"

    @classmethod
    def from_branch(cls, name: str) -> Cohort | None:
        if not name.startswith(_BRANCH_PREFIX):
            return None
        try:
            return cls.parse(name[len(_BRANCH_PREFIX) :])
        except ValueError:
            return None

    def tag(self, release: int) -> str:
        return f"v{self.year}.{self.month}.{self.index}.{release}"


def nth_wednesday(year: int, month: int, n: int) -> datetime.date:
    first = datetime.date(year, month, 1)
    offset = (_WEDNESDAY - first.weekday()) % 7
    return first + datetime.timedelta(days=offset + 7 * (n - 1))


def cohort_for(day: datetime.date) -> Cohort:
    """C0 runs from a month's 1st Wednesday, C1 from its 3rd Wednesday."""
    year, month = day.year, day.month
    if day >= nth_wednesday(year, month, 3):
        return Cohort(year, month, 1)
    if day >= nth_wednesday(year, month, 1):
        return Cohort(year, month, 0)
    year, month = (year - 1, 12) if month == 1 else (year, month - 1)
    return Cohort(year, month, 1)


def pacific_today(now: datetime.datetime | None = None) -> datetime.date:
    if now is None:
        now = datetime.datetime.now(datetime.UTC)
    return now.astimezone(PACIFIC).date()


def parse_calver_tag(tag: str) -> tuple[Cohort, int] | None:
    m = CALVER_TAG_RE.fullmatch(tag)
    if not m:
        return None
    cohort = Cohort(int(m["year"]), int(m["month"]), int(m["index"]))
    return cohort, int(m["release"])


def is_release_tag(tag: str) -> bool:
    return RELEASE_TAG_RE.fullmatch(tag) is not None


def next_release(cohort: Cohort, tags: Iterable[str]) -> int:
    releases = [
        parsed[1]
        for tag in tags
        if (parsed := parse_calver_tag(tag)) and parsed[0] == cohort
    ]
    return max(releases, default=-1) + 1


_GIT_LOCATION_ENV = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)
_MAIN = "main"


class ReleaseError(Exception):
    """A refusal or a failed git call; the message is shown to the maintainer."""


@dataclass(frozen=True)
class ReleasePlan:
    cohort: Cohort
    release: int
    tag: str
    branch: str | None
    commit: str


def _run_git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    # Ambient repository-location variables are dropped so the command can only
    # act on ``repo``.
    env = {k: v for k, v in os.environ.items() if k not in _GIT_LOCATION_ENV}
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def git(repo: Path, *args: str) -> str:
    """Run git in ``repo`` and return stripped stdout."""
    proc = _run_git(repo, *args)
    if proc.returncode != 0:
        raise ReleaseError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _tags(repo: Path, *args: str) -> list[str]:
    return git(repo, "tag", *args).splitlines()


def _require_at_remote_tip(repo: Path, remote: str, branch: str) -> None:
    ref = f"refs/remotes/{remote}/{branch}"
    if _run_git(repo, "rev-parse", "--verify", "--quiet", ref).returncode != 0:
        raise ReleaseError(
            f"{branch} is not on {remote} as of the last fetch; push it, or run "
            f"`git fetch {remote}`"
        )
    if git(repo, "rev-parse", "HEAD") == git(repo, "rev-parse", ref):
        return
    if _run_git(repo, "merge-base", "--is-ancestor", "HEAD", ref).returncode == 0:
        raise ReleaseError(
            f"{branch} is behind {remote}/{branch}; fetch and fast-forward first"
        )
    raise ReleaseError(
        f"{branch} is ahead of (or has diverged from) {remote}/{branch}; push or "
        "merge through a PR first, because CI only accepts tags on commits that "
        f"are on {remote}/{branch}"
    )


def plan_release(
    repo: Path,
    *,
    today: datetime.date,
    cohort: Cohort | None = None,
    remote: str = "origin",
    allow_merged_release: bool = False,
) -> ReleasePlan:
    """Work out the next tag, refusing anything CI would reject."""
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ReleaseError("tracked files have uncommitted changes")

    head = _run_git(repo, "symbolic-ref", "--short", "HEAD")
    branch_name = head.stdout.strip() if head.returncode == 0 else ""
    branch_cohort = Cohort.from_branch(branch_name)
    if branch_name != _MAIN and branch_cohort is None:
        raise ReleaseError(
            "HEAD must be on main or a release/YYYY-MM-CN branch "
            f"(on {branch_name or 'a detached HEAD'})"
        )
    if branch_cohort is not None and cohort is not None:
        raise ReleaseError(
            "--cohort only applies on main; a cohort branch fixes its own cohort"
        )
    _require_at_remote_tip(repo, remote, branch_name)

    new_cohort = branch_cohort is None
    target = cohort or branch_cohort or cohort_for(today)
    all_tags = _tags(repo, "-l")
    commit = git(repo, "rev-parse", "HEAD")

    if new_cohort:
        if target.tag(0) in all_tags:
            raise ReleaseError(f"cohort {target} already has a .0 tag")
        if (
            _run_git(
                repo, "show-ref", "--verify", "--quiet", f"refs/heads/{target.branch}"
            ).returncode
            == 0
        ):
            raise ReleaseError(f"branch {target.branch} already exists")
        tagged = [p[0] for t in all_tags if (p := parse_calver_tag(t))]
        if tagged and target <= max(tagged):
            raise ReleaseError(
                f"cohort {target} is not newer than {max(tagged)}, "
                "which already has a CalVer tag"
            )
        merged_fixes = [
            t
            for t in _tags(repo, "--merged", "HEAD")
            if (p := parse_calver_tag(t)) and p[1] >= 1
        ]
        if merged_fixes and not allow_merged_release:
            raise ReleaseError(
                f"{merged_fixes[0]} is reachable from HEAD: a release branch was "
                "merged into main. Fixes reach main by cherry-pick, not by merge. "
                "Pass --allow-merged-release to tag anyway once that is understood"
            )
    else:
        zero = target.tag(0)
        if (
            zero not in all_tags
            or _run_git(repo, "merge-base", "--is-ancestor", zero, "HEAD").returncode
            != 0
        ):
            raise ReleaseError(f"{branch_name} does not descend from {zero}")

    carried = [t for t in _tags(repo, "--points-at", "HEAD") if is_release_tag(t)]
    if carried:
        raise ReleaseError(
            f"HEAD already carries {carried[0]}; cohort {target} is skipped "
            f"and {carried[0]} serves it (nothing merged since that tag)"
        )

    release = 0 if new_cohort else next_release(target, all_tags)
    return ReleasePlan(
        cohort=target,
        release=release,
        tag=target.tag(release),
        branch=target.branch if new_cohort else None,
        commit=commit,
    )


def create_release(repo: Path, plan: ReleasePlan) -> None:
    version = plan.tag.removeprefix("v")
    message = (
        f"inference-endpoint {version} (cohort {plan.cohort}, release {plan.release})"
    )
    git(repo, "tag", "-a", plan.tag, plan.commit, "-m", message)
    if plan.release == 0 and plan.branch is not None:
        try:
            git(repo, "branch", plan.branch, plan.commit)
        except ReleaseError:
            git(repo, "tag", "-d", plan.tag)  # leave no tag without its branch
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create a cohort's .0 tag and branch (on main) or its next "
        ".F tag (on a release/YYYY-MM-CN branch). Never pushes."
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository to tag (default: the one holding this script)",
    )
    parser.add_argument(
        "--cohort",
        type=Cohort.parse,
        metavar="YYYY-MM-CN",
        help="cohort to start on main (default: the cohort of --today)",
    )
    parser.add_argument(
        "--today",
        type=datetime.date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="date whose cohort a run on main starts (default: today in "
        "America/Los_Angeles)",
    )
    parser.add_argument(
        "--remote",
        default="origin",
        metavar="NAME",
        help="remote whose refs/remotes/NAME/<branch> HEAD must equal, and the "
        "one the printed push command names (default: origin)",
    )
    parser.add_argument(
        "--allow-merged-release",
        action="store_true",
        help="tag a new cohort on main even though a release branch was merged "
        "into it",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show the tag (and branch) a run would create, without creating them",
    )
    args = parser.parse_args(argv)

    try:
        plan = plan_release(
            args.repo,
            today=args.today or pacific_today(),
            cohort=args.cohort,
            remote=args.remote,
            allow_merged_release=args.allow_merged_release,
        )
        if not args.dry_run:
            create_release(args.repo, plan)
    except ReleaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"tag: {plan.tag}")
    if plan.branch:
        print(f"branch: {plan.branch}")
    print(f"version: {plan.tag.removeprefix('v')}")
    refs = " ".join([plan.tag, *([plan.branch] if plan.branch else [])])
    print(f"push: git push {args.remote} {refs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
