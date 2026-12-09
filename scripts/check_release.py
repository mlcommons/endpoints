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

"""Verify that a pushed release tag's build carries exactly that tag.

Stdlib only. CI runs it after ``uv build``: the build in ``DIST_DIR`` must
carry the tag's version and commit, and the tag must sit on the branch the
cohort rules require (``<remote>/main`` for a ``.0``, ``<remote>/release/<cohort>``
for a ``.F``). Prints ``ok: TAG`` and exits 0, or one ``error: ...`` line per
failure and exits 1.
"""

from __future__ import annotations

import argparse
import ast
import sys
import zipfile
from pathlib import Path

import release_tag
from release_tag import CALVER_TAG_RE, Cohort, ReleaseError, git

_VERSION_FILE = "inference_endpoint/_version.py"
_SERVER_FILE = "inference_endpoint/evaluation/livecodebench/_server.py"
_MAIN = "main"


def _is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    try:
        git(repo, "merge-base", "--is-ancestor", ancestor, descendant)
    except ReleaseError:
        # Exit 1 (not an ancestor) and an unknown ref both mean "not on it".
        return False
    return True


def _version_assignments(source: str) -> dict[str, object]:
    """Literal module-level assignments of ``source``, without executing it."""
    values: dict[str, object] = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = ast.literal_eval(node.value)
        except ValueError:
            # Not a literal (e.g. a computed value), so there is no fixed value
            # to record; a checked name left out of the result fails _check_dist.
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                values[target.id] = value
    return values


def _check_dist(dist_dir: Path, version: str, commit: str) -> list[str]:
    sdist = f"inference_endpoint-{version}.tar.gz"
    wheel = f"inference_endpoint-{version}-py3-none-any.whl"
    # uv writes dist/.gitignore next to the build, so dotfiles are not artifacts.
    present = (
        sorted(p.name for p in dist_dir.iterdir() if not p.name.startswith("."))
        if dist_dir.is_dir()
        else []
    )
    if present != sorted([sdist, wheel]):
        return [f"dist must hold exactly {sdist} and {wheel}, found {present}"]

    failures: list[str] = []
    with zipfile.ZipFile(dist_dir / wheel) as zf:
        names = set(zf.namelist())
        if _VERSION_FILE not in names:
            failures.append(f"{wheel} has no {_VERSION_FILE}")
        else:
            facts = _version_assignments(zf.read(_VERSION_FILE).decode())
            expected = {
                "__version__": version,
                "__commit_id__": f"g{commit}",
                "__dirty__": False,
            }
            for key, want in expected.items():
                got = facts.get(key)
                if got != want or type(got) is not type(want):
                    failures.append(f"{_VERSION_FILE} has {key}={got!r}, want {want!r}")
        if _SERVER_FILE in names:
            failures.append(f"{wheel} must not ship {_SERVER_FILE}")
    return failures


def _check_placement(
    repo: Path, tag: str, commit: str, cohort: Cohort, release: int, remote: str
) -> list[str]:
    others = [t for t in git(repo, "tag", "-l").splitlines() if t != tag]
    failures: list[str] = []

    carried = [
        t
        for t in git(repo, "tag", "--points-at", commit).splitlines()
        if t != tag and release_tag.is_release_tag(t)
    ]
    if carried:
        failures.append(f"commit also carries release tag {carried[0]}")

    other_cohorts = {p[0] for t in others if (p := release_tag.parse_calver_tag(t))}
    if release == 0:
        if not _is_ancestor(repo, commit, f"{remote}/{_MAIN}"):
            failures.append(f"{tag} is not on main ({remote}/{_MAIN})")
        newer_than = {c for c in other_cohorts if c != cohort}
        if newer_than and cohort <= max(newer_than):
            failures.append(
                f"cohort {cohort} is not newer than {max(newer_than)}, "
                "which already has a CalVer tag"
            )
        return failures

    branch = f"{remote}/{cohort.branch}"
    if not _is_ancestor(repo, commit, branch):
        failures.append(f"{tag} is not on release/ branch {branch}")
    if not _is_ancestor(repo, cohort.tag(0), commit):
        failures.append(f"{tag} does not descend from {cohort.tag(0)}")
    siblings = [
        p[1]
        for t in others
        if (p := release_tag.parse_calver_tag(t)) and p[0] == cohort
    ]
    if siblings and release <= max(siblings):
        failures.append(
            f"release {release} is not above existing {cohort.tag(max(siblings))}"
        )
    return failures


def check_release(
    repo: Path, tag: str, dist_dir: Path, *, remote: str = "origin"
) -> list[str]:
    """Return failure messages for ``tag`` and its build; empty means pass."""
    if not CALVER_TAG_RE.fullmatch(tag):
        return [f"{tag!r} is not a CalVer tag (vYYYY.M.I.F)"]
    parsed = release_tag.parse_calver_tag(tag)
    assert parsed is not None
    cohort, release = parsed

    try:
        commit = git(repo, "rev-parse", f"refs/tags/{tag}^{{commit}}")
    except ReleaseError as exc:
        return [f"cannot resolve tag {tag}: {exc}"]

    return _check_dist(dist_dir, tag.removeprefix("v"), commit) + _check_placement(
        repo, tag, commit, cohort, release, remote
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check that a release tag's build and branch placement match."
    )
    parser.add_argument("tag")
    parser.add_argument("dist_dir", type=Path)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--remote", default="origin", metavar="NAME")
    args = parser.parse_args(argv)

    failures = check_release(args.repo, args.tag, args.dist_dir, remote=args.remote)
    for failure in failures:
        print(f"error: {failure}", file=sys.stderr)
    if failures:
        return 1
    print(f"ok: {args.tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
