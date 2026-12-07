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
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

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
