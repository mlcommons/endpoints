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

"""Cohort calendar and CalVer tag rules for client releases.

Pure, stdlib-only helpers (usable before ``uv sync``): map a Pacific-time date
to its cohort, build and parse ``vYYYY.M.<C idx>.<release>`` tags, and number
the next release of a cohort.
"""

from __future__ import annotations

import datetime
import re
import zoneinfo
from collections.abc import Iterable
from dataclasses import dataclass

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
