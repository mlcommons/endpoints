# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter

import msgspec.json
import pytest
from inference_endpoint.dataset_manager import CuaLiteOSWorld, Dataset

pytestmark = pytest.mark.unit


def _document(task_set: str = "cua_lite_osworld_216") -> dict:
    return msgspec.json.decode(CuaLiteOSWorld.task_set_path(task_set).read_bytes())


# cua_lite_osworld_216 per domain: CUA-Lite's 328 scored tasks minus 49 live-website,
# 4 architecture-split and 59 tasks that hit the 100-step limit in at least 15 of 30 passes.
APPS_216 = {
    "chrome": 8,
    "gimp": 14,
    "libreoffice_calc": 36,
    "libreoffice_impress": 44,
    "libreoffice_writer": 18,
    "multi_apps": 43,
    "os": 13,
    "thunderbird": 13,
    "vlc": 10,
    "vs_code": 17,
}
ARCH_SPLIT = {
    "osworld_chrome_93eabf48",
    "osworld_libreoffice_impress_7dbc52a6",
    "osworld_vlc_8ba5ae7a",
    "osworld_vlc_9195653c",
}


def test_task_set_216():
    document = _document("cua_lite_osworld_216")
    tasks = document["tasks"]
    ids = [t["task_id"] for t in tasks]
    assert document["n"] == len(tasks) == len(set(ids)) == 216
    assert ids == sorted(ids)
    assert Counter(t["app"] for t in tasks) == APPS_216 == document["apps"]
    assert document["max_turns"] == 100
    assert not ARCH_SPLIT & set(ids)
    for task in tasks:
        uuid = task["osworld_id"]
        assert re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", uuid)
        assert task["task_id"] == f"osworld_{task['app']}_{uuid[:8]}"
    assert re.fullmatch(r"[0-9a-f]{40}", document["osworld_fork_commit"])
    excluded = document["excluded"]
    assert len(excluded) == len({e["task_id"] for e in excluded}) == 59
    assert not {e["task_id"] for e in excluded} & (set(ids) | ARCH_SPLIT)
    assert all(15 <= e["capped_passes"] <= 30 for e in excluded)


def test_dataset_loads_the_default_task_set():
    assert Dataset.PREDEFINED["cua_lite_osworld"] is CuaLiteOSWorld
    df = CuaLiteOSWorld.generate(datasets_dir=None)
    assert list(df.columns) == CuaLiteOSWorld.COLUMN_NAMES
    assert len(df) == 216
    assert (df["prompt"] == df["task_id"]).all()
    assert list(df["task_id"]) == [
        t["task_id"] for t in _document("cua_lite_osworld_216")["tasks"]
    ]


@pytest.mark.parametrize("task_set", ["osworld_all", "cua_lite_osworld_275"])
def test_unknown_task_set(task_set):
    with pytest.raises(ValueError, match="Unknown OSWorld task set"):
        CuaLiteOSWorld.generate(datasets_dir=None, task_set=task_set)
