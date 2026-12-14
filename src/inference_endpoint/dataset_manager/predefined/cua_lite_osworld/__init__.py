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

"""OSWorld computer-use task sets for the service-backed ``cua_lite_osworld`` scorer.

Tasks are CUA-Lite ``lite.osworld`` eval task ids (``osworld_<domain>_<uuid[:8]>``;
the OSWorld task UUID is in each row's ``osworld_id``). The CUA-Lite service
runs them with CUA-Lite's own agent loop, desktops and OSWorld evaluators.

``cua_lite_osworld_216`` (for 100 steps per episode): the tasks whose score
depends neither on the open internet nor on the desktop's CPU architecture, and
that the agent finishes within 100 steps. They are CUA-Lite's 328 scored tasks
minus 49 whose setup or evaluator reaches a live website, minus 4 whose results
split between x86_64 and arm64 desktops, minus 59 that hit the 100-step limit in
at least 15 of 30 x86_64 passes (MiniMax-M3.1-Flash, 10 passes each with NVFP4,
FP8 and BF16 KV caches). Those 59 ran out of steps in 78% of their episodes;
the dataset file lists them under ``excluded``. The same set ships in CUA-Lite as
``lite/gym/envs/lite/osworld/data/eval_216.prompt_data.parquet``.
"""

from pathlib import Path

import msgspec.json
import pandas as pd

from ...dataset import Dataset

_TASK_SET_DIR = Path(__file__).resolve().parent
TASK_SETS = ("cua_lite_osworld_216",)
DEFAULT_TASK_SET = "cua_lite_osworld_216"


class CuaLiteOSWorld(Dataset, dataset_id="cua_lite_osworld"):
    """Accuracy-only OSWorld task set; the CUA-Lite service runs the tasks.

    Rows are ``lite.osworld`` task ids. ``prompt`` holds the task id only: the
    agent's real prompts are built by CUA-Lite in the service.
    """

    ACCURACY_ONLY = True
    COLUMN_NAMES = ["task_id", "app", "osworld_id", "prompt"]

    @classmethod
    def task_set_path(cls, task_set: str) -> Path:
        if task_set not in TASK_SETS:
            raise ValueError(
                f"Unknown OSWorld task set {task_set!r}; choose from: {list(TASK_SETS)}"
            )
        return _TASK_SET_DIR / f"{task_set}.json"

    @classmethod
    def generate(
        cls,
        datasets_dir: Path,
        task_set: str = DEFAULT_TASK_SET,
        force: bool = False,
    ) -> pd.DataFrame:
        """Load a committed task set (no download; ``datasets_dir`` is unused)."""
        document = msgspec.json.decode(cls.task_set_path(task_set).read_bytes())
        tasks = document["tasks"]
        return pd.DataFrame(
            {
                "task_id": [t["task_id"] for t in tasks],
                "app": [t["app"] for t in tasks],
                "osworld_id": [t["osworld_id"] for t in tasks],
                "prompt": [t["task_id"] for t in tasks],
            }
        )
