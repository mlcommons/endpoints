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

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ServiceConfig:
    host: str = "127.0.0.1"
    port: int = 18091
    artifact_root: Path = Path("cua_lite_service_artifacts")
    auth_token: str | None = None
    allow_unauthenticated: bool = False
    max_stored_runs: int = 20


@dataclass(frozen=True)
class CuaLiteConfig:
    """Where CUA-Lite, the desktop image and the rollouts' ``HF_HOME`` live on this node.

    The task catalog and the OSWorld evaluators are in the checkout and its venv
    (provisioned once, README "Node setup"); rollouts read ``hf_home`` offline.
    """

    cua_lite_dir: Path
    image_sqsh: Path
    image_json: Path
    hf_home: Path
    work_root: Path
    # Desktop runtime: "enroot" (each desktop in its own network namespace) or
    # "pyxis" (srun steps on the node's network; ``cua_lite.resolve_runtime``).
    runtime: str = "enroot"
    min_max_model_len: int = 131072
    run_timeout_s: int = 12 * 60 * 60
    # Episodes in flight per rollout process; a run's concurrency is split over
    # ceil(concurrency / this) processes (see ``shards.py``).
    max_desktops_per_process: int = 16
    # Attempts per task: an episode whose desktop fails to start (or whose
    # rollout raised) is re-run up to this many times; a scored episode is never
    # re-run, whatever its reward.
    max_attempts: int = 3
    extra_env: dict[str, str] = field(default_factory=dict)
    # Optional Hugging Face token for OSWorld's task-file downloads, passed to the
    # rollouts as HF_TOKEN (``--hf-token``, else HF_TOKEN in the service's
    # environment; credentials in the environment are otherwise not passed on).
    # Kept out of repr so it never reaches a log.
    hf_token: str | None = field(default=None, repr=False)

    @property
    def python(self) -> Path:
        return self.cua_lite_dir / ".venv" / "bin" / "python"
