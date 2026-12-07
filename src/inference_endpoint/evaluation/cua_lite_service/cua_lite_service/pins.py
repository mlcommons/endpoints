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

"""What the service runs, pinned: the CUA-Lite commit, the desktop image, the task catalog, the models.

CUA-Lite is used from a local checkout (``--cua-lite-dir``), not fetched: the
service refuses to start unless its ``HEAD`` is ``CUA_LITE_COMMIT`` and its
tracked files are unmodified. The commit is CUA-Lite main ``2af6926`` plus the
MiniMax-M3.1-Flash agent (``minimax_m3``), its ``openai`` backend, its
``lite.osworld`` recipe and the 216-task prompt-data split
(``lite/gym/envs/lite/osworld/data/eval_216.prompt_data.parquet``, the
``cua_lite_osworld_216`` task set). The split and its README section are outside
the env-source hash, so the hash of ``lite.osworld`` (``LITE_SRC_HASH``) is still
main's, the ``lite.src_hash`` label of the desktop images. Changing any pin is a reviewed edit of
this file; the image import is in ``docker/README.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

CUA_LITE_COMMIT = "648f7809954553a2713a88151927a93223fa793a"

#: The ``lite.src_hash`` label of the image: CUA-Lite's env-source freshness hash
#: of ``lite.osworld`` at ``CUA_LITE_COMMIT`` (``python -m
#: lite.gym.utils.backend.freshness hash lite.osworld``).
LITE_SRC_HASH = "9689cb5c6d55cf9c4d66e79eba41744ba90342d0da6226d70e18ee4f578e8988"


@dataclass(frozen=True)
class ImagePin:
    """The ``lite.osworld`` desktop image, by its docker image id.

    The squashfs itself is not pinned: ``enroot import`` stamps the import time on
    the entries it writes, so every import of the same image has another sha256.
    The service records the squashfs's sha256 in each run's records instead.
    """

    docker_image_id: str


IMAGES: dict[str, ImagePin] = {
    # The published image, ghcr.io/cua-lite/lite.osworld@sha256:2d51f12e1bff4a8621c3a810cd5399c2c678aafae0db310f757c8c240cf954b1,
    # imported with `enroot import` (docker/README.md).
    "x86_64": ImagePin(
        docker_image_id="sha256:e183a3cece5069bd5eeb3c89187ea35f972f2b8afbb81e1f0f1117fc289603e1",
    ),
    # CUA-Lite publishes no arm64 image: built from CUA-Lite main 2af6926 (the published x86 image's source, same
    # lite.src_hash) with the x86 image's package versions, by docker/arm64/build_osworld_arm64.sh (docker/README.md).
    "aarch64": ImagePin(
        docker_image_id="sha256:6eb22820f2dcbb6bc7155fb01c3cc641fce0433a843f7dfb0d8c83adeedef803",
    ),
}

#: sha256 of ``lite/gym/envs/lite/osworld/data/eval.jsonl``, the env's eval
#: catalog as its ``install.sh provision`` generates it at ``CUA_LITE_COMMIT``
#: (369 tasks, 41 of them excluded from scoring; ``catalog.lock.json``).
EVAL_CATALOG_SHA256 = "c6fea2868e34d46f65d4d1c590bbd03366be52e4b7dbb75faca722b1b9ee3937"


@dataclass(frozen=True)
class ModelPin:
    """A served model the service has a CUA-Lite agent for."""

    model_id: str  # key of CUA-Lite's LOCAL_AGENTS
    config_path: str  # rollout config in the checkout


#: Served model name -> CUA-Lite agent. Only models whose agent talks to an
#: OpenAI-compatible server (the ``openai`` backend) are listed.
MODELS: dict[str, ModelPin] = {
    "MiniMaxAI/MiniMax-M3.1-Flash": ModelPin(
        model_id="MiniMaxAI/MiniMax-M3.1-Flash",
        config_path="scripts/configs/minimax_m3/default/lite.osworld.yaml",
    ),
}
