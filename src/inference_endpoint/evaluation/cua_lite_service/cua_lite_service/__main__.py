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

import argparse
import logging
import os
import resource
from pathlib import Path

from aiohttp import web

from .config import CuaLiteConfig, ServiceConfig
from .cua_lite import DEFAULT_RUNTIME, RUNTIMES
from .runner import CuaLiteRunner
from .server import create_app


def _raise_limits() -> None:
    """Desktops are child processes of this service: lift the soft limits to the hard ones."""
    for limit in (resource.RLIMIT_NOFILE, resource.RLIMIT_NPROC):
        soft, hard = resource.getrlimit(limit)
        if soft != hard:
            resource.setrlimit(limit, (hard, hard))


def hf_token(flag: str | None) -> str | None:
    """The Hugging Face token for the rollouts: ``--hf-token``, else ``HF_TOKEN`` (or
    ``HUGGING_FACE_HUB_TOKEN``) from the service's environment, else none."""
    for value in (
        flag,
        os.environ.get("HF_TOKEN"),
        os.environ.get("HUGGING_FACE_HUB_TOKEN"),
    ):
        if value and value.strip():
            return value.strip()
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the CUA-Lite OSWorld service on a CPU node of the model server's cluster"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18091)
    parser.add_argument("--artifact-root", default="cua_lite_service_artifacts")
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument("--auth-token")
    auth.add_argument("--allow-unauthenticated", action="store_true")
    parser.add_argument("--max-stored-runs", type=int, default=20)
    parser.add_argument(
        "--cua-lite-dir",
        required=True,
        help="local CUA-Lite checkout at the pinned commit, with its .venv",
    )
    parser.add_argument(
        "--image-sqsh",
        required=True,
        help="the lite.osworld desktop image as an Enroot squashfs (docker/README.md)",
    )
    parser.add_argument(
        "--image-json",
        required=True,
        help="the image's `docker image inspect` record (docker/README.md)",
    )
    parser.add_argument(
        "--hf-home",
        required=True,
        help="HF_HOME for the rollouts (read offline; README, 'Node setup')",
    )
    parser.add_argument(
        "--work-root", required=True, help="node-local directory for desktops"
    )
    parser.add_argument(
        "--runtime",
        choices=RUNTIMES,
        help=(
            "how desktops start: 'enroot' with enroot start on this host (with or "
            "without Slurm), each desktop in its own network namespace; 'pyxis' as "
            "srun --container-image steps of the service's Slurm job, on the node's "
            "network, so the desktops are not isolated from each other; default: "
            "the CUALITE_RUNTIME environment variable, else enroot"
        ),
    )
    parser.add_argument(
        "--max-desktops-per-process",
        type=int,
        default=16,
        help="episodes in flight per rollout process; a run is split into several",
    )
    parser.add_argument(
        "--hf-token",
        help=(
            "optional Hugging Face token for OSWorld's task-file downloads, which "
            "otherwise run anonymously and can hit Hugging Face's rate limit; the "
            "HF_TOKEN environment variable does the same and, unlike this flag, is "
            "not visible to other users in the process list"
        ),
    )
    parser.add_argument(
        "--skip-image-hash",
        action="store_true",
        help="do not hash the image at startup (development only)",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    _raise_limits()
    cfg = CuaLiteConfig(
        cua_lite_dir=Path(args.cua_lite_dir).resolve(),
        image_sqsh=Path(args.image_sqsh).resolve(),
        image_json=Path(args.image_json).resolve(),
        hf_home=Path(args.hf_home).resolve(),
        work_root=Path(args.work_root).resolve(),
        runtime=args.runtime or os.environ.get("CUALITE_RUNTIME") or DEFAULT_RUNTIME,
        max_desktops_per_process=args.max_desktops_per_process,
        hf_token=hf_token(args.hf_token),
    )
    artifact_root = Path(args.artifact_root).resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    runner = CuaLiteRunner(
        cfg, verify_image=not args.skip_image_hash, log_dir=artifact_root
    )
    config = ServiceConfig(
        host=args.host,
        port=args.port,
        artifact_root=artifact_root,
        auth_token=args.auth_token,
        allow_unauthenticated=args.allow_unauthenticated,
        max_stored_runs=args.max_stored_runs,
    )
    web.run_app(create_app(config, runner), host=config.host, port=config.port)


if __name__ == "__main__":
    main()
