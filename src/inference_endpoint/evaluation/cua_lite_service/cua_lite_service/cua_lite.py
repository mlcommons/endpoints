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

"""Everything the service knows about CUA-Lite: checkout, node runtime, rollout command, results.

A run is one or more processes of CUA-Lite's own entry point, ``scripts/rollout.py``
(the agent loop, the ``lite.osworld`` env and its OSWorld evaluators, unmodified),
pointed at the benchmark's server through the ``openai`` backend. The env drives
its desktops through ``docker``; on this node that name is the shim in
``runtime/``, which starts each desktop as an unprivileged Enroot container
(``runtime/README.md``).
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from . import image_digest, pins
from .config import CuaLiteConfig
from .preflight import sha256_file
from .process import RunnerError

RUNTIME_DIR = Path(__file__).resolve().parent / "runtime"
ENV_ID = "lite.osworld"
ENV_DIR = Path("lite/gym/envs/lite/osworld")
# The env's whole config; CUA-Lite reads LITE_OSWORLD_CONFIG instead when set.
ENV_CONFIG = ENV_DIR / "configs" / "default.yaml"
CONFIG_ENV_VAR = "LITE_OSWORLD_CONFIG"
# The env's eval task catalog, generated in the checkout by its install.sh
# (``provision``) from the pinned OSWorld fork; CUA-Lite itself refuses a catalog
# whose sha256 differs from its catalog.lock.json.
EVAL_CATALOG = ENV_DIR / "data" / "eval.jsonl"
_POST_ACTION_DELAY = re.compile(r"^(\s*post_action_delay:\s*)(\S+)(.*)$", re.MULTILINE)
# Environment variables a rollout process must not inherit: provider keys (the
# env's optional LLM judge would call out with them), env-server routing and
# proxies (the desktops and the server are on this cluster).
#: How long the runtime's ``docker`` shim waits for a desktop to start
#: (``CAPSHIM_RUN_TIMEOUT``), and how much longer CUA-Lite waits for that
#: ``docker run`` (``LITE_DOCKER_RUN_TIMEOUT_S``). Either can be set in the
#: service's environment or ``extra_env``.
SHIM_RUN_TIMEOUT_S = 180

#: Desktop runtimes (``--runtime``, else ``CUALITE_RUNTIME``, else enroot;
#: runtime/README.md). ``enroot``: ``enroot start`` on this host, with or without
#: Slurm, each desktop in its own network namespace. ``pyxis`` (explicit opt-in):
#: each desktop is an ``srun --container-image`` step of the service's Slurm job
#: on the node's network, so the desktops are not isolated from each other.
RUNTIMES = ("enroot", "pyxis")
DEFAULT_RUNTIME = "enroot"
DOCKER_RUN_SLACK_S = 30

_DROP_ENV = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "VLM_API_KEY",
    "CUA_LITE_ENV_SERVER_URL",
    "SGLANG_SERVER_URL",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
)


def host_platform() -> str:
    machine = platform.machine()
    if machine not in pins.IMAGES:
        raise RunnerError(f"no pinned desktop image for {machine}")
    return machine


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def verify_checkout(cfg: CuaLiteConfig, pinned_commit: str) -> str:
    """The checkout's HEAD; refuses another commit, modified tracked files or no venv."""
    try:
        head = _git(cfg.cua_lite_dir, "rev-parse", "HEAD")
        dirty = _git(cfg.cua_lite_dir, "status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RunnerError(f"{cfg.cua_lite_dir} is not a git checkout: {exc}") from exc
    if head != pinned_commit:
        raise RunnerError(
            f"cua-lite checkout is at {head}, the service pins {pinned_commit}"
        )
    if dirty:
        raise RunnerError(f"cua-lite checkout has modified files:\n{dirty}")
    if not cfg.python.is_file():
        raise RunnerError(f"{cfg.python} missing: create the checkout's .venv")
    return head


#: Rootfs digests already computed on this node, by the squashfs's sha256
#: (under ``work_root``): unpacking the image for its digest takes far longer
#: than hashing the squashfs.
IMAGE_DIGEST_CACHE = "image_digests.json"


def _rootfs_digest(cfg: CuaLiteConfig, sqsh_sha256: str) -> str:
    """The squashfs's rootfs digest (``image_digest``), cached under its sha256."""
    cache_path = cfg.work_root / IMAGE_DIGEST_CACHE
    try:
        cache = json.loads(cache_path.read_text())
    except (OSError, ValueError):
        # No cache yet, or an unreadable one: compute the digest and rewrite it.
        cache = {}
    key = f"{image_digest.DIGEST_VERSION}:{sqsh_sha256}"
    if key not in cache:
        try:
            cache[key] = image_digest.squashfs_digest(cfg.image_sqsh, cfg.work_root)
        except (OSError, RuntimeError) as exc:
            raise RunnerError(
                f"cannot compute the rootfs digest of {cfg.image_sqsh}: {exc}"
            ) from exc
        cfg.work_root.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=1))
    return cache[key]


def verify_image(cfg: CuaLiteConfig, machine: str) -> str:
    """Refuse an image that is not the pinned one; return the squashfs's sha256 for the run's records.

    The image record (``--image-json``) must carry the pinned docker image id and
    the squashfs (``--image-sqsh``) the pinned rootfs digest, which every
    ``enroot import`` of that image has (``image_digest``). The squashfs's own
    sha256 differs from import to import, so it is recorded, not pinned.
    """
    pin = pins.IMAGES[machine]
    record = json.loads(cfg.image_json.read_text())
    record = record[0] if isinstance(record, list) else record
    if record.get("Id") != pin.docker_image_id:
        raise RunnerError(
            f"{cfg.image_json} describes image {record.get('Id')}; the pin for "
            f"{machine} is {pin.docker_image_id}"
        )
    if pin.rootfs_digest is None:
        raise RunnerError(
            f"pins.py has no rootfs digest for {machine}: compute it from the pinned "
            f"image with `python -m cua_lite_service.image_digest {cfg.image_sqsh}`"
        )
    digest = sha256_file(cfg.image_sqsh)
    rootfs = _rootfs_digest(cfg, digest)
    if rootfs != pin.rootfs_digest:
        raise RunnerError(
            f"{cfg.image_sqsh} has rootfs digest {rootfs}; the pin for {machine} is "
            f"{pin.rootfs_digest} (another image, or a modified one)"
        )
    return digest


def known_tasks(cfg: CuaLiteConfig) -> dict[str, str | None]:
    """The pinned eval catalog's task ids, each with its ``exclude_reason`` (None
    for a scored task). Refuses a missing catalog or one that is not the pin."""
    path = cfg.cua_lite_dir / EVAL_CATALOG
    if not path.is_file():
        raise RunnerError(
            f"{path} missing: provision the checkout's lite.osworld env once "
            "(README, 'Node setup')"
        )
    digest = sha256_file(path)
    if digest != pins.EVAL_CATALOG_SHA256:
        raise RunnerError(
            f"{path} has sha256 {digest}; the pin is {pins.EVAL_CATALOG_SHA256}"
        )
    tasks: dict[str, str | None] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        others = (row.get("metadata") or {}).get("others") or {}
        tasks[str(row["task_id"])] = others.get("exclude_reason") or None
    return tasks


def check_evaluators(cfg: CuaLiteConfig) -> str:
    """The pinned OSWorld evaluator package (``desktop_env``) in the checkout's venv,
    which grades every episode; without it CUA-Lite would refuse each task. Also
    ``pyarrow`` (CUA-Lite's ``data`` extra): each shard's task list is a parquet
    file written with that venv, so without it no episode starts."""
    proc = subprocess.run(
        [
            str(cfg.python),
            "-c",
            "import desktop_env, pyarrow, importlib.metadata as m\n"
            "try:\n print(m.version('osworld'))\n"
            "except m.PackageNotFoundError:\n print('unknown')",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RunnerError(
            "the checkout's venv lacks the OSWorld evaluators (desktop_env) or "
            "pyarrow: install CUA-Lite's gym and data extras and provision the "
            f"lite.osworld env (README, 'Node setup'): {proc.stderr.strip()[-300:]}"
        )
    return proc.stdout.strip()


def srun_has_pyxis() -> bool:
    """Whether this node's ``srun`` has the pyxis plugin (its ``--container-image`` option)."""
    srun = shutil.which("srun")
    if srun is None:
        return False
    try:
        out = subprocess.run(
            [srun, "--help"], capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "--container-image" in out.stdout + out.stderr


def resolve_runtime(
    requested: str,
    environ: Mapping[str, str] | None = None,
    has_pyxis: Callable[[], bool] = srun_has_pyxis,
) -> tuple[str, str]:
    """The desktop runtime this service uses, and why: ``("enroot" | "pyxis", reason)``.

    ``pyxis`` is refused outside a Slurm job (``SLURM_JOB_ID`` and
    ``SLURMD_NODENAME`` set), since its desktops are steps of the service's own
    job, and when this node's ``srun`` has no pyxis plugin, so that a missing
    plugin stops the service at startup rather than at the first desktop.
    """
    env = os.environ if environ is None else environ
    if requested not in RUNTIMES:
        raise RunnerError(
            f"unknown desktop runtime {requested!r}; choose one of {', '.join(RUNTIMES)}"
        )
    if requested == "enroot":
        return "enroot", "each desktop in its own network namespace"
    job = env.get("SLURM_JOB_ID") if env.get("SLURMD_NODENAME") else None
    if not job:
        raise RunnerError(
            "the pyxis runtime starts each desktop as an srun step of the service's "
            "Slurm job: run the service inside a job (SLURM_JOB_ID and SLURMD_NODENAME "
            "are unset here), or use --runtime enroot"
        )
    if not has_pyxis():
        raise RunnerError(
            "the pyxis runtime needs srun's pyxis plugin, but this node's srun has "
            "no --container-image option: use --runtime enroot"
        )
    return "pyxis", (
        f"requested, Slurm job {job}; desktops share the node's network and are "
        "not isolated from each other"
    )


def prepare_node(cfg: CuaLiteConfig, log: Path, runtime: str) -> dict[str, str]:
    """Prepare the node's desktop runtime (``pyxis`` or ``enroot``) once; returns the runtime env."""
    with open(log, "ab") as out:
        proc = subprocess.run(
            [
                "bash",
                str(RUNTIME_DIR / "prepare_node.sh"),
                str(cfg.image_sqsh),
                str(cfg.image_json),
                str(cfg.work_root),
            ],
            stdout=out,
            stderr=subprocess.STDOUT,
            env={**os.environ, "CUALITE_RUNTIME": runtime},
        )
    if proc.returncode != 0:
        raise RunnerError(f"prepare_node.sh exited {proc.returncode}; see {log}")
    env: dict[str, str] = {}
    for line in (cfg.work_root / "runtime.env").read_text().splitlines():
        key, _, value = line.partition("=")
        if key:
            env[key] = value
    if env.get("CUALITE_RUNTIME") != runtime:
        raise RunnerError(
            f"prepare_node.sh set up {env.get('CUALITE_RUNTIME')!r}, not the {runtime!r} runtime; see {log}"
        )
    return env


def start_pool(
    runtime_env: dict[str, str], log: Path, *, target: int = 16, par: int = 8
) -> subprocess.Popen | None:
    """In ``pool`` rootfs mode (no squashfuse on the node), keep ``target`` desktop
    rootfs unpacked ahead of use and delete used ones (``runtime/capool.py``)."""
    if runtime_env.get("CUALITE_ROOTFS_MODE") != "pool":
        return None
    base = runtime_env["ARMGP_BASE"]
    return subprocess.Popen(
        [
            "/usr/bin/python3",
            "-I",
            str(RUNTIME_DIR / "capool.py"),
            base,
            "--image",
            "desktop",
            "--target",
            str(target),
            "--par",
            str(par),
            "--trash-par",
            "4",
            "--stop",
            str(Path(base) / "pool" / "STOP"),
        ],
        env={**os.environ, **runtime_env},
        stdin=subprocess.DEVNULL,
        stdout=open(log, "ab"),  # noqa: SIM115 - owned by the child for its lifetime
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def fill_pool(
    runtime_env: dict[str, str],
    ready: int,
    timeout_s: float,
    cancelled: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    """Pool mode: raise the pool's target to ``ready`` and wait (at most
    ``timeout_s``, and only until ``cancelled()``) until that many rootfs are
    unpacked, so a run's first wave of desktops all start from the pool."""
    pdir = Path(runtime_env["ARMGP_BASE"]) / "pool" / "desktop"
    pdir.mkdir(parents=True, exist_ok=True)
    set_pool_target(runtime_env, ready)
    t0 = time.monotonic()
    count = 0
    while time.monotonic() - t0 < timeout_s and not cancelled():
        count = sum(1 for m in pdir.iterdir() if m.name.endswith(".ready"))
        if count >= ready:
            break
        time.sleep(2)
    return {
        "ready": count,
        "wanted": ready,
        "waited_s": round(time.monotonic() - t0, 1),
    }


def set_pool_target(runtime_env: dict[str, str], target: int) -> None:
    pdir = Path(runtime_env["ARMGP_BASE"]) / "pool" / "desktop"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "TARGET").write_text(f"{target}\n")


def stop_pool(runtime_env: dict[str, str], pool: subprocess.Popen | None) -> None:
    if pool is None:
        return
    stop = Path(runtime_env["ARMGP_BASE"]) / "pool" / "STOP"
    stop.parent.mkdir(parents=True, exist_ok=True)
    stop.touch()
    try:
        pool.wait(timeout=120)
    except subprocess.TimeoutExpired:
        pool.kill()


def reap(runtime_env: dict[str, str]) -> str:
    """Stop every desktop of this node's runtime (after a run, or a cancel)."""
    proc = subprocess.run(
        [
            "/usr/bin/python3",
            "-I",
            str(RUNTIME_DIR / "capreap.py"),
            runtime_env["ARMGP_BASE"],
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    return (proc.stdout + proc.stderr).strip()


# The split of every prompt-data row: "eval", as in CUA-Lite's own
# data/eval_216.prompt_data.parquet. CUA-Lite injects a per-task seed into
# the env and the sampling of any other split; an eval row keeps the
# registered task as it is. Episodes are written under <log root>/eval/.
PROMPT_SPLIT = "eval"
# A task's one episode: CUA-Lite writes sample_<i> for i < --group-size, which
# the service sets to 1; a retry (--max-attempts) rewrites the same directory.
SAMPLE_DIR = "sample_00"


def write_prompt_data(cfg: CuaLiteConfig, task_ids: list[str], path: Path) -> None:
    """The rollout's ``--prompt-data``: one row per task, ``env_key lite.osworld@<id>``."""
    rows = [{"env_key": f"{ENV_ID}@{t}", "split": PROMPT_SPLIT} for t in task_ids]
    subprocess.run(
        [
            str(cfg.python),
            "-c",
            "import sys, json, pandas as pd;"
            "pd.DataFrame({'metadata': json.loads(sys.argv[1])}).to_parquet(sys.argv[2])",
            json.dumps(rows),
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def sampling_kwargs(generation_params: dict[str, Any]) -> dict[str, Any]:
    """The request's sampling as CUA-Lite ``--sampling-kwargs`` (``max_tokens`` -> ``max_new_tokens``)."""
    out = {k: v for k, v in generation_params.items() if k != "max_tokens"}
    if "max_tokens" in generation_params:
        out["max_new_tokens"] = generation_params["max_tokens"]
    return out


def rollout_command(
    cfg: CuaLiteConfig,
    *,
    model: str,
    server_url: str,
    generation_params: dict[str, Any],
    prompt_data: Path,
    log_root: Path,
    concurrency: int,
    max_turns: int,
    max_attempts: int,
) -> list[str]:
    """One ``scripts/rollout.py`` process over ``prompt_data`` (one attempt per task
    by default; a desktop that fails to start is retried by ``max_attempts``)."""
    entry = pins.MODELS.get(model)
    if entry is None:
        raise RunnerError(
            f"no CUA-Lite agent for model {model!r}; known: {sorted(pins.MODELS)}"
        )
    return [
        str(cfg.python),
        "scripts/rollout.py",
        "--model-id",
        entry.model_id,
        "--served-model-name",
        model,
        "--backend",
        "openai",
        "--server-url",
        server_url,
        "--env-id",
        ENV_ID,
        "--prompt-data",
        str(prompt_data),
        "--config-path",
        entry.config_path,
        "--sampling-kwargs",
        json.dumps(sampling_kwargs(generation_params)),
        "--env-kwargs",
        json.dumps({"max_steps": max_turns}),
        "--log-root",
        str(log_root),
        "--concurrency",
        str(concurrency),
        "--group-size",
        "1",
        "--max-attempts",
        str(max_attempts),
        "--save-video",
        "false",
        "--save-gif",
        "false",
        "--save-data",
        "true",
    ]


def write_env_config(cfg: CuaLiteConfig, post_action_delay_s: float, out: Path) -> Path:
    """The env's default.yaml with ``post_action_delay`` set (everything else as pinned)."""
    text = (cfg.cua_lite_dir / ENV_CONFIG).read_text()
    new, n = _POST_ACTION_DELAY.subn(
        lambda m: f"{m.group(1)}{post_action_delay_s:g}{m.group(3)}", text
    )
    if n != 1:
        raise RunnerError(
            f"{ENV_CONFIG} has {n} post_action_delay lines (expected 1); "
            "cannot set the post-action delay"
        )
    out.write_text(new)
    return out


def post_action_delay(cfg: CuaLiteConfig, env: dict[str, str]) -> float | None:
    """The post-action delay the rollouts run with (the config ``env`` selects)."""
    path = Path(env.get(CONFIG_ENV_VAR) or cfg.cua_lite_dir / ENV_CONFIG)
    try:
        match = _POST_ACTION_DELAY.search(path.read_text())
        return float(match.group(2)) if match else None
    except (OSError, ValueError):
        return None


def rollout_env(
    cfg: CuaLiteConfig,
    runtime_env: dict[str, str],
    *,
    api_key: str | None,
    shim_state: Path,
    env_config: Path | None = None,
) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _DROP_ENV}
    env.update(runtime_env)
    env.update(
        PATH=f"{RUNTIME_DIR}:{cfg.python.parent}:{env.get('PATH', '/usr/bin:/bin')}",
        # The checkout is the package (scripts/rollout.py imports ``lite``); it
        # need not be installed into its venv.
        PYTHONPATH=str(cfg.cua_lite_dir),
        ARMGP_SHIM_STATE=str(shim_state),
        HF_HOME=str(cfg.hf_home),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONUNBUFFERED="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        # The graders need no GPU. easyocr (compare_image_text) defaults to
        # gpu=True and, seeing the GPUs the model server holds, wraps itself in
        # DataParallel; its cross-GPU broadcast segfaulted rollout.py.
        CUDA_VISIBLE_DEVICES="",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )
    env.update(cfg.extra_env)
    if cfg.hf_token:
        env["HF_TOKEN"] = cfg.hf_token
    # CUA-Lite waits longer for ``docker run`` than the shim waits for the desktop,
    # so the shim gives up first: it stops the desktop and says why, and a slow
    # start is not abandoned while it completes.
    shim_s = float(env.setdefault("CAPSHIM_RUN_TIMEOUT", str(SHIM_RUN_TIMEOUT_S)))
    env.setdefault("LITE_DOCKER_RUN_TIMEOUT_S", f"{shim_s + DOCKER_RUN_SLACK_S:g}")
    if env_config is not None:
        env[CONFIG_ENV_VAR] = str(env_config)
    if api_key:
        env["LITE_OPENAI_API_KEY"] = api_key
    return env


def read_episodes(log_root: Path) -> list[dict[str, Any]]:
    """Every resolved episode under a rollout's log root (``eval/<id>/sample_00/summary.json``)."""
    out = []
    for path in sorted(log_root.glob(f"{PROMPT_SPLIT}/*/{SAMPLE_DIR}/summary.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        reward = data.get("episode_return")
        # A terminal error (the desktop or the task setup failed; CUA-Lite does
        # not retry it) leaves a summary with ``error``: no score, not a zero.
        error = data.get("error")
        out.append(
            {
                "task_id": path.parent.parent.name,
                "sample": path.parent.name,
                "reward": None
                if error is not None
                else (float(reward) if isinstance(reward, int | float) else None),
                "error": None if error is None else _last_line(error),
                "turns": data.get("n_turns"),
                "terminated": data.get("terminated"),
                "truncated": data.get("truncated"),
                # CUA-Lite starts this clock before the episode waits for a
                # rollout slot, so it includes queueing; the model and action
                # totals below are the episode's own time.
                "seconds": data.get("duration_seconds"),
                "model_seconds": _timing(data, "predict_seconds_total"),
                "action_seconds": _timing(
                    data, "act_seconds_total", "observe_seconds_total"
                ),
                "timing": data.get("timing"),
            }
        )
    return out


def _last_line(error: Any) -> str:
    """The error's last line (a traceback's exception), or a placeholder if blank."""
    lines = str(error).strip().splitlines()
    return lines[-1][:300] if lines else "error without a message"


def _timing(summary: dict[str, Any], *keys: str) -> float | None:
    timing = summary.get("timing")
    if not isinstance(timing, dict):
        return None
    total = 0.0
    for key in keys:
        value = timing.get(key)
        if not isinstance(value, int | float):
            return None
        total += value
    return round(total, 2)


def finished_episodes(run_dir: Path) -> int:
    return sum(
        1 for _ in run_dir.glob(f"shards/*/{PROMPT_SPLIT}/*/{SAMPLE_DIR}/summary.json")
    )
