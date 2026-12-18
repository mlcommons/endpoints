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

"""One OSWorld run: preflight of the external server, then the episodes."""

from __future__ import annotations

import atexit
import logging
import os
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import msgspec.json

from . import cua_lite, pins
from .artifacts import atomic_write_bytes, redact_text
from .config import CuaLiteConfig
from .preflight import PreflightError, endpoint_reachable, served_model
from .process import CancellationToken, RunCancelled, RunnerError, run_logged
from .schemas import RunRequest
from .shards import Shard, ShardOutcome, plan_shards, run_all

logger = logging.getLogger(__name__)
PhaseCallback = Callable[[str], None]


class RunnerProtocol(Protocol):
    def run(
        self,
        request: RunRequest,
        run_dir: Path,
        cancel_token: CancellationToken,
        on_phase: PhaseCallback,
    ) -> dict[str, Any]: ...

    def trials_completed(self, run_dir: Path) -> int: ...

    def health(self) -> dict[str, Any]: ...

    def check_endpoint(
        self, endpoint_url: str, api_key: str | None
    ) -> dict[str, Any]: ...


def _write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(path, msgspec.json.encode(value))


class CuaLiteRunner:
    """Runs CUA-Lite rollouts on this node; verified against the pins at construction.

    Construction also prepares the node's desktop runtime (one pre-patched
    squashfs, ``runtime/prepare_node.sh``), so the first run starts at once.
    """

    def __init__(
        self,
        cfg: CuaLiteConfig,
        *,
        verify_image: bool = True,
        pinned_commit: str = pins.CUA_LITE_COMMIT,
        log_dir: Path | None = None,
        prepare: bool = True,
    ):
        self.cfg = cfg
        self.platform = cua_lite.host_platform()
        self.commit = cua_lite.verify_checkout(cfg, pinned_commit)
        self.image_sha256 = (
            cua_lite.verify_image(cfg, self.platform) if verify_image else None
        )
        self.tasks = cua_lite.known_tasks(cfg)
        self.runtime_env: dict[str, str] = {}
        self.pool: subprocess.Popen | None = None
        self.evaluators: str | None = None
        # The desktop runtime ("enroot" or "pyxis") and why it was chosen.
        self.runtime: str | None = None
        self.runtime_reason: str | None = None
        if prepare:
            self.evaluators = cua_lite.check_evaluators(cfg)
            self.runtime, self.runtime_reason = cua_lite.resolve_runtime(cfg.runtime)
            if self.runtime == "pyxis":
                logger.warning(
                    "Desktop runtime pyxis: every desktop shares this node's network, "
                    "so the desktops are not isolated from each other (a command run "
                    "in one episode can reach another episode's desktop ports)"
                )
            log = (log_dir or cfg.work_root) / "prepare_node.log"
            self.runtime_env = cua_lite.prepare_node(cfg, log, self.runtime)
        # Pool rootfs mode unpacks desktop root filesystems in the background.
        # It starts with the first run, not here: the service is started before
        # the benchmark's performance phase, which it must not slow down.
        self._pool_log = (log_dir or cfg.work_root) / "rootfs_pool.log"
        self._lock = threading.Lock()

    def _ensure_pool(self) -> None:
        """Start the rootfs pool (pool rootfs mode only) if it is not running yet."""
        if self.pool is not None or not self.runtime_env:
            return
        self.pool = cua_lite.start_pool(
            self.runtime_env,
            self._pool_log,
            target=self.cfg.max_desktops_per_process,
            par=4,
        )
        if self.pool is not None:
            atexit.register(cua_lite.stop_pool, self.runtime_env, self.pool)

    def health(self) -> dict[str, Any]:
        """The service's own state; contacts nothing (``/health`` is public)."""
        return {
            "platform": self.platform,
            "cua_lite_commit": self.commit,
            "image_sqsh_sha256": self.image_sha256,
            "env_id": cua_lite.ENV_ID,
            "eval_catalog_sha256": pins.EVAL_CATALOG_SHA256,
            "osworld_evaluators": self.evaluators,
            "models": sorted(pins.MODELS),
            "tasks_known": len(self.tasks),
            "tasks_scored": sum(1 for r in self.tasks.values() if r is None),
            "runtime": self.runtime,
            "runtime_reason": self.runtime_reason,
            "rootfs_mode": self.runtime_env.get("CUALITE_ROOTFS_MODE"),
        }

    def check_endpoint(self, endpoint_url: str, api_key: str | None) -> dict[str, Any]:
        """Whether the endpoint answers ``GET /v1/models`` with this key (no generation)."""
        error = endpoint_reachable(
            endpoint_url.rstrip("/").removesuffix("/v1"), api_key=api_key
        )
        return {"endpoint_reachable": error is None, "endpoint_error": error}

    def trials_completed(self, run_dir: Path) -> int:
        return cua_lite.finished_episodes(run_dir)

    def _preflight(self, request: RunRequest, run_dir: Path) -> None:
        """Checks before any desktop starts, recorded in ``preflight.json``."""
        checks: list[dict[str, Any]] = []

        def check(name: str, fn: Callable[[], Any]) -> Any:
            try:
                detail = fn()
            except (PreflightError, RunnerError, OSError, ValueError) as exc:
                checks.append({"name": name, "ok": False, "detail": str(exc)})
                raise PreflightError(f"{name}: {exc}") from exc
            checks.append({"name": name, "ok": True, "detail": detail})
            return detail

        def platform() -> str:
            if request.platform and request.platform != self.platform:
                raise PreflightError(
                    f"service runs on {self.platform}; the request asks for {request.platform}"
                )
            return self.platform

        def tasks() -> dict[str, Any]:
            missing = [t for t in request.task_ids if t not in self.tasks]
            if missing:
                raise PreflightError(f"unknown tasks: {missing[:10]}")
            # CUA-Lite's catalog keeps tasks its own evals leave out (infeasible,
            # Google login, live-site drift, a broken upstream grader); a
            # requested one still runs, and the result names it with its reason.
            return {
                "tasks": len(request.task_ids),
                "excluded_by_cua_lite": _excluded(request.task_ids, self.tasks),
            }

        def model() -> str:
            if request.model_name not in pins.MODELS:
                raise PreflightError(
                    f"no CUA-Lite agent for {request.model_name!r}; known: {sorted(pins.MODELS)}"
                )
            return pins.MODELS[request.model_name].model_id

        try:
            check("platform", platform)
            check(
                "runtime",
                lambda: {"runtime": self.runtime, "reason": self.runtime_reason},
            )
            check("tasks", tasks)
            check("agent", model)
            entry = check(
                "served_model",
                lambda: served_model(
                    request.endpoint_url,
                    request.endpoint_api_key,
                    request.model_name,
                    self.cfg.min_max_model_len,
                ),
            )
        finally:
            _write_json(
                run_dir / "preflight.json",
                {"ok": all(c["ok"] for c in checks), "checks": checks},
            )
        _write_json(
            run_dir / "server_record.json",
            {
                "endpoint_url": request.endpoint_url,
                "model": request.model_name,
                "served_model": entry,
                "cua_lite_commit": self.commit,
                "image_sqsh_sha256": self.image_sha256,
                "env_id": cua_lite.ENV_ID,
                "eval_catalog_sha256": pins.EVAL_CATALOG_SHA256,
                "osworld_evaluators": self.evaluators,
                "platform": self.platform,
                "runtime": self.runtime,
            },
        )

    def run(
        self,
        request: RunRequest,
        run_dir: Path,
        cancel_token: CancellationToken,
        on_phase: PhaseCallback,
    ) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            raise RunnerError("a run is already active on this node")
        try:
            return self._run(request, run_dir, cancel_token, on_phase)
        finally:
            try:
                if self.runtime_env:
                    self._reap(run_dir)
            finally:
                self._lock.release()

    def _reap(self, run_dir: Path) -> None:
        """Stop the run's desktops; a failed reap is logged, not raised, so it
        neither replaces the run's outcome nor leaves the node locked."""
        try:
            text = cua_lite.reap(self.runtime_env)
        except (OSError, subprocess.SubprocessError, KeyError) as exc:
            text = f"reap failed: {type(exc).__name__}: {exc}"
            logger.error("Reaping the desktops of %s failed: %s", run_dir, exc)
        (run_dir / "reap.log").write_text(text + "\n")

    def _run(
        self,
        request: RunRequest,
        run_dir: Path,
        cancel_token: CancellationToken,
        on_phase: PhaseCallback,
    ) -> dict[str, Any]:
        cfg = self.cfg
        secrets = {request.endpoint_api_key or ""}
        on_phase("preflight")
        try:
            self._preflight(request, run_dir)
        except PreflightError as exc:
            raise RunnerError(f"preflight refused the run: {exc}") from exc
        if cancel_token.is_cancelled():
            raise RunCancelled("cancelled")

        env_config = None
        if request.post_action_delay_s is not None:
            env_config = cua_lite.write_env_config(
                cfg, request.post_action_delay_s, run_dir / "osworld_config.yaml"
            )
        delay = cua_lite.post_action_delay(
            cfg,
            {cua_lite.CONFIG_ENV_VAR: str(env_config)}
            if env_config
            else {**os.environ, **cfg.extra_env},
        )

        on_phase("trials")
        shards_root = run_dir / "shards"
        shards = plan_shards(
            request.task_ids, request.concurrency, cfg.max_desktops_per_process
        )

        def run_shard(shard: Shard, log_root: Path) -> int:
            prompt = log_root / "prompt.parquet"
            cua_lite.write_prompt_data(cfg, list(shard.task_ids), prompt)
            cmd = cua_lite.rollout_command(
                cfg,
                model=request.model_name,
                server_url=request.endpoint_url,
                generation_params=request.generation_params,
                prompt_data=prompt,
                log_root=log_root,
                concurrency=shard.concurrency,
                max_turns=request.max_turns,
                max_attempts=cfg.max_attempts,
            )
            env = cua_lite.rollout_env(
                cfg,
                self.runtime_env,
                api_key=request.endpoint_api_key,
                shim_state=Path(self.runtime_env.get("ARMGP_BASE", str(cfg.work_root)))
                / "shimstate"
                / f"{run_dir.name}-{shard.name}",
                env_config=env_config,
            )
            return run_logged(
                cmd,
                _raw_log(run_dir, shard),
                cwd=cfg.cua_lite_dir,
                env=env,
                timeout_s=cfg.run_timeout_s,
                cancel_token=cancel_token,
            )

        started = time.time()
        pool_fill = None
        self._ensure_pool()
        if self.pool is not None:
            # Every desktop of the first wave starts from an unpacked rootfs;
            # afterwards half the concurrency stays ready (node-local disk).
            pool_fill = cua_lite.fill_pool(
                self.runtime_env,
                request.concurrency,
                1800,
                cancelled=cancel_token.is_cancelled,
            )
            _write_json(run_dir / "pool_fill.json", pool_fill)
            if cancel_token.is_cancelled():
                raise RunCancelled("cancelled")
            cua_lite.set_pool_target(
                self.runtime_env,
                max(2, (request.concurrency + 1) // 2),
            )
        try:
            outcomes = run_all(shards, shards_root, run_shard)
        finally:
            _merge_logs(run_dir, shards, secrets)
        if cancel_token.is_cancelled():
            raise RunCancelled("cancelled")
        return self._summarize(
            request, run_dir, outcomes, time.time() - started, post_action_delay_s=delay
        )

    def _summarize(
        self,
        request: RunRequest,
        run_dir: Path,
        outcomes: list[ShardOutcome],
        seconds: float,
        *,
        post_action_delay_s: float | None = None,
    ) -> dict[str, Any]:
        episodes: list[dict[str, Any]] = []
        shard_records: list[dict[str, Any]] = []
        for outcome in outcomes:
            mine = [
                e
                for e in cua_lite.read_episodes(outcome.jobs_dir)
                if e["task_id"] in outcome.shard.task_ids
            ]
            for episode in mine:
                episode["shard"] = outcome.shard.index
            episodes += mine
            shard_records.append(_shard_record(outcome, mine))
        if not episodes:
            ends = ", ".join(
                f"{r['shard']}: exit {r['exit_code']}"
                + (f" ({r['error']})" if r["error"] else "")
                for r in shard_records
            )
            raise RunnerError(
                f"no episode finished in any shard ({ends}); "
                "without a finished episode there is nothing to score; see rollout.log"
            )
        apps = _task_apps(request)
        for episode in episodes:
            episode["app"] = apps.get(episode["task_id"], "")
        expected = len(request.task_ids)
        scored = {e["task_id"] for e in episodes if e["reward"] is not None}
        unscored = sorted(set(request.task_ids) - scored)
        result = {
            "trials": episodes,
            "trials_expected": expected,
            "trials_reported": len(episodes),
            "trials_errored": len(unscored),
            "tasks_unscored": unscored,
            # Requested tasks CUA-Lite's catalog marks with an exclude_reason
            # (they ran and count in the mean like any other task).
            "tasks_excluded_by_cua_lite": _excluded(request.task_ids, self.tasks),
            "mean_reward": _reward_sum(episodes) / expected,
            "success_rate": sum(1 for e in episodes if (e["reward"] or 0) >= 1.0)
            / expected,
            "by_app": _by_app(episodes, request.task_ids, apps),
            "turns_mean": _mean([e["turns"] for e in episodes]),
            # Wall time per episode as CUA-Lite records it, slot wait included.
            "episode_seconds_mean": _mean([e["seconds"] for e in episodes]),
            # Time each episode spent waiting on the model / acting on its desktop.
            "model_seconds_mean": _mean([e.get("model_seconds") for e in episodes]),
            "action_seconds_mean": _mean([e.get("action_seconds") for e in episodes]),
            "shards": shard_records,
            "shards_failed": [r["shard"] for r in shard_records if r["failed"]],
            "seconds": round(seconds, 1),
            "run_dir": str(run_dir),
            "generation_params": request.generation_params,
            "max_turns": request.max_turns,
            "concurrency": request.concurrency,
            "post_action_delay_s": post_action_delay_s,
            "max_desktops_per_process": self.cfg.max_desktops_per_process,
            "max_attempts": self.cfg.max_attempts,
            "runtime": self.runtime,
            "rootfs_mode": self.runtime_env.get("CUALITE_ROOTFS_MODE"),
            "cua_lite_commit": self.commit,
            "image_sqsh_sha256": self.image_sha256,
            "env_id": cua_lite.ENV_ID,
            "eval_catalog_sha256": pins.EVAL_CATALOG_SHA256,
            "osworld_evaluators": self.evaluators,
            "platform": self.platform,
        }
        _write_json(run_dir / "osworld_results.json", result)
        rows = [
            "task_id\tapp\tshard\treward\tturns\tseconds\tmodel_seconds\taction_seconds\terror"
        ] + [
            f"{e['task_id']}\t{e['app']}\t{e['shard']}"
            f"\t{'' if e['reward'] is None else e['reward']}\t{e['turns']}\t{e['seconds']}"
            f"\t{_cell(e.get('model_seconds'))}\t{_cell(e.get('action_seconds'))}"
            f"\t{e.get('error') or ''}"
            for e in episodes
        ]
        (run_dir / "trials.tsv").write_text("\n".join(rows) + "\n")
        return result


def _raw_log(run_dir: Path, shard: Shard) -> Path:
    return run_dir / f"rollout.{shard.name}.raw.log"


def _merge_logs(run_dir: Path, shards: list[Shard], secrets: set[str]) -> None:
    """One redacted ``rollout.log`` with every shard's output under a header."""
    parts: list[str] = []
    for shard in shards:
        raw = _raw_log(run_dir, shard)
        if not raw.exists():
            continue
        parts.append(
            f"==== {shard.name}: {len(shard.task_ids)} tasks, "
            f"{shard.concurrency} desktops ====\n"
            + redact_text(raw.read_text(errors="replace"), secrets)
        )
        raw.unlink()
    if parts:
        (run_dir / "rollout.log").write_text("\n".join(parts))


def _excluded(task_ids: list[str], known: dict[str, str | None]) -> dict[str, str]:
    return {t: r for t in task_ids if (r := known.get(t)) is not None}


def _cell(value: Any) -> str:
    return "" if value is None else str(value)


def _mean(values: list[Any]) -> float | None:
    nums = [v for v in values if isinstance(v, int | float)]
    return round(sum(nums) / len(nums), 3) if nums else None


def _reward_sum(episodes: list[dict[str, Any]]) -> float:
    return sum(e["reward"] or 0.0 for e in episodes)


def _task_apps(request: RunRequest) -> dict[str, str]:
    return dict(zip(request.task_ids, request.task_apps or [], strict=False))


def _by_app(
    episodes: list[dict[str, Any]], task_ids: list[str], apps: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """Mean reward per app over the requested tasks (an unscored task counts 0)."""
    if not apps:
        return {}
    tasks: dict[str, int] = {}
    for task in task_ids:
        tasks[apps.get(task, "")] = tasks.get(apps.get(task, ""), 0) + 1
    out: dict[str, dict[str, Any]] = {}
    for app, count in sorted(tasks.items()):
        mine = [e for e in episodes if e["app"] == app]
        out[app] = {
            "tasks": count,
            "trials_reported": len(mine),
            "mean_reward": _reward_sum(mine) / count,
        }
    return out


def _shard_record(
    outcome: ShardOutcome, episodes: list[dict[str, Any]]
) -> dict[str, Any]:
    expected = len(outcome.shard.task_ids)
    error = outcome.error
    return {
        "shard": outcome.shard.index,
        "task_ids": list(outcome.shard.task_ids),
        "concurrency": outcome.shard.concurrency,
        "trials_expected": expected,
        "trials_reported": len(episodes),
        "reward_sum": _reward_sum(episodes),
        "exit_code": outcome.exit_code,
        "error": None if error is None else f"{type(error).__name__}: {error}",
        "failed": error is not None or len(episodes) < expected,
        "log_root": str(outcome.jobs_dir),
    }
