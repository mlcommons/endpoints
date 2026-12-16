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

"""Service-backed OSWorld computer-use accuracy scorer (CUA-Lite's ``lite.osworld`` env, via the CUA-Lite service)."""

from __future__ import annotations

import http.client
import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from urllib import error as urllib_error
from urllib import request as urllib_request
from urllib.parse import urljoin, urlparse

import msgspec
from tqdm import tqdm

from ..dataset_manager.dataset import Dataset
from ..dataset_manager.predefined.cua_lite_osworld import CuaLiteOSWorld
from ..exceptions import SetupError
from ..utils.atomic_write import atomic_write_bytes
from .extractor import Extractor
from .scoring import Scorer

if TYPE_CHECKING:
    from ..config.schema import EndpointConfig, ModelParams

logger = logging.getLogger(__name__)

_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class _RejectRedirectHandler(urllib_request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib_request.build_opener(_RejectRedirectHandler())

# model_params field -> request field of the CUA-Lite agent. ignore_eos and the
# perf replay's per-row output lengths are never sent: with a forced output
# length the model keeps writing past its turn, and the agent executes the tool
# calls it invents there.
GENERATION_PARAM_MAP: dict[str, str] = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "max_new_tokens": "max_tokens",
}

# The service's own limits on a run request (``RunRequest`` in the service's
# ``schemas.py``), checked here so a bad value fails in preflight, before the
# performance phase. The service is a separate uv project left out of this
# package, so its schemas cannot be imported here; a unit test keeps these
# equal to the schema's bounds.
SERVICE_MAX_TURNS = 500
SERVICE_MAX_CONCURRENCY = 256
SERVICE_MAX_POST_ACTION_DELAY_S = 10.0


class _ServiceUnavailable(SetupError):
    """The service did not answer (connection error, timeout, HTTP 5xx); worth a retry."""


class CuaLiteOSWorldScorer(Scorer, scorer_id="cua_lite_osworld"):
    """Run OSWorld tasks through the CUA-Lite service against the benchmark endpoint.

    The service runs CUA-Lite's own rollout (agent loop, ``lite.osworld`` env and
    its OSWorld evaluators) with one desktop container per task on its own CPU
    allocation, querying the same endpoint and model as the performance phase.
    It is called from benchmark finalization, after the performance phase has
    finished. The score is the mean episode return over the requested tasks; a
    task whose episode never finished counts as 0 and marks the score incomplete.
    """

    REQUIRES_EXTRACTOR: ClassVar[bool] = False
    SKIP_ENDPOINT_PHASE: ClassVar[bool] = True
    NEEDS_ENDPOINT: ClassVar[bool] = True
    SERVICE_API_VERSION: ClassVar[str] = "v1"
    REQUIRED_SERVICE_CAPABILITIES: ClassVar[set[str]] = {
        "osworld.run",
        "osworld.cancel",
        "artifacts.download",
        "endpoint.preflight",
    }
    SAFE_ARTIFACT_NAMES: ClassVar[set[str]] = {
        "osworld_results.json",
        "preflight.json",
        "server_record.json",
        "trials.tsv",
        "rollout.log",
        "reap.log",
        "status.json",
    }
    PLATFORMS: ClassVar[set[str]] = {"x86_64", "aarch64"}
    DEFAULTS: ClassVar[dict[str, Any]] = {
        "task_set": "cua_lite_osworld_216",
        # The step limit cua_lite_osworld_216 was selected at (its tasks finish within
        # 100 steps). CUA-Lite's own lite.osworld recipe says 30.
        "max_turns": 100,
        "concurrency": 16,
        "service_timeout_s": 12 * 60 * 60,
        "poll_interval_s": 10.0,
        # Wait after each action before the screenshot. CUA-Lite's lite.osworld
        # config says 2.0 s; 0.5 s is the CUA-Lite gym eval's default (62 -> 35 min
        # at 32 desktops on its 256-task sample, score within run-to-run noise).
        "post_action_delay_s": 0.5,
    }
    # A poll the service does not answer (connection error, timeout, HTTP 5xx)
    # is retried, the wait doubling from poll_interval_s up to
    # POLL_RETRY_MAX_WAIT_S, until the run's deadline or until the service has
    # not answered for POLL_ERROR_WINDOW_S; then the run is cancelled.
    POLL_RETRY_MAX_WAIT_S: ClassVar[float] = 60.0
    POLL_ERROR_WINDOW_S: ClassVar[float] = 15 * 60.0

    def __init__(
        self,
        dataset_name: str,
        dataset: Dataset,
        report_dir: os.PathLike,
        extractor: type[Extractor] | None = None,
        ground_truth_column: str | None = "task_id",
        cua_lite_service_url: str | None = None,
        cua_lite_service_auth_token: str | None = None,
        task_set: str | None = None,
        num_tasks: int | None = None,
        max_turns: int | None = None,
        concurrency: int | None = None,
        platform: str | None = None,
        service_timeout_s: int | None = None,
        poll_interval_s: float | None = None,
        post_action_delay_s: float | None = None,
        model_params: ModelParams | None = None,
        endpoint_config: EndpointConfig | None = None,
    ):
        super().__init__(
            dataset_name=dataset_name,
            dataset=dataset,
            report_dir=report_dir,
            extractor=extractor,
            ground_truth_column=ground_truth_column or "task_id",
        )
        self.report_dir: Path = Path(report_dir).resolve()
        options = self._resolve_options(
            {
                "cua_lite_service_url": cua_lite_service_url,
                "cua_lite_service_auth_token": cua_lite_service_auth_token,
                "task_set": task_set,
                "num_tasks": num_tasks,
                "max_turns": max_turns,
                "concurrency": concurrency,
                "platform": platform,
                "service_timeout_s": service_timeout_s,
                "poll_interval_s": poll_interval_s,
                "post_action_delay_s": post_action_delay_s,
            }
        )
        self.service_url: str = options["cua_lite_service_url"]
        self.auth_token: str | None = options["cua_lite_service_auth_token"]
        self.task_set: str = options["task_set"]
        self.num_tasks: int | None = options["num_tasks"]
        self.max_turns: int = options["max_turns"]
        self.concurrency: int = options["concurrency"]
        self.platform: str | None = options["platform"]
        self.service_timeout_s: int = options["service_timeout_s"]
        self.poll_interval_s: float = options["poll_interval_s"]
        self.post_action_delay_s: float = options["post_action_delay_s"]
        self.model_params = model_params
        self.endpoint_config = endpoint_config
        self._breakdown: dict[str, Any] | None = None

    # ------------------------------------------------------------------ options

    @staticmethod
    def _normalize_service_url(value: Any) -> str:
        if value is None or str(value).strip() == "":
            raise SetupError(
                "accuracy_config.extras.cua_lite_service_url is required for "
                "cua_lite_osworld. Start the CUA-Lite service and pass its URL."
            )
        raw = str(value).strip()
        message = (
            "accuracy_config.extras.cua_lite_service_url must be an HTTP(S) "
            "service root URL with no path, query, or fragment"
        )
        try:
            parsed = urlparse(raw)
            _ = parsed.port
        except ValueError as exc:
            raise SetupError(message) from exc
        if (
            parsed.scheme not in {"http", "https"}
            or parsed.hostname is None
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.params
            or parsed.query
            or parsed.fragment
        ):
            raise SetupError(message)
        return parsed._replace(path="/").geturl()

    @staticmethod
    def _positive_int(
        extras: dict[str, Any], key: str, default: Any, maximum: int | None = None
    ) -> int | None:
        value = extras.get(key)
        if value is None or value == "":
            value = default
        if value is None:
            return None
        if isinstance(value, bool):
            raise SetupError(f"accuracy_config.extras.{key} must be an integer")
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise SetupError(
                f"accuracy_config.extras.{key} must be an integer; got {value!r}"
            ) from exc
        if parsed < 1:
            raise SetupError(f"accuracy_config.extras.{key} must be >= 1; got {parsed}")
        if maximum is not None and parsed > maximum:
            raise SetupError(
                f"accuracy_config.extras.{key} must be <= {maximum} (the CUA-Lite "
                f"service's limit); got {parsed}"
            )
        return parsed

    @classmethod
    def _resolve_options(cls, extras: dict[str, Any]) -> dict[str, Any]:
        options: dict[str, Any] = {
            "cua_lite_service_url": cls._normalize_service_url(
                extras.get("cua_lite_service_url")
            )
        }
        token = extras.get("cua_lite_service_auth_token")
        options["cua_lite_service_auth_token"] = (
            str(token) if token not in (None, "") else None
        )
        task_set = str(extras.get("task_set") or cls.DEFAULTS["task_set"])
        try:
            CuaLiteOSWorld.task_set_path(task_set)
        except ValueError as exc:
            raise SetupError(str(exc)) from exc
        options["task_set"] = task_set
        options["num_tasks"] = cls._positive_int(extras, "num_tasks", None)
        for key, maximum in (
            ("max_turns", SERVICE_MAX_TURNS),
            ("concurrency", SERVICE_MAX_CONCURRENCY),
            ("service_timeout_s", None),
        ):
            options[key] = cls._positive_int(extras, key, cls.DEFAULTS[key], maximum)
        poll = extras.get("poll_interval_s")
        poll = cls.DEFAULTS["poll_interval_s"] if poll is None else poll
        try:
            options["poll_interval_s"] = float(poll)
        except (TypeError, ValueError) as exc:
            raise SetupError(
                f"accuracy_config.extras.poll_interval_s must be numeric; got {poll!r}"
            ) from exc
        if options["poll_interval_s"] <= 0:
            raise SetupError("accuracy_config.extras.poll_interval_s must be > 0")
        delay: Any = extras.get("post_action_delay_s")
        if delay in (None, ""):
            delay = cls.DEFAULTS["post_action_delay_s"]
        options["post_action_delay_s"] = cls._delay(delay)
        platform = extras.get("platform")
        if platform not in (None, "") and platform not in cls.PLATFORMS:
            raise SetupError(
                f"accuracy_config.extras.platform must be one of "
                f"{sorted(cls.PLATFORMS)}; got {platform!r}"
            )
        options["platform"] = platform or None
        return options

    @staticmethod
    def _delay(value: Any) -> float:
        try:
            delay = float(value)
        except (TypeError, ValueError) as exc:
            raise SetupError(
                "accuracy_config.extras.post_action_delay_s must be numeric; "
                f"got {value!r}"
            ) from exc
        if not 0 <= delay <= SERVICE_MAX_POST_ACTION_DELAY_S:
            raise SetupError(
                "accuracy_config.extras.post_action_delay_s must be in "
                f"[0, {SERVICE_MAX_POST_ACTION_DELAY_S:g}]; got {delay}"
            )
        return delay

    @classmethod
    def dataset_loader_kwargs(cls, extras: dict[str, Any]) -> dict[str, Any]:
        """Select the configured task set for loading."""
        return {"task_set": cls._resolve_options(extras)["task_set"]}

    @classmethod
    def external_sample_count(cls, extras: dict[str, Any]) -> int | None:
        """Tasks run by the service (before clamping to the task-set size)."""
        try:
            num_tasks = cls._positive_int(extras, "num_tasks", None)
        except SetupError:
            return None
        return num_tasks

    @staticmethod
    def generation_params(model_params: ModelParams) -> dict[str, Any]:
        """The sampling fields the config sets in ``model_params``, sent each agent turn.

        A field the config leaves unset is not sent, so the agent's own setting
        applies (``max_new_tokens`` has a schema default that is not sent).
        """
        dumped = model_params.model_dump(exclude_unset=True, exclude_none=True)
        return {
            wire: dumped[field]
            for field, wire in GENERATION_PARAM_MAP.items()
            if field in dumped
        }

    # --------------------------------------------------------------------- HTTP

    @staticmethod
    def _http_json(
        url: str,
        *,
        method: str = "GET",
        payload: dict[str, Any] | None = None,
        timeout_s: float = 30.0,
        auth_token: str | None = None,
    ) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"
        data = None
        if payload is not None:
            data = msgspec.json.encode(payload)
            headers["Content-Type"] = "application/json"
        req = urllib_request.Request(url, data=data, headers=headers, method=method)
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=timeout_s) as resp:
                body = resp.read()
        except urllib_error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except (OSError, http.client.HTTPException):
                detail = "(error body unreadable)"  # the status code is reported
            error_cls = _ServiceUnavailable if exc.code >= 500 else SetupError
            raise error_cls(
                f"CUA-Lite service request failed: {url} returned HTTP "
                f"{exc.code}: {detail}"
            ) from exc
        except (urllib_error.URLError, OSError, http.client.HTTPException) as exc:
            reason = getattr(exc, "reason", exc)
            raise _ServiceUnavailable(
                f"CUA-Lite service is unreachable at {url}: {reason}"
            ) from exc
        try:
            return msgspec.json.decode(body, type=dict)
        except msgspec.DecodeError as exc:
            raise SetupError(
                f"CUA-Lite service returned invalid JSON from {url}"
            ) from exc

    @classmethod
    def _check_health(
        cls,
        service_url: str,
        auth_token: str | None,
        platform: str | None,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        health = cls._http_json(
            urljoin(service_url, "health"), timeout_s=30.0, auth_token=auth_token
        )
        if health.get("api_version") != cls.SERVICE_API_VERSION:
            raise SetupError(
                "CUA-Lite service API version mismatch: expected "
                f"{cls.SERVICE_API_VERSION!r}, got {health.get('api_version')!r}"
            )
        missing = cls.REQUIRED_SERVICE_CAPABILITIES - set(
            health.get("capabilities") or []
        )
        if missing:
            raise SetupError(
                "CUA-Lite service is missing required capabilities: "
                + ", ".join(sorted(missing))
            )
        if platform and health.get("platform") != platform:
            raise SetupError(
                f"CUA-Lite service runs on {health.get('platform')!r}; the config "
                f"asks for {platform!r}"
            )
        models = health.get("models")
        if model_name and isinstance(models, list) and model_name not in models:
            raise SetupError(
                f"CUA-Lite service has no agent for model {model_name!r}; it "
                f"serves {models}"
            )
        return health

    @classmethod
    def _check_endpoint(
        cls,
        service_url: str,
        auth_token: str | None,
        endpoint_url: str,
        endpoint_api_key: str | None,
    ) -> None:
        """The service reaches the endpoint (``GET /v1/models``, with its key)."""
        check = cls._http_json(
            urljoin(service_url, "v1/preflight"),
            method="POST",
            payload={
                "endpoint_url": endpoint_url,
                "endpoint_api_key": endpoint_api_key,
            },
            timeout_s=30.0,
            auth_token=auth_token,
        )
        if check.get("endpoint_reachable") is not True:
            raise SetupError(
                f"CUA-Lite service cannot reach the endpoint {endpoint_url}: "
                f"{check.get('endpoint_error') or 'no answer'}"
            )

    @classmethod
    def preflight(
        cls,
        extras: dict[str, Any],
        endpoint_config: EndpointConfig | None = None,
        model_params: ModelParams | None = None,
    ) -> None:
        """Before the benchmark starts: the run request is one the service accepts.

        The extras are within the service's limits (``max_turns``,
        ``concurrency``, ``post_action_delay_s``). ``GET /health`` (public,
        contacts nothing) gives the service's platform and the models it has an
        agent for. The authenticated ``POST /v1/preflight`` then has the service
        check the endpoint with ``GET /v1/models`` and the endpoint's API key; it
        starts no desktop.
        """
        options = cls._resolve_options(extras)
        service_url = options["cua_lite_service_url"]
        auth_token = options["cua_lite_service_auth_token"]
        cls._check_health(
            service_url,
            auth_token,
            options["platform"],
            model_params.name if model_params is not None else None,
        )
        if endpoint_config is not None and len(endpoint_config.endpoints) == 1:
            cls._check_endpoint(
                service_url,
                auth_token,
                endpoint_config.endpoints[0],
                endpoint_config.api_key,
            )

    @staticmethod
    def _validate_run_id(value: Any) -> str:
        if not isinstance(value, str) or not _SAFE_RUN_ID_RE.fullmatch(value):
            raise SetupError("CUA-Lite service returned an invalid run_id")
        return value

    def _cancel(self, run_id: str) -> None:
        try:
            self._http_json(
                urljoin(self.service_url, f"v1/runs/{run_id}/cancel"),
                method="POST",
                timeout_s=30.0,
                auth_token=self.auth_token,
            )
        except SetupError:
            logger.warning("Could not cancel CUA-Lite service run %s", run_id)

    def _download_artifacts(self, status: dict[str, Any], run_dir: Path) -> None:
        run_id = self._validate_run_id(status.get("run_id"))
        for artifact in status.get("artifacts") or []:
            if not isinstance(artifact, dict):
                continue
            name = str(artifact.get("name") or "")
            href = str(artifact.get("url") or "")
            if (
                name not in self.SAFE_ARTIFACT_NAMES
                or href != f"/v1/runs/{run_id}/artifacts/{name}"
            ):
                logger.warning("Ignoring unexpected CUA-Lite service artifact %r", name)
                continue
            req = urllib_request.Request(
                urljoin(self.service_url, href.lstrip("/")),
                headers={"Accept": "application/octet-stream"},
            )
            if self.auth_token:
                req.add_header("Authorization", f"Bearer {self.auth_token}")
            target = run_dir / name
            tmp = target.with_suffix(target.suffix + ".tmp")
            try:
                with (
                    _NO_REDIRECT_OPENER.open(req, timeout=120.0) as resp,
                    tmp.open("wb") as out,
                ):
                    shutil.copyfileobj(resp, out, length=1024 * 1024)
                os.replace(tmp, target)
            except (urllib_error.URLError, OSError, http.client.HTTPException):
                logger.warning("Could not download CUA-Lite service artifact %s", name)
            finally:
                tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------------ scoring

    def score_single_sample(self, value: str, ground_truth: str) -> float:
        raise RuntimeError(
            "CuaLiteOSWorldScorer runs in the CUA-Lite service; call score()."
        )

    def score_breakdown(self) -> dict[str, Any] | None:
        """Per-app mean reward, episode counts, timing and the service run directory."""
        return self._breakdown

    def _selected_tasks(self) -> tuple[list[str], dict[str, str]]:
        df = self.dataset.dataframe
        if df is None:
            raise RuntimeError("OSWorld dataset must be loaded before scoring")
        if self.num_tasks is not None and self.num_tasks < len(df):
            df = df.iloc[: self.num_tasks]
        task_ids = [str(t) for t in df[self.ground_truth_column].tolist()]
        apps = dict(zip(task_ids, (str(a) for a in df["app"]), strict=True))
        return task_ids, apps

    def _payload(self, task_ids: list[str], apps: dict[str, str]) -> dict[str, Any]:
        if self.model_params is None or not self.model_params.name:
            raise ValueError(
                "model_params with a name is required for CuaLiteOSWorldScorer"
            )
        if self.endpoint_config is None:
            raise ValueError("endpoint_config is required for CuaLiteOSWorldScorer")
        if len(self.endpoint_config.endpoints) != 1:
            raise SetupError(
                "CUA-Lite service mode supports exactly one endpoint URL; "
                f"got {len(self.endpoint_config.endpoints)}."
            )
        return {
            "model_name": self.model_params.name,
            "endpoint_urls": list(self.endpoint_config.endpoints),
            "endpoint_api_key": self.endpoint_config.api_key,
            "generation_params": self.generation_params(self.model_params),
            "task_ids": task_ids,
            "task_apps": [apps[t] for t in task_ids],
            "max_turns": self.max_turns,
            "concurrency": self.concurrency,
            "platform": self.platform,
            "post_action_delay_s": self.post_action_delay_s,
        }

    def _poll(self, run_id: str, deadline: float) -> dict[str, Any]:
        """``GET /v1/runs/<run_id>``, retried while the service does not answer."""
        url = urljoin(self.service_url, f"v1/runs/{run_id}")
        wait = self.poll_interval_s
        failing_since: float | None = None
        attempt = 0
        while True:
            try:
                return self._http_json(url, timeout_s=60.0, auth_token=self.auth_token)
            except _ServiceUnavailable as exc:
                now = time.monotonic()
                if failing_since is None:
                    failing_since = now
                attempt += 1
                if (
                    now + wait >= deadline
                    or now + wait - failing_since > self.POLL_ERROR_WINDOW_S
                ):
                    raise SetupError(
                        f"CUA-Lite service did not answer polls of run {run_id} "
                        f"({attempt} attempts over {now - failing_since:.0f} s): {exc}"
                    ) from exc
                logger.warning(
                    "Poll %d of CUA-Lite run %s failed; retrying in %.1f s: %s",
                    attempt,
                    run_id,
                    wait,
                    exc,
                )
                time.sleep(wait)
                wait = min(wait * 2, self.POLL_RETRY_MAX_WAIT_S)

    def _run_service(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        run_id = ""
        bar = tqdm(total=len(payload["task_ids"]), desc="OSWorld tasks", unit="task")
        try:
            status = self._http_json(
                urljoin(self.service_url, "v1/runs"),
                method="POST",
                payload=payload,
                timeout_s=60.0,
                auth_token=self.auth_token,
            )
            run_id = self._validate_run_id(status.get("run_id"))
            deadline = time.monotonic() + self.service_timeout_s
            while status.get("status") not in {"succeeded", "failed", "cancelled"}:
                if time.monotonic() >= deadline:
                    raise SetupError(f"Timed out waiting for CUA-Lite run {run_id}")
                time.sleep(self.poll_interval_s)
                status = self._poll(run_id, deadline)
                if status.get("run_id") != run_id:
                    raise SetupError("CUA-Lite service returned a mismatched run_id")
                done = status.get("trials_completed")
                if isinstance(done, int) and done > bar.n:
                    bar.update(min(done, bar.total) - bar.n)
        except SetupError:
            if run_id:
                self._cancel(run_id)
            logger.error("CUA-Lite service run failed", exc_info=True)
            return None
        except BaseException:
            # Interrupts and unexpected errors: stop the service's run, re-raise.
            if run_id:
                self._cancel(run_id)
            raise
        finally:
            bar.close()

        run_dir = self.report_dir / "osworld_runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(run_dir / "service_status.json", msgspec.json.encode(status))
        self._download_artifacts(status, run_dir)
        if status.get("status") != "succeeded":
            logger.error(
                "CUA-Lite service run %s ended %s: %s",
                run_id,
                status.get("status"),
                status.get("error"),
            )
            return None
        result = status.get("result")
        return result if isinstance(result, dict) else None

    def score(self) -> tuple[float | None, int]:
        """Run the task set in the service. Returns (mean episode return, 1)."""
        self.complete = True
        task_ids, apps = self._selected_tasks()
        if not task_ids:
            self.complete = False
            return None, 1
        payload = self._payload(task_ids, apps)
        started = time.monotonic()
        result = self._run_service(payload)
        wall_s = time.monotonic() - started
        if result is None:
            self.complete = False
            return None, 1
        atomic_write_bytes(
            self.report_dir / "osworld_results.json", msgspec.json.encode(result)
        )
        return self._score_result(result, task_ids, apps, wall_s), 1

    def _score_result(
        self,
        result: dict[str, Any],
        task_ids: list[str],
        apps: dict[str, str],
        wall_s: float | None = None,
    ) -> float | None:
        rewards: dict[str, float] = {}
        seen: set[str] = set()
        trials = result.get("trials")
        if not isinstance(trials, list):
            logger.error("CUA-Lite service result has no episode list")
            self.complete = False
            return None
        for trial in trials:
            task = trial.get("task_id") if isinstance(trial, dict) else None
            if task not in apps:
                logger.warning("Ignoring OSWorld episode of unrequested task %r", task)
                continue
            if task in seen:
                logger.error("CUA-Lite service reported task %s twice", task)
                self.complete = False
                return None
            seen.add(task)
            reward = trial.get("reward")
            if trial.get("error") or not isinstance(reward, int | float):
                continue  # errored episode: unscored (0 below, and incomplete)
            rewards[task] = float(reward)
        missing = [t for t in task_ids if t not in rewards]
        if missing:
            logger.warning(
                "OSWorld: %d of %d tasks have no scored episode; they score 0 "
                "and the score is marked incomplete",
                len(missing),
                len(task_ids),
            )
            self.complete = False

        by_app: dict[str, dict[str, Any]] = {}
        for app in sorted(set(apps.values())):
            tasks = [t for t in task_ids if apps[t] == app]
            by_app[app] = {
                "mean_reward": sum(rewards.get(t, 0.0) for t in tasks) / len(tasks),
                "tasks": len(tasks),
            }
        mean = sum(rewards.values()) / len(task_ids)
        self._breakdown = {
            "mean_reward": mean,
            "success_rate": sum(1 for r in rewards.values() if r >= 1.0)
            / len(task_ids),
            "tasks": len(task_ids),
            "tasks_reported": len(rewards),
            "tasks_unscored": missing,
            "tasks_excluded_by_cua_lite": result.get("tasks_excluded_by_cua_lite"),
            "by_app": by_app,
            "max_turns": self.max_turns,
            "concurrency": self.concurrency,
            "post_action_delay_s": result.get("post_action_delay_s"),
            "service_seconds": result.get("seconds"),
            "eval_wall_seconds": None if wall_s is None else round(wall_s, 1),
            "turns_mean": result.get("turns_mean"),
            "episode_seconds_mean": result.get("episode_seconds_mean"),
            "model_seconds_mean": result.get("model_seconds_mean"),
            "action_seconds_mean": result.get("action_seconds_mean"),
            "run_dir": result.get("run_dir"),
        }
        logger.info(
            "OSWorld: mean reward %.4f over %d tasks (%d unscored), %.0f s",
            mean,
            len(task_ids),
            len(missing),
            wall_s or 0.0,
        )
        return mean
