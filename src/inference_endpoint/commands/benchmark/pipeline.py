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

"""Metrics/event-log service pipeline for a benchmark run.

``MetricsPipeline`` owns the ZMQ context, the event publisher, the metrics-snapshot
subscriber, and the two service subprocesses (metrics aggregator + event logger).
It is an async context manager. ``__aenter__`` brings the infrastructure up;
``__aexit__`` releases it — killing the service subprocesses iff the run never
drained (see below), then unwinding publisher, subscriber, and the ZMQ scope via a
``contextlib.ExitStack`` (which runs every release even under ``BaseException`` and
chains them, so a signal mid-teardown can't leak a child or the ZMQ context).

The one value-producing step stays an explicit method:

* ``drain_and_build_report()`` — the graceful end-of-run drain (close publisher →
  wait for services → source the final snapshot → build the Report). Runs on both a
  clean finish and a session-run failure, since ``BenchmarkSession.run`` publishes
  ``ENDED`` in its own ``finally`` and the aggregator writes a terminal snapshot. It
  nulls ``self.publisher`` at drain initiation (before ``publisher.close()``) —
  the signal ``__aexit__`` reads to choose release-only vs. kill: a still-set
  publisher means the drain was never initiated (setup / connect / session error
  before it), so the services are killed rather than left to linger on the
  aggregator's unlimited drain-timeout.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

from inference_endpoint.async_utils.event_publisher import EventPublisherService
from inference_endpoint.async_utils.services.launcher import (
    ServiceConfig,
    ServiceLauncher,
)
from inference_endpoint.async_utils.services.metrics_aggregator.snapshot import (
    snapshot_to_dict,
)
from inference_endpoint.async_utils.services.metrics_aggregator.subscriber import (
    MetricsSnapshotSubscriber,
)
from inference_endpoint.async_utils.transport.zmq.context import ManagedZMQContext
from inference_endpoint.config.schema import LoadPatternType, StreamingMode
from inference_endpoint.core.types import APIType, TokenCountSource
from inference_endpoint.exceptions import SetupError
from inference_endpoint.metrics.report import Report
from inference_endpoint.metrics.steady_state_diagnostics import profile_for_load_pattern
from inference_endpoint.metrics.token_count_basis import effective_token_count_source

if TYPE_CHECKING:
    from inference_endpoint.config.schema import BenchmarkConfig

logger = logging.getLogger(__name__)

_AGGREGATOR_MODULE = "inference_endpoint.async_utils.services.metrics_aggregator"
_EVENT_LOGGER_MODULE = "inference_endpoint.async_utils.services.event_logger"


def _load_final_snapshot_from_disk(path: Path) -> dict[str, Any] | None:
    """Read the persisted ``final_snapshot.json`` written by the aggregator.

    Returns the snapshot in its dict form — the same shape produced by
    ``snapshot_to_dict`` and consumed by ``Report.from_snapshot``. No
    intermediate Struct decode (see ``Report.from_snapshot`` docstring
    for why the dict shape is the consumer contract).

    Returns ``None`` if the file is missing (the aggregator was killed
    by an uncatchable signal — SIGKILL, OOM-kill — before its handler
    could write) or unreadable.
    """
    if not path.exists():
        return None
    try:
        return json.loads(path.read_bytes())
    except Exception as e:  # noqa: BLE001 — best-effort.
        logger.warning("Failed to read final snapshot %s: %s", path, e)
        return None


def steady_state_profile(
    config: BenchmarkConfig,
    *,
    accuracy_only: bool,
    enable_streaming: bool,
    tokenizer_name: str | None,
    token_count_source: TokenCountSource,
) -> str | None:
    """Workload profile for live steady-state collection; None when ineligible.

    Eligibility comes from the detector's own profile table. This keeps the
    parent gate and the aggregator's profile from drifting apart. The decision
    must happen before the run starts because collection happens during the run.

    Accuracy-only runs have no performance phase to collect. TPOT is counted
    from server usage in server mode, so only a client-mode run needs a
    tokenizer; without one there is no TPOT to bucket. Without streaming there
    is no ``TpotTrigger``; every plateau gate would see an empty TPOT series,
    and every verdict would be ``found: false``.

    Agentic is refused by name as well as by profile. Its steady-state metric is
    per-trajectory NATL, which this collector does not produce.
    """
    if not config.settings.steady_state.enabled:
        return None

    load_pattern = config.settings.load_pattern.type
    reason: str | None = None
    if accuracy_only:
        reason = "the run is accuracy-only, so it has no performance window"
    elif not enable_streaming:
        reason = "streaming is off, so there is no TPOT series to gate on"
    elif not tokenizer_name and token_count_source is TokenCountSource.CLIENT:
        reason = (
            "the run resolved no tokenizer and the primary basis is client, "
            "so TPOT cannot be counted"
        )
    elif load_pattern is LoadPatternType.AGENTIC_INFERENCE:
        reason = "agentic runs are measured by per-trajectory NATL, not a steady window"
    else:
        profile = profile_for_load_pattern(load_pattern.value)
        if profile is not None and profile.supported:
            return profile.name
        reason = f"the detector has no supported profile for load_pattern={load_pattern.value}"

    # The user asked for this explicitly, so say why they are not getting it.
    logger.warning("Steady-state detection disabled: %s", reason)
    return None


# API types whose streamed responses carry usage only when stream_options asks.
_STREAM_OPTIONS_API_TYPES = frozenset({APIType.OPENAI, APIType.OPENAI_COMPLETIONS})


def resolve_token_count_source(config: BenchmarkConfig) -> TokenCountSource:
    """Effective token-count source for the run; logs it once.

    This is the only place that reads the configured token-count setting.
    Videogen endpoints report no token usage, so they always count with the
    client tokenizer, whatever the setting says.

    Raises:
        SetupError: The server basis is primary on a streaming OpenAI run that
            does not ask for usage, so every streamed sample would miss it.
    """
    configured = config.settings.token_count_source
    api_type = config.endpoint_config.api_type
    effective = effective_token_count_source(configured, api_type)
    if (
        effective is TokenCountSource.SERVER
        and not config.settings.client.stream_include_usage
        and api_type in _STREAM_OPTIONS_API_TYPES
        and config.model_params.streaming == StreamingMode.ON
    ):
        raise SetupError(
            "settings.token_count_source: server needs usage on every streamed "
            "response, but settings.client.stream_include_usage is false "
            "(--no-stream-include-usage), so every streamed sample would miss "
            "it. Set --token-count-source client (YAML: "
            "settings.token_count_source: client) or remove "
            "--no-stream-include-usage."
        )
    if effective is configured:
        logger.info("Token counts: %s", configured.value)
    else:
        logger.info(
            "Token counts: %s (api_type %s reports no token usage; "
            "configured %s ignored)",
            effective.value,
            api_type.value,
            configured.value,
        )
    return effective


def _build_aggregator_args(
    *,
    socket_dir: str,
    pub_socket_name: str,
    metrics_socket_name: str,
    metrics_output_dir: Path,
    enable_streaming: bool,
    tokenizer_name: str | None,
    drain_timeout_s: float | None,
    tokenizer_workers: int,
    enable_isl: bool,
    early_stopping: bool,
    steady_state_profile: str | None,
    token_count_source: TokenCountSource,
) -> list[str]:
    """CLI args for the metrics_aggregator subprocess."""
    args: list[str] = [
        "--socket-dir",
        socket_dir,
        "--socket-name",
        pub_socket_name,
        "--metrics-socket",
        metrics_socket_name,
        "--metrics-output-dir",
        str(metrics_output_dir),
    ]
    if enable_streaming:
        args.append("--streaming")
    if early_stopping:
        args.append("--early-stopping")
    if tokenizer_name is not None:
        args.extend(["--tokenizer", tokenizer_name])
    if drain_timeout_s is not None:
        args.extend(["--drain-timeout", str(drain_timeout_s)])
    if steady_state_profile is not None:
        args.extend(["--steady-state-profile", steady_state_profile])
    args.extend(["--tokenizer-workers", str(tokenizer_workers)])
    args.append("--metrics-isl" if enable_isl else "--no-metrics-isl")
    args.extend(["--token-count-source", token_count_source.value])
    return args


def _build_event_logger_args(
    *, event_log_dir: Path, socket_dir: str, pub_socket_name: str
) -> list[str]:
    """CLI args for the event_logger subprocess (writes events.jsonl to tmpfs)."""
    return [
        "--log-dir",
        str(event_log_dir),
        "--socket-dir",
        socket_dir,
        "--socket-name",
        pub_socket_name,
        "--writers",
        "jsonl",
    ]


def _build_report_from_snapshot(
    snap_dict: dict[str, Any],
    config: BenchmarkConfig,
    *,
    token_count_source: TokenCountSource,
) -> Report | None:
    """Build the Report from a metrics snapshot dict; best-effort (None on failure).

    A malformed snapshot must never fail an otherwise-completed benchmark, so any
    build error is logged and swallowed to ``None``.
    """
    try:
        load_pattern = config.settings.load_pattern
        runtime_cfg = config.settings.runtime
        # load_pattern + warmup config and the RNG seeds, so result_summary.json is
        # self-describing and a valid run is identified by its settings. The full,
        # re-runnable config lives in config.yaml alongside. The resolved/effective
        # runtime settings (sample count + ordering, which can differ per audit
        # phase) are deferred to a follow-up. endpoint_config (api_key/URLs) is a
        # sibling of settings and never included, so no secrets.
        run_config = config.settings.model_dump(
            mode="json", include={"load_pattern", "warmup"}
        )
        run_config["scheduler_random_seed"] = runtime_cfg.scheduler_random_seed
        run_config["dataloader_random_seed"] = runtime_cfg.dataloader_random_seed
        report = Report.from_snapshot(
            snap_dict,
            run_config=run_config,
            use_legacy_loadgen_qps_metrics=(
                load_pattern.type == LoadPatternType.POISSON
                and load_pattern.use_legacy_loadgen_qps_metrics
            ),
            token_count_source=token_count_source,
        )
        if not report.complete:
            logger.warning("Report is incomplete: %s", report.incomplete_reason())
        if (partial_reason := report.other_basis_partial_reason()) is not None:
            # Same role rule as the aggregator's first-miss log: a shortfall
            # on the server basis is informational when client is primary.
            logger.log(
                (
                    logging.WARNING
                    if token_count_source is TokenCountSource.SERVER
                    else logging.INFO
                ),
                "%s",
                partial_reason,
            )
        if report.legacy_loadgen_window_duration_ns is not None:
            logger.warning(
                "Reporting QPS/TPS with the legacy MLPerf LoadGen Server "
                "'completed' definition (deprecated; to be removed once a "
                "formal tail-cutting mechanism lands). Pass "
                "--no-use-legacy-loadgen-qps-metrics for endpoints-native "
                "metrics."
            )
        return report
    except Exception as e:  # noqa: BLE001 — best-effort report build.
        logger.warning(f"Failed to build report from snapshot: {e}")
        return None


class MetricsPipeline:
    """ZMQ + metrics/event-logger subprocess lifecycle for one benchmark run.

    ``event_log_dir`` is on tmpfs (salvaged then removed by the caller);
    ``metrics_output_dir`` is on disk under the report dir (holds
    ``final_snapshot.json`` — the primary Report source) and is never removed here.
    """

    def __init__(
        self,
        config: BenchmarkConfig,
        *,
        tokenizer_name: str | None,
        enable_streaming: bool,
        accuracy_only: bool,
        event_log_dir: Path,
        metrics_output_dir: Path,
        loop: asyncio.AbstractEventLoop,
        token_count_source: TokenCountSource,
    ) -> None:
        self._config = config
        self._tokenizer_name = tokenizer_name
        self._enable_streaming = enable_streaming
        self._accuracy_only = accuracy_only
        self._event_log_dir = event_log_dir
        self._metrics_output_dir = metrics_output_dir
        self._loop = loop
        self._token_count_source = token_count_source

        self._stack: contextlib.ExitStack | None = None
        self._launcher: ServiceLauncher | None = None
        self.publisher: EventPublisherService | None = None
        self.subscriber: MetricsSnapshotSubscriber | None = None
        self.crashed_services: list[str] = []

    async def __aenter__(self) -> MetricsPipeline:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        """Release the pipeline. Kill the services iff the run never drained.

        ``drain_and_build_report`` nulls ``self.publisher`` at drain initiation; a
        still-set publisher means the drain was never initiated (setup / connect /
        session error before it), so the service subprocesses are killed rather
        than left on the aggregator's unlimited drain-timeout. An in-flight
        exception also terminates any surviving services. The ``ExitStack`` then
        releases publisher, subscriber and the ZMQ scope — running every step even
        under ``BaseException``.
        """
        if self._stack is None:
            return None
        stack, self._stack = self._stack, None
        if self._launcher is not None and (
            self.publisher is not None or exc_type is not None
        ):
            # Register this last so it runs first. ExitStack still executes the
            # publisher/subscriber/ZMQ callbacks if terminate_all raises BaseException
            # (for example, cancellation during teardown).
            stack.callback(self._kill_services)
        return stack.__exit__(exc_type, exc, tb)

    async def start(self) -> None:
        """Bring up ZMQ + publisher + subscriber + service subprocesses.

        Connects the snapshot subscriber BEFORE launching the aggregator that binds
        the matching PUB socket (ZMQ tolerates connect-before-bind on IPC; starting
        the SUB reader early lets the subscription handshake complete during the
        ~1-2s subprocess-launch window, avoiding the slow-joiner risk of dropping
        early live ticks — or, worst case, missing COMPLETE). An ``ExitStack`` owns
        the ZMQ scope + socket closers; on any failure it is unwound (and any
        already-spawned children killed) so nothing — notably the ZMQ context —
        leaks, and ``self._stack`` is committed only on full success.
        """
        stack = contextlib.ExitStack()
        try:
            zmq_ctx = stack.enter_context(ManagedZMQContext.scoped(io_threads=2))
            self.publisher = EventPublisherService(zmq_ctx)
            stack.callback(self._close_publisher)
            pub_socket_name = self.publisher.socket_name
            metrics_socket_name = f"metrics_pub_{uuid.uuid4().hex[:8]}"

            if zmq_ctx.socket_dir is None:
                raise RuntimeError("ZMQ socket_dir must be set after publisher bind")
            self.subscriber = MetricsSnapshotSubscriber(
                metrics_socket_name, zmq_ctx, self._loop
            )
            self.subscriber.start()
            stack.callback(self._close_subscriber)

            self._launcher = ServiceLauncher(zmq_ctx)
            timeouts = self._config.settings.timeouts
            aggregator_args = _build_aggregator_args(
                socket_dir=zmq_ctx.socket_dir,
                pub_socket_name=pub_socket_name,
                metrics_socket_name=metrics_socket_name,
                metrics_output_dir=self._metrics_output_dir,
                enable_streaming=self._enable_streaming,
                tokenizer_name=self._tokenizer_name,
                drain_timeout_s=timeouts.metrics_drain_timeout_s,
                tokenizer_workers=self._config.settings.metrics_tokenizer_workers,
                enable_isl=self._config.settings.metrics_isl,
                early_stopping=self._config.settings.early_stopping.enabled,
                steady_state_profile=steady_state_profile(
                    self._config,
                    accuracy_only=self._accuracy_only,
                    enable_streaming=self._enable_streaming,
                    tokenizer_name=self._tokenizer_name,
                    token_count_source=self._token_count_source,
                ),
                token_count_source=self._token_count_source,
            )
            event_logger_args = _build_event_logger_args(
                event_log_dir=self._event_log_dir,
                socket_dir=zmq_ctx.socket_dir,
                pub_socket_name=pub_socket_name,
            )
            await self._launcher.launch(
                [
                    ServiceConfig(module=_AGGREGATOR_MODULE, args=aggregator_args),
                    ServiceConfig(module=_EVENT_LOGGER_MODULE, args=event_logger_args),
                ],
                timeout=timeouts.service_ready_timeout_s,
            )
        except BaseException as e:
            if self._launcher is not None:  # launch may have spawned children
                # Run service termination first, while keeping the remaining
                # publisher/subscriber/ZMQ callbacks BaseException-safe.
                stack.callback(self._kill_services)
            stack.__exit__(type(e), e, e.__traceback__)
            raise
        self._stack = stack

    async def drain_and_build_report(
        self,
        *,
        abort_event: asyncio.Event | None = None,
        interrupted_teardown_grace_s: float = 30.0,
    ) -> Report | None:
        """Drain services and build a report from their final snapshot.

        An abort bounds the service drain by ``interrupted_teardown_grace_s``.
        Prefer the aggregator's on-disk final snapshot; fall back to the latest
        live snapshot only when termination prevented the final write.
        """
        assert self.publisher is not None
        assert self._launcher is not None
        logger.info(
            "Closing publisher (buffer=%d, pending=%d)...",
            self.publisher.buffered_count,
            self.publisher.pending_count,
        )
        # Null the publisher before closing it so __aexit__ sees "drain initiated"
        # regardless of whether the subsequent await completes or is cancelled.
        publisher, self.publisher = self.publisher, None
        publisher.close()
        logger.info("Waiting for services to finish processing...")
        wait_for_services = asyncio.create_task(
            asyncio.to_thread(self._launcher.wait_for_exit, None)
        )
        abort_wait: asyncio.Task[bool] | None = None
        try:
            if abort_event is not None:
                abort_wait = asyncio.create_task(abort_event.wait())
                await asyncio.wait(
                    (wait_for_services, abort_wait),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if abort_wait.done() and not wait_for_services.done():
                    try:
                        async with asyncio.timeout(interrupted_teardown_grace_s):
                            await asyncio.shield(wait_for_services)
                    except TimeoutError:
                        logger.warning(
                            "Interrupted teardown exceeded %.1fs; killing "
                            "remaining service processes",
                            interrupted_teardown_grace_s,
                        )
                        self._launcher.kill_all()
            await wait_for_services
        finally:
            if abort_wait is not None:
                abort_wait.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await abort_wait

        self.crashed_services = list(self._launcher.crashed_services())
        if self.crashed_services:
            if abort_event is not None and abort_event.is_set():
                logger.warning(
                    "Service subprocess(es) exited non-zero during abort: %s",
                    ", ".join(self.crashed_services),
                )
            else:
                logger.error(
                    "Service subprocess(es) exited abnormally: %s",
                    ", ".join(self.crashed_services),
                )

        snap_dict = _load_final_snapshot_from_disk(
            self._metrics_output_dir / "final_snapshot.json"
        )
        if snap_dict is not None:
            logger.info("Built report from final_snapshot.json")
        elif self.subscriber is not None and self.subscriber.latest is not None:
            snap_dict = snapshot_to_dict(self.subscriber.latest)
            logger.warning(
                "No final_snapshot.json on disk; falling back to last "
                "pub/sub snapshot (state may or may not be terminal)"
            )
        else:
            logger.error("No metrics snapshot available; cannot build report")

        report = (
            _build_report_from_snapshot(
                snap_dict, self._config, token_count_source=self._token_count_source
            )
            if snap_dict is not None
            else None
        )
        return report

    def _kill_services(self) -> None:
        """Best-effort service termination owned by the pipeline ExitStack.

        Sends SIGTERM first so the metrics aggregator can flush an INTERRUPTED
        final_snapshot.json and the event logger can flush its writers.
        Escalates to SIGKILL after a short timeout for any process that does
        not exit cleanly.
        """
        if self._launcher is None:
            return
        try:
            self._launcher.terminate_all()
        except Exception as e:  # noqa: BLE001 — teardown best-effort
            logger.warning("Service termination error: %s", e)

    def _close_publisher(self) -> None:
        """Best-effort publisher close (ExitStack callback)."""
        if self.publisher is not None:
            try:
                self.publisher.close()
            except Exception as e:  # noqa: BLE001 — teardown best-effort
                logger.warning("Publisher close error: %s", e)
            self.publisher = None

    def _close_subscriber(self) -> None:
        """Best-effort subscriber close (ExitStack callback)."""
        if self.subscriber is not None:
            try:
                self.subscriber.close()
            except Exception as e:  # noqa: BLE001 — teardown best-effort
                logger.warning("Subscriber close error: %s", e)
            self.subscriber = None
