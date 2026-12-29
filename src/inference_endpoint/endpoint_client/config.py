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

"""HTTP endpoint client configuration.

Single Pydantic model for both CLI/YAML (via cyclopts) and runtime.
Internal fields use ``cyclopts.Parameter(parse=False)`` so they are
invisible to the parser but can be set programmatically.
"""

from __future__ import annotations

import functools
from importlib import import_module
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

import cyclopts
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

from inference_endpoint.async_utils.transport import AnyTransportConfig
from inference_endpoint.async_utils.transport.protocol import TransportConfig
from inference_endpoint.core.types import APIType
from inference_endpoint.utils import WithUpdatesMixin

from .accumulator_protocol import SSEAccumulatorProtocol
from .adapter_protocol import HttpRequestAdapter
from .cpu_affinity import (
    AffinityPlan,
    UnsupportedPlatformError,
    get_cpus_in_numa_node,
    get_current_numa_node,
)
from .utils import get_ephemeral_port_range


def _endpoint_destination(url: str) -> tuple[str | None, int]:
    """Resolve an endpoint URL to its ``(host, port)`` destination identity.

    Used to count distinct destinations for the ephemeral-port budget. A
    bare ``host:port`` (no scheme) is parsed as http so the host/port land
    in the right fields instead of collapsing to ``(None, None)``; a missing
    port resolves to the scheme default (443 for https, else 80) so that
    http and https to the same host count as distinct destinations.
    """
    parsed = urlparse(url if "://" in url else f"http://{url}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return (parsed.hostname, port)


ADAPTER_MAP = {
    APIType.OPENAI: "inference_endpoint.openai.openai_msgspec_adapter.OpenAIMsgspecAdapter",
    APIType.OPENAI_COMPLETIONS: "inference_endpoint.openai.completions_adapter.OpenAITextCompletionsAdapter",
    APIType.SGLANG: "inference_endpoint.sglang.adapter.SGLangGenerateAdapter",
    APIType.VIDEOGEN: "inference_endpoint.videogen.adapter.VideoGenAdapter",
}

ACCUMULATOR_MAP = {
    APIType.OPENAI: "inference_endpoint.openai.accumulator.OpenAISSEAccumulator",
    APIType.OPENAI_COMPLETIONS: "inference_endpoint.openai.accumulator.OpenAISSEAccumulator",
    APIType.SGLANG: "inference_endpoint.sglang.accumulator.SGLangSSEAccumulator",
    APIType.VIDEOGEN: "inference_endpoint.videogen.adapter.VideoGenAccumulator",
}


class HTTPClientConfig(WithUpdatesMixin, BaseModel):
    """HTTP endpoint client configuration.

    User-facing fields are exposed to CLI/YAML via cyclopts.
    Internal fields use ``parse=False`` — set programmatically only.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    # =========================================================================
    # User-facing fields (exposed to CLI/YAML)
    # =========================================================================

    num_workers: Annotated[
        int,
        cyclopts.Parameter(
            alias=["--workers", "--num-workers"],
            help="Worker processes (-1=auto)",
        ),
    ] = Field(-1, ge=-1)

    log_level: str = Field("INFO", description="Worker log level")

    # Pre-establish TCP connections during init for reuse at runtime.
    # Reduces p99/max latency from cold-start connections.
    #
    # Values:
    #   -1 = auto. With an explicit max_connections: 50% of the pool. With
    #        max_connections=-1: AUTO_WARMUP_BUDGET_FRACTION of the port
    #        budget (resolved to an explicit count at config time) — the full
    #        auto pool is the whole ephemeral range, and warming half of that
    #        is a connect stampede that can overwhelm servers.
    #    0 = disabled
    #   >0 = explicit total connection count to warmup (split across workers)
    warmup_connections: int = Field(
        -1, ge=-1, description="Pre-establish TCP connections (-1=auto, 0=disabled)"
    )

    # Fraction of the ephemeral-port budget the auto (max_connections=-1,
    # warmup_connections=-1) configuration pre-establishes at init. The pool
    # ceiling stays at the full budget; only the warm set is bounded. Warming
    # far beyond steady-state concurrency wastes ports (the idle stack is
    # LIFO, so excess warm connections sit established at the bottom, holding
    # ephemeral ports until shutdown) and inflates the startup connect burst.
    # Under-warming is cheap: the pool opens new connections on demand at
    # runtime.
    auto_warmup_budget_fraction: float = Field(
        0.25,
        gt=0.0,
        le=1.0,
        description="Fraction of the port budget auto warmup pre-establishes "
        "(only used when max_connections and warmup_connections are both -1)",
    )

    # Bound on simultaneous in-flight connect() calls per worker pool (host-wide
    # SYN burst ~= value x num_workers). Unbounded establishment (warmup or a
    # t=0 demand burst growing the pool) delivers one SYN flood: the server
    # accept queue overflows and the client can transiently exhaust ephemeral
    # ports (EADDRNOTAVAIL). Paced waves complete in a few RTTs each, so total
    # establishment time is barely affected. Applies only to pool growth — the
    # pooled-connection reuse path never touches it.
    max_concurrent_warmup_connects: Annotated[
        int,
        cyclopts.Parameter(
            alias="--max-concurrent-warmup-connects",
            help=(
                "Max in-flight connection establishments per worker pool "
                "(paces the warmup stampede AND on-demand pool growth)"
            ),
        ),
    ] = Field(
        128,
        ge=1,
        description=(
            "Max in-flight connect() calls per worker pool. Named for its "
            "primary job — pacing the warmup connection stampede — but it "
            "bounds ALL pool growth, including t=0 on-demand bursts."
        ),
    )

    # Maximum concurrent TCP connections.
    # Performance sweetspot is often a low number compared to port limit ~1024.
    #
    # Values:
    #   - >0 = explicit max size of TCP connection pool
    #   - -1: unlimited (bound by system ephemeral_port_limit)
    max_connections: Annotated[
        int,
        cyclopts.Parameter(
            alias="--max-connections", help="Max TCP connections (-1=unlimited)"
        ),
    ] = Field(-1, ge=-1)

    # Transport configuration
    transport: AnyTransportConfig = Field(
        default_factory=TransportConfig.create_default
    )

    # WARNING: Use with caution
    # Can cause large performance overhead on main-thread (user / Loadgen)
    #
    # When enabled, all chunks will be made available via get_ready_responses() ASAP
    # When disabled, only first chunk of every response will arrive via get_ready_responses()
    #
    # NOTE:
    #   - StreamChunk.metadata['first_chunk'] is set for first chunk of every response
    #   - At end of stream, QueryResult is returned with the entire response content
    stream_all_chunks: bool = Field(
        False, description="Stream all chunks to main thread (caution: perf overhead)"
    )

    # Streaming OpenAI chat/completions requests ask for the final usage frame
    # (stream_options.include_usage) so server-reported token counts can be
    # recorded, on either token-count basis. Turn off for endpoints that reject
    # stream_options: they fail every streaming request while it is on.
    stream_include_usage: Annotated[
        bool,
        cyclopts.Parameter(
            alias="--stream-include-usage",
            help="Ask streaming OpenAI requests for server token usage",
        ),
    ] = Field(
        True,
        description=(
            "Request stream_options.include_usage on streaming OpenAI requests "
            "(disable if the endpoint rejects it)"
        ),
    )

    # Worker lifecycle timeouts
    worker_initialization_timeout: float = Field(
        60.0, description="Worker init timeout (seconds)"
    )
    worker_graceful_shutdown_wait: float = Field(
        0.5, description="Post-run graceful shutdown wait (seconds)"
    )
    worker_force_kill_timeout: float = Field(
        0.5, description="Force kill timeout after graceful wait (seconds)"
    )

    # Set to True to skip certificate verification (e.g. self-signed certs).
    insecure: Annotated[
        bool,
        cyclopts.Parameter(
            alias="--insecure",
            help="Skip TLS certificate verification",
        ),
    ] = Field(False, description="Skip TLS certificate verification")

    # Connection idle timeout - discard connections idle longer than this.
    # Two fold benefits:
    # 1. Prevents keep-alive race condition where server closes idle connection
    #    at the exact moment client sends a new request (half-closed TCP).
    # 2. Early discard connections which are likely disconnected by the server already
    max_idle_time: float = Field(
        4.0, description="Discard connections idle longer than this (seconds)"
    )

    # Minimum required connections for http-client to initialize.
    # Will log warning if not enough ephemeral ports are available during warmup.
    #
    # Values:
    #   - >0 = explicit minimum required connections
    #   - 0 = disable check (no warning if ports unavailable)
    #   - -1 = auto (defaults to 12.5% of system ephemeral port range)
    min_required_connections: int = Field(
        -1, description="Min connections to initialize (-1=auto, 0=disabled)"
    )

    # GC strategy for worker processes to reduce latency spikes from collection pauses
    #
    # Values:
    #   - "disabled": GC completely disabled (risky for long-running benchmarks)
    #   - "relaxed": GC enabled with 50x higher threshold (less aggressive)
    #   - "system": Standard Python GC with default thresholds
    worker_gc_mode: Literal["disabled", "relaxed", "system"] = Field(
        "relaxed", description="Worker GC strategy"
    )

    # =========================================================================
    # Internal fields (parse=False — set programmatically, not via CLI/YAML)
    # =========================================================================

    endpoint_urls: Annotated[list[str], cyclopts.Parameter(parse=False)] = Field(
        default_factory=list, exclude=True
    )
    api_type: Annotated[APIType, cyclopts.Parameter(parse=False)] = Field(
        default=APIType.OPENAI, exclude=True
    )
    api_key: Annotated[str | None, cyclopts.Parameter(parse=False)] = Field(
        default=None, exclude=True
    )

    event_logs_dir: Annotated[Path | None, cyclopts.Parameter(parse=False)] = Field(
        default=None, exclude=True
    )

    # CPU affinity plan for worker processes (computed by caller, e.g. benchmark command).
    # None = disabled (no worker pinning)
    cpu_affinity: Annotated[AffinityPlan | None, cyclopts.Parameter(parse=False)] = (
        Field(default=None, exclude=True)
    )

    # Request adapter for Query/Response <-> Payload/Response bytes
    # Resolved from api_type in _resolve_defaults validator
    adapter: Annotated[
        type[HttpRequestAdapter] | None, cyclopts.Parameter(parse=False)
    ] = Field(default=None, exclude=True)

    # SSE accumulator for streaming responses
    # Resolved from api_type in _resolve_defaults validator
    accumulator: Annotated[
        type[SSEAccumulatorProtocol] | None, cyclopts.Parameter(parse=False)
    ] = Field(default=None, exclude=True)

    # Tracks whether num_workers was auto-resolved from -1 so with_updates()
    # can re-resolve it when endpoint_urls are attached later.
    _num_workers_auto: bool = PrivateAttr(default=False)

    # =========================================================================
    # Validators
    # =========================================================================

    @field_validator("num_workers", "max_connections")
    @classmethod
    def _resolve_zeros(cls, v: int, info: Any) -> int:
        if v == 0:
            raise ValueError(f"{info.field_name} must be -1 (auto) or >= 1, got 0")
        return v

    @model_validator(mode="after")
    def _resolve_defaults(self) -> HTTPClientConfig:
        """Resolve auto-detect values and lazy defaults."""
        if isinstance(self.api_type, str):
            object.__setattr__(self, "api_type", APIType(self.api_type))

        if self.num_workers == -1:
            self._num_workers_auto = True
            auto_workers = _get_auto_num_workers()
            if self.endpoint_urls:
                n_endpoints = len(self.endpoint_urls)
                auto_workers = (
                    max(1, (auto_workers + n_endpoints // 2) // n_endpoints)
                    * n_endpoints
                )
            object.__setattr__(self, "num_workers", auto_workers)

        # Workers are pinned round-robin: endpoint_urls[worker_id % len(urls)].
        # Require an even split so each URL gets the same number of workers.
        if self.endpoint_urls:
            n_endpoints = len(self.endpoint_urls)
            if self.num_workers % n_endpoints != 0:
                raise ValueError(
                    f"num_workers ({self.num_workers}) must be a multiple of the "
                    f"number of endpoint URLs ({n_endpoints}) so each endpoint gets "
                    f"the same number of workers. Got remainder "
                    f"{self.num_workers % n_endpoints}."
                )

        if self.adapter is None:
            adapter_path = ADAPTER_MAP.get(self.api_type)
            if not adapter_path:
                raise ValueError(f"Invalid or unsupported API type: {self.api_type}")
            module_path, class_name = adapter_path.rsplit(".", 1)
            module = import_module(module_path)
            object.__setattr__(self, "adapter", getattr(module, class_name))

        if self.accumulator is None:
            accumulator_path = ACCUMULATOR_MAP.get(
                self.api_type, ACCUMULATOR_MAP[APIType.OPENAI]
            )
            module_path, class_name = accumulator_path.rsplit(".", 1)
            module = import_module(module_path)
            object.__setattr__(self, "accumulator", getattr(module, class_name))

        # Only resolve ports when endpoint_urls are set (runtime config, not settings default)
        if self.endpoint_urls:
            low, high = get_ephemeral_port_range()
            system_maximum_ports = high - low + 1

            # Ephemeral-port capacity is per (source IP, destination) pair: the
            # TCP 4-tuple (src_ip, src_port, dst_ip, dst_port) only needs to be
            # unique, so the kernel reuses local ports across distinct
            # destinations. Each distinct endpoint therefore has its own
            # configured port-range budget. Do not subtract live, process-global
            # socket occupancy: it includes unrelated destinations and is racy.
            distinct_endpoints = len(
                {_endpoint_destination(u) for u in self.endpoint_urls}
            )
            port_budget = system_maximum_ports * max(1, distinct_endpoints)

            if self.max_connections == -1:
                object.__setattr__(self, "max_connections", port_budget)
                # With an auto ceiling the pool is the whole port budget, so
                # auto warmup must not derive from it (half the port range in
                # one burst). Warm a bounded fraction instead; the rest of the
                # pool is opened on demand at runtime.
                if self.warmup_connections == -1:
                    object.__setattr__(
                        self,
                        "warmup_connections",
                        max(1, int(port_budget * self.auto_warmup_budget_fraction)),
                    )
            elif self.max_connections > 0:
                if self.max_connections > port_budget:
                    raise RuntimeError(
                        f"--max-connections ({self.max_connections}) exceeds the ephemeral "
                        f"port budget ({port_budget} = {system_maximum_ports} ports x "
                        f"{max(1, distinct_endpoints)} distinct endpoint(s)). Reduce "
                        f"--max-connections, add endpoints, or raise the system port range."
                    )

            if self.min_required_connections == -1:
                object.__setattr__(
                    self, "min_required_connections", int(system_maximum_ports * 0.125)
                )

        return self

    def with_updates(self, **updates: object) -> HTTPClientConfig:
        """Reconstruct with updates; clear stale auto-resolved fields.

        When ``api_type`` changes, drop ``adapter`` / ``accumulator`` so they
        re-resolve against the new type. When ``num_workers`` was
        auto-resolved, re-resolve it on updates (e.g. when ``endpoint_urls``
        are supplied). Explicit overrides in ``updates`` win.
        """
        if "api_type" in updates and updates["api_type"] != self.api_type:
            updates.setdefault("adapter", None)
            updates.setdefault("accumulator", None)
        if self._num_workers_auto:
            updates.setdefault("num_workers", -1)
        return super().with_updates(**updates)


@functools.lru_cache(maxsize=1)
def _get_auto_num_workers() -> int:
    """
    Compute optimal number of workers based on NUMA topology.

    Defaults to NUMA domain size (min 10, max 24) for optimal memory locality.
    Users can override with explicit num_workers to use more cores (workers
    will be pinned to additional cores outside NUMA domain if needed).

    On non-Linux platforms (NUMA probing is Linux-only) falls back to
    ``min_workers`` so the config can still be constructed for local
    development, template regeneration, and tests.

    Returns:
        Number of workers to use when num_workers is -1 (auto).
    """
    min_workers = 10
    max_workers = 24

    try:
        numa_node = get_current_numa_node()
        if numa_node is None:
            return min_workers
        numa_cpus = get_cpus_in_numa_node(numa_node)
    except UnsupportedPlatformError:
        return min_workers

    if not numa_cpus:
        return min_workers

    return min(max(min_workers, len(numa_cpus)), max_workers)


__all__ = ["HTTPClientConfig"]
