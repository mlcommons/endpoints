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

"""Tests for the async BenchmarkSession."""

from __future__ import annotations

import asyncio
import random
import time
from types import SimpleNamespace
from typing import Any

import msgspec
import pytest
from inference_endpoint.config.runtime_settings import RuntimeSettings
from inference_endpoint.config.schema import LoadPattern, LoadPatternType
from inference_endpoint.core.record import (
    ErrorEventType,
    EventRecord,
    SampleEventType,
    SessionEventType,
)
from inference_endpoint.core.types import (
    COMPLETION_TOKENS_KEY,
    PROMPT_TOKENS_KEY,
    TOKEN_HDR_HIGH,
    ErrorData,
    PhaseData,
    PhaseType,
    Query,
    QueryResult,
    StreamChunk,
    put_server_usage,
)
from inference_endpoint.dataset_manager.dataset import Dataset
from inference_endpoint.load_generator.session import (
    BenchmarkSession,
    EndpointResponseIdleTimeoutError,
    PhaseConfig,
    PhaseIssuer,
    PhaseResult,
    SessionResult,
)
from inference_endpoint.metrics.metric import Throughput

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeDataset(Dataset):
    """In-memory dataset for tests."""

    def __init__(self, n_samples: int = 10):
        self._n = n_samples

    def load_sample(self, index: int) -> dict:
        return {"prompt": f"sample_{index}", "model": "test"}

    def num_samples(self) -> int:
        return self._n


class FakeIssuer:
    """Fake SampleIssuer that queues responses for controlled delivery."""

    def __init__(self, response_delay: float = 0.001):
        self._issued: list[Query] = []
        self._response_queue: asyncio.Queue[QueryResult | StreamChunk | None] = (
            asyncio.Queue()
        )
        self._response_delay = response_delay
        self._auto_respond = True
        self._loop: asyncio.AbstractEventLoop | None = None

    def issue(self, query: Query) -> None:
        self._issued.append(query)
        if self._auto_respond and self._loop:

            def _enqueue_response(q: Query = query) -> None:
                self._response_queue.put_nowait(
                    QueryResult(id=q.id, response_output=None)
                )

            self._loop.call_later(self._response_delay, _enqueue_response)

    async def recv(self) -> QueryResult | StreamChunk | None:
        return await self._response_queue.get()

    def shutdown(self) -> None:
        self._response_queue.put_nowait(None)

    def inject_response(self, resp: QueryResult | StreamChunk) -> None:
        self._response_queue.put_nowait(resp)

    @property
    def issued_queries(self) -> list[Query]:
        return self._issued


class FakePublisher:
    """Captures published EventRecords."""

    def __init__(self):
        self.events: list[EventRecord] = []

    def publish(self, event_record: EventRecord) -> None:
        self.events.append(event_record)

    def flush(self) -> None:
        pass

    def events_of_type(self, event_type) -> list[EventRecord]:
        return [e for e in self.events if e.event_type == event_type]


def _make_settings(
    load_pattern: LoadPattern | None = None,
    n_samples: int = 10,
    max_issue_duration_ms: int | None = None,
) -> RuntimeSettings:
    return RuntimeSettings(
        metric_target=Throughput(100),
        reported_metrics=[],
        min_issue_duration_ms=0,
        max_issue_duration_ms=max_issue_duration_ms,
        n_samples_from_dataset=n_samples,
        n_samples_to_issue=n_samples,
        min_sample_count=n_samples,
        rng_sched=random.Random(42),
        rng_sample_index=random.Random(42),
        load_pattern=load_pattern or LoadPattern(type=LoadPatternType.MAX_THROUGHPUT),
    )


# ---------------------------------------------------------------------------
# PhaseIssuer tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPhaseIssuer:
    def test_issue_builds_query_and_publishes(self):
        dataset = FakeDataset(5)
        issuer = FakeIssuer()
        issuer._auto_respond = False
        publisher = FakePublisher()
        phase_issuer = PhaseIssuer(dataset, issuer, publisher, lambda: False)

        result = phase_issuer.issue(3)
        assert result is not None
        assert phase_issuer.issued_count == 1
        assert phase_issuer.inflight == 1
        assert len(issuer.issued_queries) == 1
        assert issuer.issued_queries[0].id == result
        assert 3 in phase_issuer.uuid_to_index.values()
        # Single-turn callers omit conv_id/turn — defaults flow through.
        assert phase_issuer.uuid_to_conv_info[result] == ("", None)

        # Should have published ISSUED event
        issued_events = publisher.events_of_type(SampleEventType.ISSUED)
        assert len(issued_events) == 1
        assert issued_events[0].sample_uuid == result
        assert issued_events[0].conversation_id == ""
        assert issued_events[0].turn is None

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (12, 12),
            (0, 0),
            (12.0, 12),
            (True, msgspec.UNSET),
            (-1, msgspec.UNSET),
            (1.5, msgspec.UNSET),
            ("12", msgspec.UNSET),
        ],
    )
    def test_dataset_count_stays_in_issued_event(self, value, expected):
        row = {"prompt": "test", "expected_prompt_tokens": value}

        class RecordedDataset(FakeDataset):
            def load_sample(self, index):
                return row

        publisher = FakePublisher()
        issuer = FakeIssuer()
        phase = PhaseIssuer(RecordedDataset(1), issuer, publisher, lambda: False)
        phase.issue(
            0, conversation_id="conv", turn=1, data_override={"prompt": "override"}
        )
        event = publisher.events_of_type(SampleEventType.ISSUED)[0]
        assert event.expected_prompt_tokens == expected
        assert issuer.issued_queries[0].data == {"prompt": "override"}
        assert row["expected_prompt_tokens"] == value

    def test_inflight_started_timestamp_tracks_outstanding_work(self):
        phase_issuer = PhaseIssuer(
            FakeDataset(2),
            FakeIssuer(),
            FakePublisher(),
            lambda: False,
            on_inflight_started=lambda: None,
        )

        phase_issuer.issue(0)
        started_ns = phase_issuer.inflight_started_ns
        assert started_ns is not None

        phase_issuer.issue(1)
        assert phase_issuer.inflight_started_ns == started_ns

        phase_issuer.mark_inflight_complete()
        assert phase_issuer.inflight_started_ns == started_ns
        phase_issuer.mark_inflight_complete()
        assert phase_issuer.inflight_started_ns is None

    def test_duplicate_completion_does_not_make_inflight_negative(self):
        phase_issuer = PhaseIssuer(
            FakeDataset(1),
            FakeIssuer(),
            FakePublisher(),
            lambda: False,
            on_inflight_started=lambda: None,
        )
        phase_issuer.issue(0)
        phase_issuer.mark_inflight_complete()
        phase_issuer.mark_inflight_complete()

        assert phase_issuer.inflight == 0
        assert phase_issuer.inflight_started_ns is None

    def test_issue_preserves_structured_chat_input_for_isl(self):
        class ChatDataset(FakeDataset):
            def load_sample(self, index: int) -> dict:
                return {
                    "messages": [
                        {"role": "user", "content": "question"},
                        {
                            "role": "assistant",
                            "reasoning_content": "reasoning",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call-1",
                            "content": "result",
                        },
                    ],
                    "tools": [
                        {
                            "type": "function",
                            "function": {"name": "lookup", "parameters": {}},
                        }
                    ],
                    "chat_template": "custom template",
                    "chat_template_kwargs": {"enable_thinking": False},
                    "tool_choice": "auto",
                }

        issuer = FakeIssuer()
        issuer._auto_respond = False
        publisher = FakePublisher()
        phase_issuer = PhaseIssuer(ChatDataset(1), issuer, publisher, lambda: False)

        phase_issuer.issue(0, conversation_id="conv-1", turn=2)

        prompt = publisher.events_of_type(SampleEventType.ISSUED)[0].data
        assert prompt.messages == tuple(issuer.issued_queries[0].data["messages"])
        assert prompt.tools == tuple(issuer.issued_queries[0].data["tools"])
        assert prompt.chat_template == "custom template"
        assert prompt.chat_template_kwargs == {"enable_thinking": False}
        assert prompt.tool_choice == "auto"
        assert prompt.text is None

    def test_issue_messages_take_precedence_over_prompt(self):
        class MessagesDataset(FakeDataset):
            def load_sample(self, index: int) -> dict:
                return {
                    "messages": [{"role": "user", "content": "question"}],
                    "prompt": "generic fallback",
                }

        issuer = FakeIssuer()
        publisher = FakePublisher()
        phase_issuer = PhaseIssuer(MessagesDataset(1), issuer, publisher, lambda: False)

        phase_issuer.issue(0)

        prompt = publisher.events_of_type(SampleEventType.ISSUED)[0].data
        assert prompt.messages == ({"role": "user", "content": "question"},)
        assert prompt.text is None

    def test_issue_rejects_both_token_id_fields(self):
        class ConflictingTokensDataset(FakeDataset):
            def load_sample(self, index: int) -> dict:
                return {"input_tokens": [1, 2], "token_ids": [3, 4]}

        phase_issuer = PhaseIssuer(
            ConflictingTokensDataset(1), FakeIssuer(), FakePublisher(), lambda: False
        )

        with pytest.raises(ValueError, match="both input_tokens and token_ids"):
            phase_issuer.issue(0)

    def test_issue_empty_messages_falls_through_to_prompt(self):
        class EmptyMessagesDataset(FakeDataset):
            def load_sample(self, index: int) -> dict:
                return {"messages": [], "prompt": "fallback prompt"}

        issuer = FakeIssuer()
        publisher = FakePublisher()
        phase_issuer = PhaseIssuer(
            EmptyMessagesDataset(1), issuer, publisher, lambda: False
        )

        phase_issuer.issue(0)

        prompt = publisher.events_of_type(SampleEventType.ISSUED)[0].data
        assert prompt.messages is None
        assert prompt.text == "fallback prompt"

    def test_issue_list_prompt_without_isl_representation_does_not_warn(self, caplog):
        class UnsupportedPromptDataset(FakeDataset):
            def load_sample(self, index: int) -> dict:
                return {"prompt": [{"type": "image_url"}]}

        issuer = FakeIssuer()
        publisher = FakePublisher()
        phase_issuer = PhaseIssuer(
            UnsupportedPromptDataset(2), issuer, publisher, lambda: False
        )

        with caplog.at_level("WARNING"):
            phase_issuer.issue(0)
            phase_issuer.issue(1)

        assert not caplog.records

    def test_issue_warns_once_for_non_mapping_sample(self, caplog):
        class NonMappingDataset(FakeDataset):
            def load_sample(self, index: int):
                return ["prompt"]

        phase_issuer = PhaseIssuer(
            NonMappingDataset(2), FakeIssuer(), FakePublisher(), lambda: False
        )

        with caplog.at_level("WARNING"):
            phase_issuer.issue(0)
            phase_issuer.issue(1)

        warnings = [
            record
            for record in caplog.records
            if "Non-mapping samples are issued normally" in record.message
        ]
        assert len(warnings) == 1

    def test_issue_returns_none_when_stopped(self):
        dataset = FakeDataset(5)
        issuer = FakeIssuer()
        issuer._auto_respond = False
        publisher = FakePublisher()
        phase_issuer = PhaseIssuer(dataset, issuer, publisher, lambda: True)

        result = phase_issuer.issue(0)
        assert result is None
        assert phase_issuer.issued_count == 0

    def test_uuid_is_unique_per_issue(self):
        dataset = FakeDataset(5)
        issuer = FakeIssuer()
        issuer._auto_respond = False
        publisher = FakePublisher()
        phase_issuer = PhaseIssuer(dataset, issuer, publisher, lambda: False)

        ids = [phase_issuer.issue(i % 5) for i in range(10)]
        assert len(set(ids)) == 10

    def test_issue_stamps_conversation_id_and_turn_on_issued_event(self):
        dataset = FakeDataset(5)
        issuer = FakeIssuer()
        issuer._auto_respond = False
        publisher = FakePublisher()
        routing_headers = ("X-Session-ID", "X-SMG-Routing-Key")
        phase_issuer = PhaseIssuer(
            dataset,
            issuer,
            publisher,
            lambda: False,
            routing_headers=routing_headers,
        )

        query_id = phase_issuer.issue(2, conversation_id="conv-1", turn=3)
        assert query_id is not None
        assert issuer.issued_queries[0].headers == dict.fromkeys(
            routing_headers, "conv-1"
        )
        assert phase_issuer.uuid_to_conv_info[query_id] == ("conv-1", 3)

        issued = publisher.events_of_type(SampleEventType.ISSUED)
        assert len(issued) == 1
        assert issued[0].sample_uuid == query_id
        assert issued[0].conversation_id == "conv-1"
        assert issued[0].turn == 3

    def test_register_skipped_populates_state_without_issuing_http(self):
        dataset = FakeDataset(5)
        issuer = FakeIssuer()
        issuer._auto_respond = False
        publisher = FakePublisher()
        phase_issuer = PhaseIssuer(dataset, issuer, publisher, lambda: False)

        qid = phase_issuer.register_skipped(2, conversation_id="c1", turn=4)

        assert qid is not None
        assert phase_issuer.uuid_to_index[qid] == 2
        assert phase_issuer.uuid_to_conv_info[qid] == ("c1", 4)
        assert qid in phase_issuer.completed_uuids
        assert phase_issuer.issued_count == 1
        assert phase_issuer.inflight == 0
        assert issuer.issued_queries == []

        issued = publisher.events_of_type(SampleEventType.ISSUED)
        assert len(issued) == 1
        assert issued[0].sample_uuid == qid
        assert issued[0].conversation_id == "c1"
        assert issued[0].turn == 4

    def test_mark_inflight_complete_invokes_callback_when_drained(self):
        dataset = FakeDataset(5)
        issuer = FakeIssuer()
        publisher = FakePublisher()
        drained: list[bool] = []
        phase_issuer = PhaseIssuer(
            dataset,
            issuer,
            publisher,
            lambda: False,
            on_inflight_drained=lambda: drained.append(True),
        )

        phase_issuer.inflight = 1
        phase_issuer.mark_inflight_complete()

        assert phase_issuer.inflight == 0
        assert drained == [True]

    def test_register_skipped_returns_none_when_stopped(self):
        phase_issuer = PhaseIssuer(
            FakeDataset(5), FakeIssuer(), FakePublisher(), lambda: True
        )
        assert phase_issuer.register_skipped(0) is None
        assert phase_issuer.issued_count == 0


# ---------------------------------------------------------------------------
# BenchmarkSession tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBenchmarkSession:
    @pytest.mark.asyncio
    async def test_endpoint_response_idle_timeout_waits_between_inflight_periods(self):
        """The guard arms with in-flight work and disarms when the phase drains."""
        loop = asyncio.get_running_loop()
        session = BenchmarkSession(
            FakeIssuer(), FakePublisher(), loop, endpoint_response_idle_timeout_s=60
        )
        phase_issuer = PhaseIssuer(
            FakeDataset(1),
            FakeIssuer(),
            FakePublisher(),
            lambda: False,
            on_inflight_started=session._on_inflight_started,
            on_inflight_drained=session._on_inflight_drained,
        )
        session._current_phase_issuer = phase_issuer

        phase_issuer.issue(0)
        assert session._progress_timer is not None

        phase_issuer.mark_inflight_complete()
        assert session._progress_timer is None
        assert session._fatal_error is None

    @pytest.mark.asyncio
    async def test_endpoint_response_idle_timeout_waits_for_an_active_phase(self):
        """No in-flight work means no armed timer, so an idle session never fires."""
        session = BenchmarkSession(
            FakeIssuer(),
            FakePublisher(),
            asyncio.get_running_loop(),
            endpoint_response_idle_timeout_s=0.01,
        )

        assert session._progress_timer is None
        await asyncio.sleep(0.05)
        assert session._fatal_error is None

    @pytest.mark.asyncio
    async def test_perf_cap_keeps_the_guard_watching_the_drain(self):
        """The perf issue cap stops issuing, but in-flight work is still guarded.

        `stop_current_phase` deliberately leaves the drain running, so the
        liveness guard must stay armed until the phase actually drains —
        otherwise a stall during drain would go undetected.
        """
        loop = asyncio.get_running_loop()
        session = BenchmarkSession(
            FakeIssuer(), FakePublisher(), loop, endpoint_response_idle_timeout_s=60
        )
        phase_issuer = PhaseIssuer(
            FakeDataset(1),
            FakeIssuer(),
            FakePublisher(),
            lambda: False,
            on_inflight_started=session._on_inflight_started,
            on_inflight_drained=session._on_inflight_drained,
        )
        phase_issuer.issue(0)
        session._current_phase_issuer = phase_issuer
        armed = session._progress_timer
        assert armed is not None

        # A strategy must be in flight for stop_current_phase to do anything.
        async def never() -> None:
            await asyncio.sleep(3600)

        session._strategy_task = asyncio.create_task(never())
        session.stop_current_phase()

        assert session._current_phase_stopped is True
        assert session._progress_timer is armed  # still watching the drain
        assert session._fatal_error is None

        phase_issuer.mark_inflight_complete()  # drain finishes
        assert session._progress_timer is None  # now retired

    @pytest.mark.asyncio
    async def test_endpoint_response_idle_timeout_stops_when_session_stops(self):
        """A normal stop must not be reported as an endpoint stall."""
        loop = asyncio.get_running_loop()
        session = BenchmarkSession(
            FakeIssuer(), FakePublisher(), loop, endpoint_response_idle_timeout_s=0.01
        )
        phase_issuer = PhaseIssuer(
            FakeDataset(1),
            FakeIssuer(),
            FakePublisher(),
            lambda: False,
            on_inflight_started=session._on_inflight_started,
        )
        phase_issuer.issue(0)
        session._current_phase_issuer = phase_issuer
        assert session._progress_timer is not None

        session.stop()

        assert session._progress_timer is None
        await asyncio.sleep(0.05)
        assert session._fatal_error is None

    @pytest.mark.asyncio
    async def test_endpoint_response_idle_timeout_stops_when_phase_changes(self):
        """A phase change leaves the session-lifetime guard idle, not failed."""
        loop = asyncio.get_running_loop()
        session = BenchmarkSession(
            FakeIssuer(), FakePublisher(), loop, endpoint_response_idle_timeout_s=0.01
        )
        phase_issuer = PhaseIssuer(
            FakeDataset(1),
            FakeIssuer(),
            FakePublisher(),
            lambda: False,
            on_inflight_started=session._on_inflight_started,
        )
        phase_issuer.issue(0)
        session._current_phase_issuer = phase_issuer
        assert session._progress_timer is not None

        # Swap in a phase with nothing in flight, then let the armed timer fire.
        session._current_phase_issuer = PhaseIssuer(
            FakeDataset(1), FakeIssuer(), FakePublisher(), lambda: False
        )
        session._fire_endpoint_response_idle_timeout()

        assert session._fatal_error is None
        assert session._progress_timer is None

    @pytest.mark.asyncio
    async def test_endpoint_response_idle_timeout_uses_one_timer(self):
        """Re-entering the armed state must not stack a second timer."""
        session = BenchmarkSession(
            FakeIssuer(),
            FakePublisher(),
            asyncio.get_running_loop(),
            endpoint_response_idle_timeout_s=60,
        )

        session._on_inflight_started()
        armed = session._progress_timer
        assert armed is not None

        session._on_inflight_started()

        assert session._progress_timer is armed
        session._disarm_endpoint_response_idle_timeout()

    @pytest.mark.asyncio
    async def test_response_activity_does_not_rearm_the_timer(self):
        """The receiver stamps a timestamp per chunk; it must not re-arm the timer.

        Streaming frame rate is QPS x output length, so anything the receiver
        does per chunk is paid per token.
        """
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._auto_respond = False
        session = BenchmarkSession(
            issuer, FakePublisher(), loop, endpoint_response_idle_timeout_s=60
        )
        phase_issuer = PhaseIssuer(
            FakeDataset(1),
            issuer,
            FakePublisher(),
            lambda: False,
            on_inflight_started=session._on_inflight_started,
        )
        query_id = phase_issuer.issue(0)
        session._current_phase_issuer = phase_issuer
        armed = session._progress_timer
        assert armed is not None
        before = session._last_response_progress_ns

        issuer.inject_response(StreamChunk(id=query_id, response_chunk="tok"))
        issuer.shutdown()  # None ends the receive loop
        await session._receive_responses()

        assert session._last_response_progress_ns != before  # stamp advanced
        assert session._progress_timer is armed  # same timer, not re-armed
        session._disarm_endpoint_response_idle_timeout()

    @pytest.mark.asyncio
    async def test_run_retires_an_active_endpoint_response_idle_timeout(self):
        """Session teardown leaves no guard task running, even on a long deadline."""
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        session = BenchmarkSession(
            issuer, FakePublisher(), loop, endpoint_response_idle_timeout_s=60
        )
        # The 60s deadline never elapses here, so the guard is retired by
        # teardown rather than by its own timeout.
        phases = [PhaseConfig("perf", _make_settings(n_samples=1), FakeDataset(1))]

        await asyncio.wait_for(session.run(phases), timeout=5.0)

        assert session._progress_timer is None
        assert session._fatal_error is None

    @pytest.mark.asyncio
    async def test_run_does_not_start_a_phase_after_a_fatal_watchdog_error(self):
        """A pending fatal error prevents a later phase from issuing work."""
        session = BenchmarkSession(
            FakeIssuer(), FakePublisher(), asyncio.get_running_loop()
        )
        session._fatal_error = EndpointResponseIdleTimeoutError("endpoint stalled")
        started_phases = []
        phase = PhaseConfig("perf", _make_settings(n_samples=1), FakeDataset(1))

        with pytest.raises(EndpointResponseIdleTimeoutError, match="endpoint stalled"):
            await session.run([phase], on_phase_start=started_phases.append)

        assert started_phases == []

    @pytest.mark.asyncio
    async def test_endpoint_response_idle_timeout_fails_instead_of_hanging(self):
        """A silent server hang must not wait for an unbounded drain."""
        loop = asyncio.get_running_loop()
        previous_task_factory = loop.get_task_factory()
        loop.set_task_factory(asyncio.eager_task_factory)
        issuer = FakeIssuer()
        issuer._loop = loop
        issuer._auto_respond = False
        session = BenchmarkSession(
            issuer, FakePublisher(), loop, endpoint_response_idle_timeout_s=0.02
        )
        phases = [PhaseConfig("perf", _make_settings(n_samples=1), FakeDataset(1))]

        try:
            with pytest.raises(
                EndpointResponseIdleTimeoutError, match="response idle timeout"
            ):
                await asyncio.wait_for(session.run(phases), timeout=1.0)
        finally:
            loop.set_task_factory(previous_task_factory)

    @pytest.mark.asyncio
    async def test_endpoint_response_idle_timeout_accepts_streaming_progress(self):
        """Chunks refresh the guard; only a silent in-flight request is fatal."""
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        issuer._auto_respond = False
        session = BenchmarkSession(
            issuer, FakePublisher(), loop, endpoint_response_idle_timeout_s=0.03
        )
        phases = [PhaseConfig("perf", _make_settings(n_samples=1), FakeDataset(1))]

        async def stream_response() -> None:
            while not issuer._issued:
                await asyncio.sleep(0.002)
            query = issuer._issued[0]
            for _ in range(3):
                await asyncio.sleep(0.015)
                issuer.inject_response(StreamChunk(id=query.id, response_chunk="x"))
            issuer.inject_response(QueryResult(id=query.id, response_output="done"))

        injector = asyncio.create_task(stream_response())
        result = await asyncio.wait_for(session.run(phases), timeout=1.0)
        await injector
        assert result.perf_results[0].issued_count == 1

    @pytest.mark.asyncio
    async def test_endpoint_response_idle_timeout_waits_for_other_responses_then_fails_lone_stall(
        self,
    ):
        """Session liveness tolerates one stuck request while other work responds.

        Once the healthy request completes, the stuck request is the only
        in-flight work. Its lack of any subsequent session-wide response
        progress must then fail the session after the configured interval.
        """
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._auto_respond = False
        session = BenchmarkSession(
            issuer, FakePublisher(), loop, endpoint_response_idle_timeout_s=0.03
        )
        phase_issuer = PhaseIssuer(
            FakeDataset(2),
            issuer,
            FakePublisher(),
            lambda: False,
            on_inflight_started=session._on_inflight_started,
            on_inflight_drained=session._on_inflight_drained,
        )
        session._current_phase_issuer = phase_issuer

        stuck_id = phase_issuer.issue(0)
        healthy_id = phase_issuer.issue(1)
        assert stuck_id is not None
        assert healthy_id is not None
        receiver = asyncio.create_task(session._receive_responses())

        try:
            # Responses for another in-flight request keep the session alive.
            for _ in range(3):
                await asyncio.sleep(0.012)
                issuer.inject_response(
                    StreamChunk(id=healthy_id, response_chunk="progress")
                )
                await asyncio.sleep(0)
                assert session._fatal_error is None

            issuer.inject_response(QueryResult(id=healthy_id, response_output="done"))
            await asyncio.sleep(0)
            assert phase_issuer.inflight == 1
            assert session._fatal_error is None

            # The remaining request is silent, so the next liveness deadline
            # fails the whole session.
            await asyncio.sleep(0.04)
            assert isinstance(session._fatal_error, EndpointResponseIdleTimeoutError)
            assert str(session._fatal_error).endswith("1 request(s) in flight")
        finally:
            issuer.shutdown()
            await receiver
            session._disarm_endpoint_response_idle_timeout()

    @pytest.mark.asyncio
    async def test_endpoint_response_idle_timeout_rearms_after_an_idle_gap(self):
        """A prior completion must not make the next request immediately stale."""

        class GapStrategy:
            async def execute(self, phase_issuer) -> None:
                phase_issuer.issue(0)
                await asyncio.sleep(0.04)
                phase_issuer.issue(1)

            def on_query_complete(self, query_id: str) -> None:
                pass

        loop = asyncio.get_running_loop()
        issuer = FakeIssuer(response_delay=0.001)
        issuer._loop = loop
        session = BenchmarkSession(
            issuer, FakePublisher(), loop, endpoint_response_idle_timeout_s=0.02
        )
        phases = [
            PhaseConfig(
                "perf",
                _make_settings(n_samples=2),
                FakeDataset(2),
                strategy=GapStrategy(),
            )
        ]

        result = await asyncio.wait_for(session.run(phases), timeout=1.0)
        assert result.perf_results[0].issued_count == 2

    @pytest.mark.asyncio
    async def test_receiver_exception_fails_session_instead_of_hanging(self):
        class FailingIssuer(FakeIssuer):
            async def recv(self) -> QueryResult | StreamChunk | None:
                raise OSError("connection reset")

        loop = asyncio.get_running_loop()
        session = BenchmarkSession(FailingIssuer(), FakePublisher(), loop)
        phases = [PhaseConfig("perf", _make_settings(n_samples=1), FakeDataset(1))]

        with pytest.raises(RuntimeError, match="Endpoint response receiver failed"):
            await asyncio.wait_for(session.run(phases), timeout=1.0)

    @pytest.mark.asyncio
    async def test_receiver_failure_does_not_mask_an_earlier_stall(self):
        """A stalled endpoint that then drops its connection still reports the stall.

        Without first-error-wins, the transport error that follows a watchdog
        firing overwrites the diagnosis the watchdog produced.
        """
        loop = asyncio.get_running_loop()
        session = BenchmarkSession(
            FakeIssuer(), FakePublisher(), loop, endpoint_response_idle_timeout_s=60
        )
        phase_issuer = PhaseIssuer(
            FakeDataset(1),
            FakeIssuer(),
            FakePublisher(),
            lambda: False,
            on_inflight_started=session._on_inflight_started,
        )
        phase_issuer.issue(0)
        session._current_phase_issuer = phase_issuer
        # The endpoint went silent long enough for the guard to fire. Both
        # stamps must age: the deadline is measured from the later of them.
        stalled_ns = time.monotonic_ns() - 120 * 1_000_000_000
        session._last_response_progress_ns = stalled_ns
        phase_issuer.inflight_started_ns = stalled_ns
        session._fire_endpoint_response_idle_timeout()
        assert isinstance(session._fatal_error, EndpointResponseIdleTimeoutError)

        # The dead connection now surfaces as a transport error in the receiver.
        session._stop_requested = False
        failing = FakeIssuer()

        async def boom() -> QueryResult | StreamChunk | None:
            raise OSError("connection reset")

        failing.recv = boom  # type: ignore[method-assign]
        session._issuer = failing
        await session._receive_responses()

        assert isinstance(session._fatal_error, EndpointResponseIdleTimeoutError)
        assert "response idle timeout" in str(session._fatal_error)

    @pytest.mark.asyncio
    async def test_single_perf_phase(self):
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        publisher = FakePublisher()

        session = BenchmarkSession(issuer, publisher, loop)
        phases = [
            PhaseConfig("perf", _make_settings(n_samples=5), FakeDataset(5)),
        ]
        result = await session.run(phases)

        assert len(result.phase_results) == 1
        assert result.perf_results[0].name == "perf"
        assert result.perf_results[0].issued_count == 5
        assert len(result.perf_results[0].uuid_to_index) == 5

        # Check session events
        started = publisher.events_of_type(SessionEventType.STARTED)
        ended = publisher.events_of_type(SessionEventType.ENDED)
        start_track = publisher.events_of_type(
            SessionEventType.START_PERFORMANCE_TRACKING
        )
        stop_track = publisher.events_of_type(
            SessionEventType.STOP_PERFORMANCE_TRACKING
        )
        assert len(started) == 1
        assert len(ended) == 1
        assert len(start_track) == 1
        assert len(stop_track) == 1
        assert publisher.events_of_type(SessionEventType.INTERRUPTED) == []

    @pytest.mark.asyncio
    async def test_accuracy_phase(self):
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        publisher = FakePublisher()

        session = BenchmarkSession(issuer, publisher, loop)
        phases = [
            PhaseConfig(
                "acc", _make_settings(n_samples=3), FakeDataset(3), PhaseType.ACCURACY
            ),
        ]
        result = await session.run(phases)

        assert len(result.accuracy_results) == 1
        assert result.accuracy_results[0].issued_count == 3
        # No tracking events for accuracy
        assert (
            len(publisher.events_of_type(SessionEventType.START_PERFORMANCE_TRACKING))
            == 0
        )

    @pytest.mark.asyncio
    async def test_warmup_produces_no_result(self):
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        publisher = FakePublisher()

        session = BenchmarkSession(issuer, publisher, loop)
        phases = [
            PhaseConfig(
                "warmup",
                _make_settings(n_samples=3),
                FakeDataset(3),
                PhaseType.WARMUP,
            ),
        ]
        result = await session.run(phases)
        assert len(result.phase_results) == 0

    @pytest.mark.asyncio
    async def test_multi_phase(self):
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        publisher = FakePublisher()

        session = BenchmarkSession(issuer, publisher, loop)
        phases = [
            PhaseConfig(
                "warmup",
                _make_settings(n_samples=2),
                FakeDataset(2),
                PhaseType.WARMUP,
            ),
            PhaseConfig(
                "perf",
                _make_settings(n_samples=5),
                FakeDataset(5),
                PhaseType.PERFORMANCE,
            ),
            PhaseConfig(
                "acc", _make_settings(n_samples=3), FakeDataset(3), PhaseType.ACCURACY
            ),
        ]
        result = await session.run(phases)

        assert len(result.perf_results) == 1
        assert result.perf_results[0].issued_count == 5
        assert len(result.accuracy_results) == 1
        assert result.accuracy_results[0].issued_count == 3

    @pytest.mark.asyncio
    async def test_stop_terminates_early(self):
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        publisher = FakePublisher()

        session = BenchmarkSession(issuer, publisher, loop)

        # Stop after a short delay
        loop.call_later(0.05, session.stop)

        phases = [
            PhaseConfig(
                "perf",
                _make_settings(n_samples=100_000, max_issue_duration_ms=10_000),
                FakeDataset(100),
            ),
        ]
        result = await session.run(phases)
        # Should have stopped early, not issued all 100k
        assert result.perf_results[0].issued_count < 100_000
        interrupted = publisher.events_of_type(SessionEventType.INTERRUPTED)
        ended = publisher.events_of_type(SessionEventType.ENDED)
        assert len(interrupted) == 1
        assert len(ended) == 1
        assert publisher.events.index(interrupted[0]) < publisher.events.index(ended[0])

    @pytest.mark.asyncio
    async def test_stop_current_phase_advances_to_accuracy(self):
        """A perf-phase timeout must end only that phase, not skip accuracy.

        Mirrors PerfPhaseTimeout firing mid-perf: stop_current_phase cancels
        the perf strategy without setting the session-wide stop flag, so the
        following accuracy phase still runs to completion.
        """
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        publisher = FakePublisher()

        session = BenchmarkSession(issuer, publisher, loop)
        loop.call_later(0.05, session.stop_current_phase)

        phases = [
            PhaseConfig(
                "perf",
                _make_settings(n_samples=100_000, max_issue_duration_ms=10_000),
                FakeDataset(100),
                PhaseType.PERFORMANCE,
            ),
            PhaseConfig(
                "acc", _make_settings(n_samples=3), FakeDataset(3), PhaseType.ACCURACY
            ),
        ]
        result = await asyncio.wait_for(session.run(phases), timeout=10.0)

        # Perf was cut short by the phase-scoped stop...
        assert result.perf_results[0].issued_count < 100_000
        # ...but the accuracy phase still ran to completion.
        assert len(result.accuracy_results) == 1
        assert result.accuracy_results[0].issued_count == 3
        # The session-wide stop flag was never set.
        assert session._stop_requested is False

    @pytest.mark.asyncio
    async def test_phase_start_hook_runs_before_issuing(self):
        """``on_phase_start`` runs to completion before the phase issues."""
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        publisher = FakePublisher()
        session = BenchmarkSession(issuer, publisher, loop)

        hook_done = False

        def hook(phase: PhaseConfig) -> None:
            nonlocal hook_done
            assert issuer._issued == []
            hook_done = True

        phases = [PhaseConfig("perf", _make_settings(n_samples=3), FakeDataset(3))]
        result = await session.run(phases, on_phase_start=hook)

        assert hook_done
        assert result.perf_results[0].issued_count == 3

    @pytest.mark.asyncio
    async def test_stop_current_phase_does_not_abandon_inflight_drain(self):
        loop = asyncio.get_running_loop()
        session = BenchmarkSession(FakeIssuer(), FakePublisher(), loop)
        stuck = SimpleNamespace(inflight=3)
        drain = asyncio.create_task(session._drain_inflight(stuck, timeout=None))
        await asyncio.sleep(0)
        session.stop_current_phase()
        await asyncio.sleep(0.02)

        assert not drain.done()
        session._drain_event.set()
        await drain

    @pytest.mark.asyncio
    async def test_drain_timeout_aborts_session(self):
        session = BenchmarkSession(
            FakeIssuer(), FakePublisher(), asyncio.get_running_loop()
        )
        stuck = SimpleNamespace(inflight=3)
        await session._drain_inflight(stuck, timeout=0)

        assert session.stop_requested is True

    @pytest.mark.asyncio
    async def test_on_sample_complete_callback(self):
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        publisher = FakePublisher()

        completed: list[str] = []

        def on_complete(result: QueryResult) -> None:
            completed.append(result.id)

        session = BenchmarkSession(
            issuer, publisher, loop, on_sample_complete=on_complete
        )
        phases = [
            PhaseConfig("perf", _make_settings(n_samples=5), FakeDataset(5)),
        ]
        await session.run(phases)
        assert len(completed) == 5

    @pytest.mark.asyncio
    async def test_stale_completions_ignored_by_strategy(self):
        """Responses from warmup phase should not affect perf phase strategy."""
        loop = asyncio.get_running_loop()
        publisher = FakePublisher()

        # Issuer that delays responses significantly so they arrive in next phase
        issuer = FakeIssuer(response_delay=0.1)
        issuer._loop = loop

        session = BenchmarkSession(issuer, publisher, loop)

        concurrency_settings = _make_settings(
            load_pattern=LoadPattern(
                type=LoadPatternType.CONCURRENCY, target_concurrency=2
            ),
            n_samples=3,
        )
        phases = [
            PhaseConfig(
                "sat", _make_settings(n_samples=2), FakeDataset(2), PhaseType.WARMUP
            ),
            PhaseConfig(
                "perf", concurrency_settings, FakeDataset(3), PhaseType.PERFORMANCE
            ),
        ]
        result = await session.run(phases)

        # Perf phase should complete with its own samples, not be confused by stale ones
        assert len(result.perf_results) == 1
        assert result.perf_results[0].issued_count == 3

    @pytest.mark.asyncio
    async def test_recv_none_triggers_stop(self):
        """If issuer.recv() returns None mid-phase, drain should abort quickly."""
        loop = asyncio.get_running_loop()
        publisher = FakePublisher()

        issuer = FakeIssuer()
        issuer._loop = loop
        issuer._auto_respond = False

        session = BenchmarkSession(issuer, publisher, loop)
        phases = [
            PhaseConfig("perf", _make_settings(n_samples=5), FakeDataset(5)),
        ]

        # Schedule transport close after a short delay — recv returns None
        loop.call_later(0.05, issuer.shutdown)

        # Session should complete quickly — recv None sets stop_requested,
        # which aborts drain. wait_for prevents CI hang if this regresses.
        result = await asyncio.wait_for(session.run(phases), timeout=10.0)
        assert result is not None

    @pytest.mark.asyncio
    async def test_streaming_query_completes_via_queryresult(self):
        """Streaming: StreamChunks publish timing events, QueryResult handles completion.

        The worker sends StreamChunk(first) → StreamChunk(delta) → QueryResult.
        Only the QueryResult decrements inflight and releases the concurrency
        semaphore. StreamChunks only publish timing events.
        """
        loop = asyncio.get_running_loop()
        publisher = FakePublisher()

        issuer = FakeIssuer()
        issuer._loop = loop
        issuer._auto_respond = False

        session = BenchmarkSession(issuer, publisher, loop)

        settings = _make_settings(
            load_pattern=LoadPattern(
                type=LoadPatternType.CONCURRENCY, target_concurrency=1
            ),
            n_samples=2,
        )
        phases = [PhaseConfig("perf", settings, FakeDataset(2))]

        async def inject_streaming_responses():
            """Simulate worker: StreamChunk(first) → StreamChunk(delta) → QueryResult."""
            while not issuer._issued:
                await asyncio.sleep(0.005)
            q1 = issuer._issued[0]
            issuer.inject_response(
                StreamChunk(id=q1.id, metadata={"first_chunk": True})
            )
            issuer.inject_response(StreamChunk(id=q1.id, response_chunk="more"))
            issuer.inject_response(QueryResult(id=q1.id, response_output="out1"))
            while len(issuer._issued) < 2:
                await asyncio.sleep(0.005)
            q2 = issuer._issued[1]
            issuer.inject_response(
                StreamChunk(id=q2.id, metadata={"first_chunk": True})
            )
            issuer.inject_response(StreamChunk(id=q2.id, response_chunk="more"))
            issuer.inject_response(QueryResult(id=q2.id, response_output="out2"))

        injector = asyncio.create_task(inject_streaming_responses())
        result = await asyncio.wait_for(session.run(phases), timeout=5.0)
        await injector

        assert result.perf_results[0].issued_count == 2
        recv_first = publisher.events_of_type(SampleEventType.RECV_FIRST)
        assert len(recv_first) == 2

    @pytest.mark.asyncio
    async def test_streaming_complete_not_before_chunks_of_one_drain(self):
        """COMPLETE is never stamped before the chunks of its own response.

        One transport drain decodes [chunk, chunk, result] before the session
        handles any of them, so QueryResult.completed_at is older than the
        chunks' handling time. Regression test for mlcommons/endpoints#533.
        """
        loop = asyncio.get_running_loop()
        publisher = FakePublisher()

        issuer = FakeIssuer()
        issuer._loop = loop
        issuer._auto_respond = False

        session = BenchmarkSession(issuer, publisher, loop)
        settings = _make_settings(
            load_pattern=LoadPattern(
                type=LoadPatternType.CONCURRENCY, target_concurrency=1
            ),
            n_samples=1,
        )
        phases = [PhaseConfig("perf", settings, FakeDataset(1))]

        async def inject_one_drain():
            while not issuer._issued:
                await asyncio.sleep(0.005)
            query_id = issuer._issued[0].id
            # Decoded first, as the transport decodes a whole drain at once.
            result = QueryResult(id=query_id, response_output="out")
            await asyncio.sleep(0.01)
            issuer.inject_response(
                StreamChunk(id=query_id, metadata={"first_chunk": True})
            )
            issuer.inject_response(StreamChunk(id=query_id, response_chunk="more"))
            issuer.inject_response(result)

        injector = asyncio.create_task(inject_one_drain())
        await asyncio.wait_for(session.run(phases), timeout=5.0)
        await injector

        recv_first = publisher.events_of_type(SampleEventType.RECV_FIRST)
        recv_non_first = publisher.events_of_type(SampleEventType.RECV_NON_FIRST)
        complete = publisher.events_of_type(SampleEventType.COMPLETE)
        assert len(recv_first) == len(recv_non_first) == len(complete) == 1
        assert (
            recv_first[0].timestamp_ns
            <= recv_non_first[0].timestamp_ns
            <= complete[0].timestamp_ns
        )

    @pytest.mark.asyncio
    async def test_concurrency_strategy_transport_close_no_deadlock(self):
        """ConcurrencyStrategy must not deadlock when transport closes mid-phase."""
        loop = asyncio.get_running_loop()
        publisher = FakePublisher()

        issuer = FakeIssuer(response_delay=999)  # Responses never arrive in time
        issuer._loop = loop
        issuer._auto_respond = False

        session = BenchmarkSession(issuer, publisher, loop)
        settings = _make_settings(
            load_pattern=LoadPattern(
                type=LoadPatternType.CONCURRENCY, target_concurrency=2
            ),
            n_samples=100,
        )
        phases = [PhaseConfig("perf", settings, FakeDataset(10))]

        # Close transport after strategy issues initial batch and blocks on semaphore
        loop.call_later(0.1, issuer.shutdown)

        # Must complete without deadlock — wait_for prevents CI hang
        result = await asyncio.wait_for(session.run(phases), timeout=5.0)
        assert result is not None

    @pytest.mark.asyncio
    async def test_on_sample_complete_called_for_streaming_query(self):
        """on_sample_complete fires exactly once per streaming query (on QueryResult).

        StreamChunks only publish timing events — callback fires only for QueryResult.
        """
        loop = asyncio.get_running_loop()
        publisher = FakePublisher()

        issuer = FakeIssuer()
        issuer._loop = loop
        issuer._auto_respond = False

        completed: list[QueryResult | StreamChunk] = []

        def on_complete(result: QueryResult | StreamChunk) -> None:
            completed.append(result)

        session = BenchmarkSession(
            issuer, publisher, loop, on_sample_complete=on_complete
        )
        settings = _make_settings(
            load_pattern=LoadPattern(
                type=LoadPatternType.CONCURRENCY, target_concurrency=1
            ),
            n_samples=1,
        )
        phases = [PhaseConfig("perf", settings, FakeDataset(1))]

        async def inject():
            while not issuer._issued:
                await asyncio.sleep(0.005)
            q = issuer._issued[0]
            issuer.inject_response(StreamChunk(id=q.id, metadata={"first_chunk": True}))
            issuer.inject_response(StreamChunk(id=q.id, response_chunk="more"))
            issuer.inject_response(QueryResult(id=q.id, response_output="done"))

        asyncio.create_task(inject())
        await asyncio.wait_for(session.run(phases), timeout=5.0)

        assert len(completed) == 1
        assert isinstance(completed[0], QueryResult)

    @pytest.mark.asyncio
    async def test_failed_query_published_as_error_event(self):
        """Bug #5: QueryResult with error should publish ErrorEventType, not just COMPLETE."""
        loop = asyncio.get_running_loop()
        publisher = FakePublisher()

        issuer = FakeIssuer()
        issuer._loop = loop
        issuer._auto_respond = False

        session = BenchmarkSession(issuer, publisher, loop)
        settings = _make_settings(n_samples=1)
        phases = [PhaseConfig("perf", settings, FakeDataset(1))]

        async def inject_error():
            while not issuer._issued:
                await asyncio.sleep(0.005)
            q = issuer._issued[0]
            issuer.inject_response(
                QueryResult(
                    id=q.id,
                    error=ErrorData(error_type="timeout", error_message="timed out"),
                )
            )

        asyncio.create_task(inject_error())
        await asyncio.wait_for(session.run(phases), timeout=5.0)

        # Should have published both COMPLETE and an error event
        complete_events = publisher.events_of_type(SampleEventType.COMPLETE)
        error_events = [
            e for e in publisher.events if isinstance(e.event_type, ErrorEventType)
        ]
        assert len(complete_events) == 1
        # Bug #5: error event should also be published
        assert len(error_events) == 1

        # ERROR must be emitted BEFORE COMPLETE so the metrics aggregator can
        # observe the in-flight tracked row before set_field(...COMPLETE...)
        # removes it. Reverting this order would silently zero
        # tracked_samples_failed.
        error_idx = publisher.events.index(error_events[0])
        complete_idx = publisher.events.index(complete_events[0])
        assert error_idx < complete_idx, (
            f"ERROR event must be emitted before COMPLETE for metrics "
            f"aggregator correctness; got error at idx {error_idx}, "
            f"complete at idx {complete_idx}"
        )

    @pytest.mark.asyncio
    async def test_complete_stamp_is_decode_time_floored_by_own_chunks(self):
        """COMPLETE keeps QueryResult.completed_at unless one of the response's
        own chunks was handled later; then it takes that chunk's stamp."""
        loop = asyncio.get_running_loop()
        publisher = FakePublisher()
        session = BenchmarkSession(FakeIssuer(), publisher, loop)

        late = QueryResult(id="q-late", response_output="out")
        session._handle_response(
            StreamChunk(id="q-late", metadata={"first_chunk": True}),
            late.completed_at + 500,
        )
        session._handle_response(late, late.completed_at + 900)
        early = QueryResult(id="q-early", response_output="out")
        session._handle_response(
            StreamChunk(id="q-early", metadata={"first_chunk": True}),
            early.completed_at - 500,
        )
        session._handle_response(early, early.completed_at + 900)

        complete = {
            e.sample_uuid: e.timestamp_ns
            for e in publisher.events_of_type(SampleEventType.COMPLETE)
        }
        assert complete == {
            "q-late": late.completed_at + 500,
            "q-early": early.completed_at,
        }
        assert session._last_chunk_ns == {}

    @pytest.mark.asyncio
    async def test_chunk_stamp_kept_only_for_active_queries(self):
        """Chunks of stale (previous-phase) or terminated queries may never get
        a QueryResult, so their stamps are not kept."""
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._auto_respond = False
        publisher = FakePublisher()
        session = BenchmarkSession(issuer, publisher, loop)
        phase_issuer = PhaseIssuer(FakeDataset(2), issuer, publisher, lambda: False)
        session._current_phase_issuer = phase_issuer
        active = phase_issuer.issue(0)
        terminated = phase_issuer.issue(1)
        phase_issuer.completed_uuids.add(terminated)

        for query_id in (active, terminated, "q-stale"):
            session._handle_response(
                StreamChunk(id=query_id, metadata={"first_chunk": True}), 100
            )

        assert session._last_chunk_ns == {active: 100}
        assert len(publisher.events_of_type(SampleEventType.RECV_FIRST)) == 3

    @pytest.mark.asyncio
    async def test_late_chunk_drops_stamp_of_terminated_query(self):
        """A chunk that arrives after a synthetic termination removes the stamp
        recorded before it, since no QueryResult will pop it."""
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._auto_respond = False
        publisher = FakePublisher()
        session = BenchmarkSession(issuer, publisher, loop)
        phase_issuer = PhaseIssuer(FakeDataset(1), issuer, publisher, lambda: False)
        session._current_phase_issuer = phase_issuer
        query_id = phase_issuer.issue(0)

        session._handle_response(
            StreamChunk(id=query_id, metadata={"first_chunk": True}), 100
        )
        phase_issuer.completed_uuids.add(query_id)
        phase_issuer.uuid_to_conv_info.pop(query_id)
        session._handle_response(StreamChunk(id=query_id, response_chunk="x"), 200)

        assert session._last_chunk_ns == {}

    @pytest.mark.asyncio
    async def test_phase_end_drops_chunk_stamps_of_terminated_queries(self):
        """A turn timeout after some chunks publishes a synthetic failure and no
        QueryResult follows, so the phase end drops that query's stamp."""
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._auto_respond = False
        issuer._loop = loop
        session = BenchmarkSession(issuer, FakePublisher(), loop)

        class TimeoutAfterChunkStrategy:
            async def execute(self, phase_issuer) -> None:
                query_id = phase_issuer.issue(0)
                issuer.inject_response(
                    StreamChunk(id=query_id, metadata={"first_chunk": True})
                )
                while query_id not in session._last_chunk_ns:
                    await asyncio.sleep(0)
                # The state changes of AgenticInferenceStrategy._handle_timeout.
                phase_issuer.mark_inflight_complete()
                phase_issuer.completed_uuids.add(query_id)
                phase_issuer.uuid_to_conv_info.pop(query_id)

            def on_query_complete(self, query_id: str) -> None:
                pass

        phase = PhaseConfig(
            "perf",
            _make_settings(n_samples=1),
            FakeDataset(1),
            strategy=TimeoutAfterChunkStrategy(),
        )
        session._recv_task = asyncio.create_task(session._receive_responses())
        try:
            await asyncio.wait_for(session._run_phase(phase), timeout=1.0)
            assert session._last_chunk_ns == {}
        finally:
            issuer.shutdown()
            await session._recv_task

    @pytest.mark.asyncio
    async def test_handle_response_stamps_conversation_id_and_turn(self):
        """All event types inherit (conv_id, turn) seeded at issue time; streaming
        events use .get() so the entry survives for the terminal QueryResult pop."""
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        publisher = FakePublisher()
        session = BenchmarkSession(issuer, publisher, loop)

        phase_issuer = PhaseIssuer(FakeDataset(3), issuer, publisher, lambda: False)
        session._current_phase_issuer = phase_issuer

        # Streaming path: entry stays available for the terminal COMPLETE pop.
        phase_issuer.uuid_to_conv_info["q-stream"] = ("conv-s", 7)
        session._handle_response(
            StreamChunk(id="q-stream", metadata={"first_chunk": True}), 1_000
        )
        session._handle_response(
            StreamChunk(id="q-stream", response_chunk="delta"), 1_001
        )
        assert (
            publisher.events_of_type(SampleEventType.RECV_FIRST)[0].conversation_id,
            publisher.events_of_type(SampleEventType.RECV_FIRST)[0].turn,
        ) == ("conv-s", 7)
        assert (
            publisher.events_of_type(SampleEventType.RECV_NON_FIRST)[0].conversation_id,
            publisher.events_of_type(SampleEventType.RECV_NON_FIRST)[0].turn,
        ) == ("conv-s", 7)
        # Chunk events carry the caller's arrival stamp, not a fresh clock read.
        assert (
            publisher.events_of_type(SampleEventType.RECV_FIRST)[0].timestamp_ns
            == 1_000
        )
        assert (
            publisher.events_of_type(SampleEventType.RECV_NON_FIRST)[0].timestamp_ns
            == 1_001
        )
        assert "q-stream" in phase_issuer.uuid_to_conv_info

        # Success path: COMPLETE inherits conv info, entry is popped.
        phase_issuer.uuid_to_index["q-ok"] = 0
        phase_issuer.uuid_to_conv_info["q-ok"] = ("conv-9", 5)
        phase_issuer.inflight = 1
        ok_resp = QueryResult(
            id="q-ok",
            response_output="ok",
            metadata={"finish_reason": "stop", "worker_id": 3},
        )
        session._handle_response(ok_resp, 1_002)
        complete = publisher.events_of_type(SampleEventType.COMPLETE)
        assert [(e.conversation_id, e.turn) for e in complete] == [("conv-9", 5)]
        assert complete[0].finish_reason == "stop"
        assert complete[0].worker_id == 3
        # Without chunks, COMPLETE keeps the decode-time QueryResult.completed_at.
        assert complete[0].timestamp_ns == ok_resp.completed_at
        assert "q-ok" not in phase_issuer.uuid_to_conv_info
        assert "q-ok" not in phase_issuer.completed_uuids

        # Error path: ERROR (emitted before COMPLETE) also carries conv info.
        phase_issuer.uuid_to_index["q-err"] = 1
        phase_issuer.uuid_to_conv_info["q-err"] = ("conv-err", 2)
        phase_issuer.inflight = 1
        session._handle_response(
            QueryResult(
                id="q-err",
                error=ErrorData(error_type="boom", error_message="x"),
            ),
            1_003,
        )
        error_events = [
            e for e in publisher.events if isinstance(e.event_type, ErrorEventType)
        ]
        assert [(e.conversation_id, e.turn) for e in error_events] == [("conv-err", 2)]
        complete = publisher.events_of_type(SampleEventType.COMPLETE)
        assert (complete[-1].conversation_id, complete[-1].turn) == ("conv-err", 2)
        assert "q-err" not in phase_issuer.completed_uuids


@pytest.mark.unit
class TestBenchmarkSessionPoissonIntegration:
    """Poisson strategy (TimedIssueStrategy) integration with session."""

    @pytest.mark.asyncio
    async def test_poisson_issues_all_samples(self):
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        publisher = FakePublisher()

        session = BenchmarkSession(issuer, publisher, loop)
        poisson_settings = _make_settings(
            load_pattern=LoadPattern(type=LoadPatternType.POISSON, target_qps=5000.0),
            n_samples=8,
        )
        phases = [
            PhaseConfig("perf", poisson_settings, FakeDataset(8)),
        ]
        result = await asyncio.wait_for(session.run(phases), timeout=10.0)

        assert len(result.perf_results) == 1
        assert result.perf_results[0].issued_count == 8

    @pytest.mark.asyncio
    async def test_poisson_respects_stop(self):
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        publisher = FakePublisher()

        session = BenchmarkSession(issuer, publisher, loop)
        poisson_settings = _make_settings(
            load_pattern=LoadPattern(type=LoadPatternType.POISSON, target_qps=100.0),
            n_samples=100_000,
            max_issue_duration_ms=60_000,
        )
        phases = [
            PhaseConfig("perf", poisson_settings, FakeDataset(100)),
        ]
        loop.call_later(0.05, session.stop)
        result = await asyncio.wait_for(session.run(phases), timeout=10.0)
        assert result.perf_results[0].issued_count < 100_000


@pytest.mark.unit
class TestBenchmarkSessionMaxDuration:
    """max_issue_duration_ms timeout: phase stops after duration even with samples remaining."""

    @pytest.mark.asyncio
    async def test_max_issue_duration_stops_phase(self):
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        publisher = FakePublisher()

        session = BenchmarkSession(issuer, publisher, loop)
        # Very short max_duration with many samples to issue
        settings = _make_settings(
            load_pattern=LoadPattern(type=LoadPatternType.POISSON, target_qps=10.0),
            n_samples=100_000,
            max_issue_duration_ms=50,
        )
        phases = [PhaseConfig("perf", settings, FakeDataset(100))]
        result = await asyncio.wait_for(session.run(phases), timeout=10.0)

        # Should have stopped well before issuing all samples
        assert result.perf_results[0].issued_count < 100_000

    @pytest.mark.asyncio
    async def test_max_issue_duration_with_burst(self):
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        publisher = FakePublisher()

        session = BenchmarkSession(issuer, publisher, loop)
        settings = _make_settings(n_samples=1_000_000, max_issue_duration_ms=20)
        phases = [PhaseConfig("perf", settings, FakeDataset(100))]
        result = await asyncio.wait_for(session.run(phases), timeout=10.0)

        # Burst fires fast, but stop_check should cut it short
        assert result.perf_results[0].issued_count < 1_000_000


@pytest.mark.unit
class TestBenchmarkSessionAccuracyErrorHandling:
    """Error handling in accuracy phase: query fails, verify it doesn't corrupt scoring."""

    @pytest.mark.asyncio
    async def test_failed_query_in_accuracy_phase_preserves_uuid_map(self):
        loop = asyncio.get_running_loop()
        publisher = FakePublisher()
        issuer = FakeIssuer()
        issuer._loop = loop
        issuer._auto_respond = False

        completed_results: list[QueryResult | StreamChunk] = []

        def on_complete(result: QueryResult | StreamChunk) -> None:
            completed_results.append(result)

        session = BenchmarkSession(
            issuer, publisher, loop, on_sample_complete=on_complete
        )
        settings = _make_settings(n_samples=3)
        phases = [
            PhaseConfig("acc", settings, FakeDataset(3), PhaseType.ACCURACY),
        ]

        async def inject_mixed_responses():
            while len(issuer._issued) < 3:
                await asyncio.sleep(0.005)
            # First query: success
            issuer.inject_response(
                QueryResult(id=issuer._issued[0].id, response_output="answer1")
            )
            # Second query: error
            issuer.inject_response(
                QueryResult(
                    id=issuer._issued[1].id,
                    error=ErrorData(error_type="timeout", error_message="timed out"),
                )
            )
            # Third query: success
            issuer.inject_response(
                QueryResult(id=issuer._issued[2].id, response_output="answer3")
            )

        asyncio.create_task(inject_mixed_responses())
        result = await asyncio.wait_for(session.run(phases), timeout=5.0)

        assert len(result.accuracy_results) == 1
        acc = result.accuracy_results[0]
        # All 3 samples should be in uuid_to_index, including the failed one
        assert acc.issued_count == 3
        assert len(acc.uuid_to_index) == 3
        # on_sample_complete should have fired for all 3
        assert len(completed_results) == 3

    @pytest.mark.asyncio
    async def test_error_event_published_in_accuracy_phase(self):
        loop = asyncio.get_running_loop()
        publisher = FakePublisher()
        issuer = FakeIssuer()
        issuer._loop = loop
        issuer._auto_respond = False

        session = BenchmarkSession(issuer, publisher, loop)
        settings = _make_settings(n_samples=1)
        phases = [
            PhaseConfig("acc", settings, FakeDataset(1), PhaseType.ACCURACY),
        ]

        async def inject_error():
            while not issuer._issued:
                await asyncio.sleep(0.005)
            issuer.inject_response(
                QueryResult(
                    id=issuer._issued[0].id,
                    error=ErrorData(error_type="server_error", error_message="500"),
                )
            )

        asyncio.create_task(inject_error())
        await asyncio.wait_for(session.run(phases), timeout=5.0)

        error_events = [
            e for e in publisher.events if isinstance(e.event_type, ErrorEventType)
        ]
        assert len(error_events) == 1


@pytest.mark.unit
class TestBenchmarkSessionMultiPhaseSatPerfSequence:
    """Multi-perf + warmup sequence (sat -> perf -> sat -> perf)."""

    @pytest.mark.asyncio
    async def test_sat_perf_sat_perf(self):
        loop = asyncio.get_running_loop()
        issuer = FakeIssuer()
        issuer._loop = loop
        publisher = FakePublisher()

        session = BenchmarkSession(issuer, publisher, loop)
        phases = [
            PhaseConfig(
                "warmup1",
                _make_settings(n_samples=2),
                FakeDataset(2),
                PhaseType.WARMUP,
            ),
            PhaseConfig(
                "perf1",
                _make_settings(n_samples=4),
                FakeDataset(4),
                PhaseType.PERFORMANCE,
            ),
            PhaseConfig(
                "warmup2",
                _make_settings(n_samples=3),
                FakeDataset(3),
                PhaseType.WARMUP,
            ),
            PhaseConfig(
                "perf2",
                _make_settings(n_samples=6),
                FakeDataset(6),
                PhaseType.PERFORMANCE,
            ),
        ]
        result = await asyncio.wait_for(session.run(phases), timeout=10.0)

        # Both perf phases should produce results
        assert len(result.perf_results) == 2
        assert result.perf_results[0].name == "perf1"
        assert result.perf_results[0].issued_count == 4
        assert result.perf_results[1].name == "perf2"
        assert result.perf_results[1].issued_count == 6

        # Saturation phases produce no results
        assert len(result.phase_results) == 2

        # Should have start/stop tracking for each perf phase
        start_track = publisher.events_of_type(
            SessionEventType.START_PERFORMANCE_TRACKING
        )
        stop_track = publisher.events_of_type(
            SessionEventType.STOP_PERFORMANCE_TRACKING
        )
        assert len(start_track) == 2
        assert len(stop_track) == 2


@pytest.mark.unit
class TestBenchmarkSessionStaleStreamChunk:
    """Stale StreamChunk from previous phase is ignored."""

    @pytest.mark.asyncio
    async def test_stale_stream_chunk_ignored(self):
        """StreamChunk from warmup phase should not affect perf phase counts."""
        loop = asyncio.get_running_loop()
        publisher = FakePublisher()

        issuer = FakeIssuer()
        issuer._loop = loop
        issuer._auto_respond = False

        completed: list[str] = []

        def on_complete(result: QueryResult | StreamChunk) -> None:
            completed.append(result.id)

        session = BenchmarkSession(
            issuer, publisher, loop, on_sample_complete=on_complete
        )

        # Saturation with slow responses, perf with concurrency
        sat_settings = _make_settings(n_samples=2)
        perf_settings = _make_settings(
            load_pattern=LoadPattern(
                type=LoadPatternType.CONCURRENCY, target_concurrency=1
            ),
            n_samples=2,
        )

        phases = [
            PhaseConfig(
                "sat", sat_settings, FakeDataset(2), PhaseType.WARMUP, drain_after=False
            ),
            PhaseConfig("perf", perf_settings, FakeDataset(2), PhaseType.PERFORMANCE),
        ]

        async def inject_responses():
            # Wait for warmup queries
            while len(issuer._issued) < 2:
                await asyncio.sleep(0.005)
            sat_ids = [q.id for q in issuer._issued[:2]]

            # Wait for perf phase queries to start
            while len(issuer._issued) < 3:
                await asyncio.sleep(0.005)

            # Inject stale StreamChunks from warmup phase into perf phase
            issuer.inject_response(StreamChunk(id=sat_ids[0], response_chunk="stale"))
            issuer.inject_response(StreamChunk(id=sat_ids[1], response_chunk="stale"))

            # Now complete the perf queries
            perf_queries = issuer._issued[2:]
            for q in perf_queries:
                issuer.inject_response(QueryResult(id=q.id, response_output="ok"))
            # Wait for second perf query if not yet issued
            while len(issuer._issued) < 4:
                await asyncio.sleep(0.005)
                for q in issuer._issued[2:]:
                    if q.id not in list(completed):
                        issuer.inject_response(
                            QueryResult(id=q.id, response_output="ok")
                        )

        asyncio.create_task(inject_responses())
        result = await asyncio.wait_for(session.run(phases), timeout=5.0)

        # Perf phase should have exactly 2 issued samples
        assert len(result.perf_results) == 1
        assert result.perf_results[0].issued_count == 2
        # on_sample_complete should only be called for perf-phase queries
        # (stale sat queries are not in perf's uuid_to_index)
        for cid in completed:
            assert cid in result.perf_results[0].uuid_to_index


@pytest.mark.unit
class TestSessionResult:
    def test_perf_results_filter(self):
        results = [
            PhaseResult("sat", PhaseType.WARMUP, {}, 0, 0, 0),
            PhaseResult("perf1", PhaseType.PERFORMANCE, {"a": 1}, 10, 0, 100),
            PhaseResult("perf2", PhaseType.PERFORMANCE, {"b": 2}, 20, 100, 200),
            PhaseResult("acc", PhaseType.ACCURACY, {"c": 3}, 5, 200, 300),
        ]
        sr = SessionResult("test", results, 0, 300)
        assert len(sr.perf_results) == 2
        assert len(sr.accuracy_results) == 1
        assert sr.perf_results[0].name == "perf1"


@pytest.mark.unit
class TestBenchmarkSessionHandleResponse:
    """Direct invocation of BenchmarkSession._handle_response (no session.run)."""

    @pytest.mark.asyncio
    async def test_drops_late_response_after_timeout(self):
        """A late QueryResult for a query already in completed_uuids must be a no-op:
        no duplicate ERROR/COMPLETE publish and no second inflight decrement."""
        loop = asyncio.get_running_loop()
        dataset = FakeDataset(1)
        issuer = FakeIssuer()
        publisher = FakePublisher()
        phase_issuer = PhaseIssuer(dataset, issuer, publisher, lambda: False)

        phase_issuer.uuid_to_index["q-late"] = 0
        phase_issuer.completed_uuids.add("q-late")
        phase_issuer.inflight = 1

        session = BenchmarkSession(issuer, publisher, loop)
        session._current_phase_issuer = phase_issuer

        late_resp = QueryResult(
            id="q-late",
            error=ErrorData(error_type="late", error_message="late arrival"),
        )
        session._handle_response(late_resp, 1_004)

        assert publisher.events == []
        assert phase_issuer.inflight == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "counts,expected",
        [
            ((11, 3), (11, 3)),
            ((None, None), (msgspec.UNSET, msgspec.UNSET)),
            ((None, 3), (msgspec.UNSET, 3)),
            ((11, None), (11, msgspec.UNSET)),
            ((0, 0), (0, 0)),
            ((TOKEN_HDR_HIGH, TOKEN_HDR_HIGH), (TOKEN_HDR_HIGH, TOKEN_HDR_HIGH)),
        ],
        ids=["ints", "missing", "prompt_missing", "completion_missing", "zero", "max"],
    )
    async def test_session_lifts_the_counts_put_server_usage_wrote(
        self, counts, expected
    ):
        metadata: dict[str, Any] = {}
        put_server_usage(metadata, *counts)
        publisher = FakePublisher()
        session = BenchmarkSession(FakeIssuer(), publisher, asyncio.get_running_loop())
        session._handle_response(
            QueryResult(id="q", response_output="ab", metadata=metadata), 1_000
        )
        (complete,) = publisher.events_of_type(SampleEventType.COMPLETE)
        assert (complete.prompt_tokens, complete.completion_tokens) == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", [None, "11", 11.0, True], ids=repr)
    async def test_session_drops_a_non_int_count_under_the_usage_keys(self, value):
        """A count another writer left under the usage keys must not reach the
        typed EventRecord: it would fail the aggregator's decode of COMPLETE."""
        publisher = FakePublisher()
        session = BenchmarkSession(FakeIssuer(), publisher, asyncio.get_running_loop())
        metadata = {PROMPT_TOKENS_KEY: value, COMPLETION_TOKENS_KEY: value}
        session._handle_response(
            QueryResult(id="q", response_output="ab", metadata=metadata), 1_000
        )
        (complete,) = publisher.events_of_type(SampleEventType.COMPLETE)
        assert complete.prompt_tokens is msgspec.UNSET
        assert complete.completion_tokens is msgspec.UNSET


class NoopStrategy:
    """Issues nothing, so ``_run_phase`` returns without any in-flight work."""

    async def execute(self, phase_issuer) -> None:
        return None


@pytest.mark.unit
class TestPhaseStartEvent:
    """PHASE_START announces each phase's shape on the wire."""

    @staticmethod
    async def _run(dataset, phase_type=PhaseType.PERFORMANCE, drain=True):
        publisher = FakePublisher()
        session = BenchmarkSession(FakeIssuer(), publisher, asyncio.get_running_loop())
        await session._run_phase(
            PhaseConfig(
                name="p",
                runtime_settings=_make_settings(n_samples=dataset.num_samples()),
                dataset=dataset,
                phase_type=phase_type,
                drain_after=drain,
                strategy=NoopStrategy(),
            )
        )
        return publisher

    async def _phase_data(self, *args, **kwargs):
        starts = (await self._run(*args, **kwargs)).events_of_type(
            SessionEventType.PHASE_START
        )
        assert len(starts) == 1
        return starts[0].data

    @pytest.mark.asyncio
    async def test_single_turn_dataset_reports_sample_count(self):
        assert await self._phase_data(FakeDataset(7)) == PhaseData(
            phase_type=PhaseType.PERFORMANCE,
            drain_after=True,
            num_turns=7,
            num_trajectories=0,
        )

    @pytest.mark.asyncio
    async def test_agentic_dataset_reports_turns_and_trajectories(self):
        dataset = FakeDataset(7)
        # num_turns is turns issued in one pass -- every turn across every
        # conversation, not the per-conversation ceiling.
        dataset.conversation_metadata = SimpleNamespace(
            samples=[object()] * 11, max_turns_per_conv=4, num_conversations=3
        )
        assert await self._phase_data(dataset) == PhaseData(
            phase_type=PhaseType.PERFORMANCE,
            drain_after=True,
            num_turns=11,
            num_trajectories=3,
        )

    @pytest.mark.asyncio
    async def test_published_for_non_performance_phases_too(self):
        data = await self._phase_data(
            FakeDataset(2), phase_type=PhaseType.WARMUP, drain=False
        )
        assert (data.phase_type, data.drain_after) == ("warmup", False)

    @pytest.mark.asyncio
    async def test_precedes_start_performance_tracking(self):
        publisher = await self._run(FakeDataset(1))
        order = [
            e.event_type
            for e in publisher.events
            if e.event_type
            in (
                SessionEventType.PHASE_START,
                SessionEventType.START_PERFORMANCE_TRACKING,
            )
        ]
        assert order == [
            SessionEventType.PHASE_START,
            SessionEventType.START_PERFORMANCE_TRACKING,
        ]
