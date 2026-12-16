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

"""Async agentic inference load strategy implementing the LoadStrategy protocol."""

import asyncio
import hashlib
import logging
import random
import time
from collections import defaultdict
from typing import Any

from ..config.schema import AgenticInferenceConfig
from ..core.record import ErrorEventType, EventRecord, SampleEventType
from ..core.types import ErrorData, QueryResult
from ..dataset_manager.agentic_inference_dataset import ConversationMetadata
from ..exceptions import InputValidationError
from .conversation_manager import ConversationManager
from .sample_order import (
    SampleOrder,
    SequentialSampleOrder,
    WithoutReplacementSampleOrder,
)
from .strategy import PhaseIssuerProtocol

logger = logging.getLogger(__name__)

# Default turn timeout when no AgenticInferenceConfig is provided.
_DEFAULT_TURN_TIMEOUT_S = 86400.0

ConversationTurn = tuple[int, int]
ConversationTurns = list[ConversationTurn]
ActiveConversationState = tuple[str, ConversationTurns, int, int]
ConversationInstance = tuple[str, str, ConversationTurns, int]


def system_salt_target(messages: list[dict]) -> tuple[int, int | None] | None:
    """Where salt goes in ``messages``: ``(message index, content part index)``.

    The target is the first system message whose content is a string (part index
    ``None``) or a list of content parts with a text part (the first one); ``None``
    when there is no such message.

    Example:
        ``[{"role": "system", "content": [{"type": "text", "text": "Be brief"}]},
        {"role": "user", "content": "hi"}]`` gives ``(0, 0)``.
    """
    for index, message in enumerate(messages):
        if message.get("role") != "system":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return index, None
        if isinstance(content, list | tuple):
            for part_index, part in enumerate(content):
                if (
                    isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                ):
                    return index, part_index
    return None


def expected_agentic_sample_count(
    dataset_metadata: ConversationMetadata,
    num_trajectories_to_issue: int | None,
    rng_sample_index: random.Random | None = None,
) -> int:
    """Return the client-turn count for the requested trajectory instances."""
    turn_counts = list(dataset_metadata.client_turns_per_conversation.values())
    if not turn_counts:
        return 0

    trajectory_count = (
        num_trajectories_to_issue
        if num_trajectories_to_issue is not None
        else len(turn_counts)
    )
    if rng_sample_index is None:
        order: SampleOrder = SequentialSampleOrder(
            n_samples_in_dataset=len(turn_counts)
        )
    else:
        # Mirror the scheduler order so a partial trajectory budget counts the
        # same conversations without advancing the RNG used for actual
        # issuance.
        rng_copy = random.Random()
        rng_copy.setstate(rng_sample_index.getstate())
        order = WithoutReplacementSampleOrder(
            n_samples_in_dataset=len(turn_counts),
            rng=rng_copy,
        )

    return sum(turn_counts[next(order)] for _ in range(trajectory_count))


class AgenticInferenceStrategy:
    """Event-driven agentic inference strategy. Completion of each turn triggers the next.

    execute() seeds the first N conversations (issues turn 1 for each), then
    awaits _all_done. Conversation start order uses the same without-replacement
    shuffle as non-agentic datasets when rng_sample_index is provided
    (RuntimeSettings.rng_sample_index / dataloader_random_seed); turns inside a
    conversation stay in dataset order. on_sample_complete() is called
    synchronously from the receive coroutine for each response — it issues the
    next turn immediately (zero event-loop iterations between response and next
    issuance), or starts a new conversation when the current one finishes all
    turns.

    At most target_concurrency conversations are active simultaneously. When
    target_concurrency is None, all conversations start at once.

    A turn-level timeout aborts the remaining client turns of that conversation
    because subsequent turns depend on the timed-out response. The timed-out
    turn and all downstream turns are marked failed.

    Integration with BenchmarkSession:
    - execute(): seeds conversations, awaits completion
    - on_query_complete(): no-op (required by LoadStrategy protocol)
    - on_sample_complete(): routes completed QueryResult, issues next turn

    The response routing path:
    1. _issue_next_turn issues turn N via phase_issuer.issue(idx) → query_id
    2. _issue_next_turn stores conv_id in _inflight[query_id]
    3. BenchmarkSession calls on_sample_complete(result) with the QueryResult
    4. on_sample_complete looks up conv_id from _inflight, calls mark_turn_complete
    5. on_sample_complete calls _issue_next_turn for turn N+1 (synchronously)
    """

    def __init__(
        self,
        conversation_manager: ConversationManager,
        dataset_metadata: ConversationMetadata,
        agentic_inference_config: AgenticInferenceConfig | None = None,
        target_concurrency: int | None = None,
        rng_sample_index: random.Random | None = None,
    ):
        """Initialize agentic inference strategy.

        Args:
            conversation_manager: Manages conversation sequencing state.
            dataset_metadata: ConversationMetadata from AgenticInferenceDataset (after load()).
            agentic_inference_config: Agentic inference conversation configuration.
            target_concurrency: Maximum number of simultaneously active conversations.
                None means all conversations run concurrently.
            rng_sample_index: Dataloader RNG used to shuffle conversation start
                order (same seed as non-agentic WithoutReplacementSampleOrder).
                None keeps dataset encounter order.
        """
        self._conv_manager = conversation_manager
        self._dataset_metadata = dataset_metadata
        self._agentic_inference_config = agentic_inference_config
        self._num_trajectories_to_issue = (
            agentic_inference_config.num_trajectories_to_issue
            if agentic_inference_config is not None
            else None
        )
        self._stop_issuing_on_first_user_complete = (
            agentic_inference_config.stop_issuing_on_first_user_complete
            if agentic_inference_config is not None
            else False
        )
        self._turn_timeout_s = (
            agentic_inference_config.turn_timeout_s
            if agentic_inference_config is not None
            else _DEFAULT_TURN_TIMEOUT_S
        )
        self._target_concurrency = target_concurrency
        self._rng_sample_index = rng_sample_index
        self._enable_salt = (
            agentic_inference_config.enable_salt
            if agentic_inference_config is not None
            else False
        )

        # Composite on_sample_complete callback set by execute.py; used by
        # _handle_timeout to route synthetic failure results.
        self._session_on_sample_complete: Any | None = None
        self._session_publisher: Any | None = None

        # Maps query_id -> conversation_id for routing completions.
        self._inflight: dict[str, str] = {}

        # Event-driven state — populated in execute().
        self._base_convs: list[tuple[str, ConversationTurns]] = []
        self._conversation_order: SampleOrder | None = None
        self._active_iters: dict[str, ActiveConversationState] = {}
        self._timeout_handles: dict[str, asyncio.TimerHandle] = {}
        self._delay_handles: dict[str, asyncio.TimerHandle] = {}
        self._error: BaseException | None = None
        self._all_done: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._phase_issuer: PhaseIssuerProtocol | None = None
        self._stopping = False
        self._started_trajectory_count = 0
        self._performance_tracking_stopped = False

    async def execute(self, phase_issuer: PhaseIssuerProtocol) -> int:
        """Drive agentic inference sample issuance.

        Args:
            phase_issuer: Interface for issuing samples to the endpoint.

        Returns:
            Total count of samples issued.
        """
        self._phase_issuer = phase_issuer
        self._loop = asyncio.get_running_loop()
        self._all_done = asyncio.Event()
        self._error = None
        self._stopping = False
        self._active_iters.clear()
        self._inflight.clear()
        self._started_trajectory_count = 0
        self._performance_tracking_stopped = False

        conv_samples: dict[str, ConversationTurns] = defaultdict(list)
        for sample_meta in self._dataset_metadata.samples:
            conv_id = sample_meta.conversation_id
            assert sample_meta.sample_index is not None
            conv_samples[conv_id].append((sample_meta.sample_index, sample_meta.turn))

        self._base_convs = [
            (conv_id, sorted(turns, key=lambda x: x[1]))
            for conv_id, turns in conv_samples.items()
        ]
        self._conversation_order = self._make_conversation_order()
        self._validate_salt_system_prompts()
        n_to_start = self._initial_conversations_to_start()
        try:
            for _ in range(n_to_start):
                self._start_conversation()

            if not self._has_work_remaining():
                return phase_issuer.issued_count

            await self._all_done.wait()
            if self._error is not None:
                raise self._error
            return phase_issuer.issued_count
        finally:
            for handle in self._timeout_handles.values():
                handle.cancel()
            self._timeout_handles.clear()
            for handle in self._delay_handles.values():
                handle.cancel()
            self._delay_handles.clear()
            if self._inflight:
                logger.warning(
                    "%d query(ies) never received a response (session stop or transport failure): %s",
                    len(self._inflight),
                    list(self._inflight.keys()),
                )
                self._inflight.clear()

    def _initial_conversations_to_start(self) -> int:
        if not self._base_convs or not self._has_trajectory_budget():
            return 0
        trajectory_budget = self._trajectory_budget()
        if self._target_concurrency is not None and self._target_concurrency > 0:
            n_to_start = self._target_concurrency
        else:
            n_to_start = len(self._base_convs)
        return min(n_to_start, trajectory_budget)

    def _trajectory_budget(self) -> int:
        if self._num_trajectories_to_issue is not None:
            return self._num_trajectories_to_issue
        return len(self._base_convs)

    def _has_trajectory_budget(self) -> bool:
        return self._started_trajectory_count < self._trajectory_budget()

    def _has_more_conversation_instances(self) -> bool:
        return bool(self._base_convs and self._has_trajectory_budget())

    def _make_conversation_order(self) -> SampleOrder | None:
        """Conversation-index iterator; shuffle when a dataloader RNG is set.

        Only permutation orders are valid here. `_next_conversation_instance`
        derives `repeat_id` as `started_count // n_convs + 1`, which assumes the
        order yields each conversation index exactly once per block of `n_convs`
        draws. `WithoutReplacementSampleOrder` and `SequentialSampleOrder` both
        satisfy this. Do NOT swap in `WithReplacementSampleOrder` (or any order
        that can repeat an index within a block) without first reworking
        `repeat_id`: a conversation recurring within a block collides on
        `(source_id, repeat_id)`, which duplicates the anti-cache salt (server
        prefix-cache hits corrupt throughput) and the `logical_id` key in
        `_active_iters` (conversation tracking overwrites).
        """
        n_convs = len(self._base_convs)
        if n_convs == 0:
            return None
        if self._rng_sample_index is not None:
            return WithoutReplacementSampleOrder(
                n_samples_in_dataset=n_convs,
                rng=self._rng_sample_index,
            )
        return SequentialSampleOrder(n_samples_in_dataset=n_convs)

    def _next_conversation_instance(self) -> ConversationInstance | None:
        if not self._has_more_conversation_instances():
            return None

        assert self._conversation_order is not None
        source_index = next(self._conversation_order)
        source_id, turns = self._base_convs[source_index]
        # Unique (source_id, repeat_id) relies on _conversation_order being a
        # permutation every n_convs draws (see _make_conversation_order).
        instance_id = self._started_trajectory_count // len(self._base_convs) + 1
        logical_id = (
            source_id if instance_id == 1 else f"{source_id}__repeat_{instance_id}"
        )
        self._started_trajectory_count += 1
        return logical_id, source_id, turns, instance_id

    def _has_work_remaining(self) -> bool:
        if self._stopping:
            return bool(self._inflight or self._delay_handles)
        return bool(
            self._active_iters
            or self._inflight
            or self._delay_handles
            or self._has_more_conversation_instances()
        )

    def _start_conversation(self) -> None:
        """Pop the next conversation from the pending queue and issue its first turn."""
        if self._stopping:
            return
        instance = self._next_conversation_instance()
        if instance is None:
            self._fill_slot()
            return
        logical_id, source_id, turns, repeat_id = instance
        self._create_conversation_state(logical_id, turns)
        self._active_iters[logical_id] = (source_id, turns, 0, repeat_id)
        self._issue_next_turn(logical_id)

    def _create_conversation_state(
        self,
        logical_id: str,
        turns: ConversationTurns,
    ) -> None:
        self._conv_manager.get_or_create(
            logical_id,
            expected_client_turns=len(turns),
        )

    def _issue_next_turn(self, conv_id: str) -> None:
        """Schedule the next turn for conv_id, applying inter-turn delay if set."""
        if self._stopping:
            return
        state = self._active_iters.get(conv_id)
        if state is None:
            return

        source_id, turns, cursor, repeat_id = state
        if cursor >= len(turns):
            self._finish_conversation(conv_id)
            return

        idx, turn = turns[cursor]

        delay = 0.0
        if (
            self._agentic_inference_config is not None
            and self._agentic_inference_config.inject_tool_delay
        ):
            delay_map = self._dataset_metadata.delay_seconds_by_key
            delay = float(delay_map.get((source_id, turn), 0.0))

        if delay > 0.0:
            assert self._loop is not None
            handle = self._loop.call_later(
                delay, self._issue_turn_now_safely, conv_id, idx, turn
            )
            self._delay_handles[conv_id] = handle
        else:
            self._issue_turn_now(conv_id, idx, turn)

    def _issue_turn_now_safely(self, conv_id: str, idx: int, turn: int) -> None:
        """Issue a delayed turn and surface callback failures to execute()."""
        try:
            self._issue_turn_now(conv_id, idx, turn)
        except Exception as exc:
            logger.exception("Error issuing delayed turn for %s", conv_id)
            self._error = exc
            if self._all_done is not None:
                self._all_done.set()

    def _issue_turn_now(self, conv_id: str, idx: int, turn: int) -> None:
        """Issue a single turn to the phase issuer."""
        self._delay_handles.pop(conv_id, None)
        if self._stopping:
            return

        active_iter = self._active_iters.get(conv_id)
        if active_iter is None:
            return
        source_id, turns, cursor, repeat_id = active_iter
        if cursor >= len(turns):
            return
        expected_idx, expected_turn = turns[cursor]
        if expected_idx != idx or expected_turn != turn:
            logger.debug(
                "dropping stale delayed turn for conv=%s idx=%s turn=%s",
                conv_id,
                idx,
                turn,
            )
            return

        data_override = self._build_data_override(
            source_id=source_id,
            turn=turn,
            repeat_id=repeat_id,
        )

        assert self._phase_issuer is not None
        query_id = self._phase_issuer.issue(
            idx,
            data_override=data_override,
            conversation_id=conv_id,
            turn=turn,
        )
        if query_id is None:
            # Session stopping due to wall-clock limit, signal, or a generic
            # stop check. Do not synthesize failures for unissued turns.
            self._request_stop_issuing()
            return

        self._active_iters[conv_id] = (source_id, turns, cursor + 1, repeat_id)
        self._inflight[query_id] = conv_id

        assert self._loop is not None
        handle = self._loop.call_later(
            self._turn_timeout_s, self._handle_timeout, query_id, conv_id
        )
        self._timeout_handles[query_id] = handle

    def _build_data_override(
        self,
        source_id: str,
        turn: int,
        repeat_id: int,
    ) -> dict[str, Any] | None:
        if not self._enable_salt:
            return None

        messages = self._dataset_metadata.pre_built_messages_by_key.get(
            (source_id, turn)
        )
        if not messages:
            raise InputValidationError(
                "agentic_inference.enable_salt requires pre-built messages for every "
                f"client turn; conversation {source_id!r} turn {turn} has none"
            )

        salted_messages = self._messages_with_trajectory_salt(
            messages,
            repeat_id=repeat_id,
            conversation_id=source_id,
        )
        return {
            "messages": salted_messages,
            "input_tokens": None,
            "token_ids": None,
        }

    def _messages_with_trajectory_salt(
        self,
        messages: list[dict],
        repeat_id: int,
        conversation_id: str,
    ) -> list[dict]:
        target = system_salt_target(messages)
        if target is None:
            raise InputValidationError(
                "agentic_inference.enable_salt requires a system prompt with text "
                f"for every conversation; conversation {conversation_id!r} has no "
                "system prompt"
            )
        repeat_salt = hashlib.blake2b(
            str(repeat_id).encode("utf-8"), digest_size=2
        ).hexdigest()
        conv_salt = hashlib.blake2b(
            conversation_id.encode("utf-8"), digest_size=2
        ).hexdigest()
        prefix, suffix = f"[salt: {repeat_salt}]\n\n", f"\n\n[salt: {conv_salt}]"
        index, part_index = target
        salted_messages = [dict(message) for message in messages]
        message = salted_messages[index]
        if part_index is None:
            message["content"] = prefix + message["content"] + suffix
        else:
            parts = list(message["content"])
            part = dict(parts[part_index])
            part["text"] = prefix + part["text"] + suffix
            parts[part_index] = part
            message["content"] = parts
        return salted_messages

    def _validate_salt_system_prompts(self) -> None:
        """Fail before issuing if salting cannot be applied to every turn."""
        if not self._enable_salt:
            return
        for source_id, turns in self._base_convs:
            for _idx, turn in turns:
                messages = self._dataset_metadata.pre_built_messages_by_key.get(
                    (source_id, turn)
                )
                if not messages or system_salt_target(messages) is None:
                    raise InputValidationError(
                        "agentic_inference.enable_salt requires a system prompt with "
                        f"text for every conversation; conversation {source_id!r} "
                        f"turn {turn} has no system prompt with text"
                    )

    def _fill_slot(self) -> None:
        """Start a new conversation from the pending queue, or signal all done."""
        # Errors here must not leave _all_done unset — that would hang execute().
        try:
            if self._stopping:
                self._signal_done_if_no_inflight()
                return
            if self._has_more_conversation_instances():
                self._start_conversation()
            elif not self._has_work_remaining():
                assert self._all_done is not None
                self._all_done.set()
        except Exception as exc:
            logger.exception("Error filling slot")
            self._error = exc
            if self._all_done is not None:
                self._all_done.set()

    def _finish_conversation(self, conv_id: str) -> None:
        """Mark one trajectory done and optionally stop tracking/issuing."""
        self._active_iters.pop(conv_id, None)
        if not self._has_more_conversation_instances():
            self._stop_performance_tracking_once()
            if self._stop_issuing_on_first_user_complete:
                self._request_stop_issuing()
                return
        self._fill_slot()

    def _stop_performance_tracking_once(self) -> None:
        if self._performance_tracking_stopped:
            return
        self._performance_tracking_stopped = True
        if self._phase_issuer is None:
            return
        self._phase_issuer.stop_performance_tracking()

    def _request_stop_issuing(self) -> None:
        """Stop issuing future turns and wait only for already in-flight work."""
        if self._stopping:
            self._signal_done_if_no_inflight()
            return
        self._stopping = True
        for handle in self._delay_handles.values():
            handle.cancel()
        self._delay_handles.clear()
        self._active_iters.clear()
        self._signal_done_if_no_inflight()

    def _signal_done_if_no_inflight(self) -> None:
        if not self._inflight and self._all_done is not None:
            self._all_done.set()

    def _handle_timeout(self, query_id: str, conv_id: str) -> None:
        """Called by the event loop when a turn response does not arrive in time."""
        if self._inflight.pop(query_id, None) is None:
            return
        self._timeout_handles.pop(query_id, None)

        conv_id_str: str = ""
        turn_num: int | None = None
        if (
            self._phase_issuer is not None
            and hasattr(self._phase_issuer, "uuid_to_index")
            and query_id in self._phase_issuer.uuid_to_index  # type: ignore[attr-defined]
        ):
            self._phase_issuer.mark_inflight_complete()
            if hasattr(self._phase_issuer, "completed_uuids"):
                self._phase_issuer.completed_uuids.add(query_id)  # type: ignore[attr-defined]
            if hasattr(self._phase_issuer, "uuid_to_conv_info"):
                conv_id_str, turn_num = self._phase_issuer.uuid_to_conv_info.pop(  # type: ignore[attr-defined]
                    query_id, ("", None)
                )

        logger.warning(
            "Turn timed out for conversation %s (query=%s)", conv_id, query_id
        )

        self._conv_manager.mark_turn_failed(conv_id)

        self._publish_synthetic_failure(
            query_id,
            conv_id_str,
            turn_num,
            error_type="TurnTimeout",
            error_message=f"turn timeout after {self._turn_timeout_s}s",
        )

        dropped = self._abort_remaining_turns(
            conv_id, reason=f"prior turn timed out (query={query_id})"
        )
        if dropped:
            logger.warning(
                "turn timeout on conv=%s dropped %d remaining client turn(s)",
                conv_id,
                dropped,
            )

        self._finish_conversation(conv_id)

    def _publish_synthetic_failure(
        self,
        query_id: str,
        conv_id: str,
        turn: int | None,
        error_type: str,
        error_message: str,
    ) -> None:
        synthetic_result = QueryResult(
            id=query_id,
            error=ErrorData(error_type=error_type, error_message=error_message),
        )
        if self._session_publisher is not None:
            try:
                self._session_publisher.publish(
                    EventRecord(
                        event_type=ErrorEventType.GENERIC,
                        timestamp_ns=time.monotonic_ns(),
                        sample_uuid=query_id,
                        data=synthetic_result.error,
                        conversation_id=conv_id,
                        turn=turn,
                    )
                )
                self._session_publisher.publish(
                    EventRecord(
                        event_type=SampleEventType.COMPLETE,
                        timestamp_ns=time.monotonic_ns(),
                        sample_uuid=query_id,
                        data=None,
                        conversation_id=conv_id,
                        turn=turn,
                    )
                )
            except Exception:
                logger.exception(
                    "Failed to publish synthetic-failure EventRecords (query=%s)",
                    query_id,
                )
        if self._session_on_sample_complete is not None:
            try:
                self._session_on_sample_complete(synthetic_result)
            except Exception:
                logger.exception(
                    "on_sample_complete callback raised for synthetic failure (query=%s)",
                    query_id,
                )

    def _abort_remaining_turns(self, conv_id: str, reason: str) -> int:
        delay_handle = self._delay_handles.pop(conv_id, None)
        if delay_handle is not None:
            delay_handle.cancel()
        state = self._active_iters.pop(conv_id, None)
        if state is None:
            return 0
        _source_id, turns, cursor, _repeat_id = state
        assert self._phase_issuer is not None
        dropped = 0
        for idx, turn in turns[cursor:]:
            self._conv_manager.mark_turn_failed(conv_id)
            skipped_id = self._phase_issuer.register_skipped(
                idx, conversation_id=conv_id, turn=turn
            )
            if skipped_id is None:
                break
            self._publish_synthetic_failure(
                skipped_id,
                conv_id,
                turn,
                error_type="TurnAbortedByPriorFailure",
                error_message=reason,
            )
            dropped += 1
        return dropped

    def on_query_complete(self, query_id: str) -> None:
        """No-op. Required by LoadStrategy protocol; called by BenchmarkSession."""
        pass

    def on_sample_complete(self, result: QueryResult) -> None:
        """Route completed QueryResult to ConversationManager and issue next turn.

        Called synchronously from BenchmarkSession._handle_response(). Issues the
        next turn immediately (zero event-loop delay) or starts a new conversation
        when this one finishes all turns.

        Args:
            result: Completed QueryResult from the endpoint.
        """
        conv_id = self._inflight.pop(result.id, None)
        if conv_id is None:
            logger.debug(
                "dropping late response result=%s (no matching in-flight entry)",
                result.id,
            )
            return

        handle = self._timeout_handles.pop(result.id, None)
        if handle is not None:
            handle.cancel()

        try:
            if result.error is not None:
                self._conv_manager.mark_turn_failed(conv_id)
            else:
                self._conv_manager.mark_turn_complete(conv_id)
        except KeyError:
            self._active_iters.pop(conv_id, None)
            self._fill_slot()
            logger.exception(
                "on_sample_complete routing miss for conv=%s result=%s",
                conv_id,
                result.id,
            )
            return

        # If this turn failed, abandon the rest of the conversation: later
        # client turns depend on the failed prior response, matching timeout
        # handling.
        if result.error is not None:
            err_type = (
                result.error.error_type if result.error is not None else "unknown"
            )
            dropped = self._abort_remaining_turns(
                conv_id, reason=f"prior turn errored: {err_type}"
            )
            if dropped:
                logger.warning(
                    "turn error on conv=%s dropped %d remaining client turn(s)",
                    conv_id,
                    dropped,
                )
            self._finish_conversation(conv_id)
            return

        if self._stopping:
            self._signal_done_if_no_inflight()
            return

        try:
            self._issue_next_turn(conv_id)
        except Exception as exc:
            logger.exception("Error issuing next turn for %s", conv_id)
            self._error = exc
            if self._all_done is not None:
                self._all_done.set()
