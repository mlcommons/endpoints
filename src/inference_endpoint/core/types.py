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

"""
Core type definitions for the MLPerf Inference Endpoint Benchmarking System.

This module defines the basic data structures used throughout the system.
"""

import logging
import reprlib
import time
import uuid
from enum import Enum
from typing import Any, Final, cast

import msgspec

logger = logging.getLogger(__name__)


class APIType(str, Enum):
    """Supported inference API protocols.

    Each variant maps to a request adapter, SSE accumulator, and default route.
    Used by HTTPClientConfig to select the correct HTTP request/response handling.
    """

    OPENAI = "openai"
    OPENAI_COMPLETIONS = "openai_completions"
    OPENAI_TRANSCRIPTIONS = "openai_transcriptions"
    SGLANG = "sglang"
    VIDEOGEN = "videogen"

    def default_route(self) -> str:
        """Return the default relative URL path for this API type."""
        match self:
            case APIType.OPENAI:
                return "v1/chat/completions"
            case APIType.OPENAI_COMPLETIONS:
                return "v1/completions"
            case APIType.OPENAI_TRANSCRIPTIONS:
                return "v1/audio/transcriptions"
            case APIType.SGLANG:
                return "generate"
            case APIType.VIDEOGEN:
                return "v1/videos/generations"
            case _:
                raise ValueError(f"Invalid API type: {self}")

    @property
    def supports_streaming(self) -> bool:
        """Whether this API has an SSE mode at all.

        False means streaming is a property of the protocol rather than a user
        choice: its adapter's ``decode_sse_message`` raises, and its registered
        accumulator is a stub. Config validation resolves AUTO to OFF and
        rejects an explicit ON rather than letting the run fail per request.
        """
        return self not in _NON_STREAMING_API_TYPES

    @property
    def has_text_prompt(self) -> bool:
        """Whether a request body carries a text prompt from the dataset row.

        False means anything keyed on prompt text is meaningless here: there is
        no input sequence length to tokenize and no prompt to salt. Distinct
        from :attr:`supports_streaming` — videogen is non-streaming but is
        text-to-video, so it keeps both.
        """
        return self not in _NO_TEXT_PROMPT_API_TYPES

    @property
    def reports_usage(self) -> bool:
        """Whether responses can carry a server-reported token ``usage`` block.

        False means the server basis has nothing to read, so every sample would
        be counted as missing usage and the run would report incomplete. The
        configured basis is resolved to CLIENT instead
        (``effective_token_count_source``).
        """
        return self not in _NO_USAGE_API_TYPES


_NON_STREAMING_API_TYPES = frozenset({APIType.OPENAI_TRANSCRIPTIONS, APIType.VIDEOGEN})

#: Audio in, transcript out — no prompt column exists to measure or salt.
_NO_TEXT_PROMPT_API_TYPES = frozenset({APIType.OPENAI_TRANSCRIPTIONS})

#: Neither route defines a `usage` block: videogen returns a video path, and
#: /v1/audio/transcriptions returns only the transcript text.
_NO_USAGE_API_TYPES = frozenset({APIType.OPENAI_TRANSCRIPTIONS, APIType.VIDEOGEN})


class TokenCountSource(str, Enum):
    """The basis a token count is measured on.

    - SERVER: the endpoint's per-request ``usage``
    - CLIENT: the local tokenizer

    A run has one primary basis, whose series and report keys keep their base
    name; ``other`` names the sibling basis, whose keys are suffixed (see
    ``basis_key``).
    """

    SERVER = "server"
    CLIENT = "client"

    @property
    def other(self) -> "TokenCountSource":
        """The opposite basis."""
        if self is TokenCountSource.SERVER:
            return TokenCountSource.CLIENT
        return TokenCountSource.SERVER


def basis_key(base: str, basis: TokenCountSource, *, primary: TokenCountSource) -> str:
    """Name ``base`` on ``basis``: unchanged on the primary basis, else suffixed.

    Setup, registration and report time only; never call this per sample.
    """
    return base if basis is primary else f"{base}_{basis.value}"


# Bounds of the HDR histogram behind every token-count series. A count above
# ``TOKEN_HDR_HIGH`` cannot be recorded, so it is also the largest well-formed
# count (see ``well_formed_count``).
TOKEN_HDR_LOW: Final[int] = 1
TOKEN_HDR_HIGH: Final[int] = 10_000_000  # 10M tokens


class QueryStatus(Enum):
    """Status of a query in its lifecycle.

    Query state transitions typically follow:
    PENDING -> RUNNING -> COMPLETED (or FAILED)

    Attributes:
        PENDING: Query created but not yet sent to endpoint.
        RUNNING: Query sent to endpoint, awaiting response.
        COMPLETED: Query finished successfully with response.
        FAILED: Query failed due to error (timeout, server error, etc.).
        CANCELLED: Query was cancelled before completion.
    """

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


OUTPUT_ELEM_TYPE = str | tuple[str, ...]
"""Type for a single output or reasoning value: string (non-streaming) or tuple of strings (streaming)."""

TOOL_CALL_TYPE = dict[str, Any]
TOOL_CALLS_TYPE = tuple[TOOL_CALL_TYPE, ...]
_TOOL_CALL_CHUNKS_TYPE = tuple[TOOL_CALLS_TYPE, ...]
_TOOL_CALL_ELEM_TYPE = tuple[Any, ...]


def merge_tool_calls(tool_calls: _TOOL_CALL_ELEM_TYPE | None) -> TOOL_CALLS_TYPE | None:
    if not tool_calls:
        return None
    if not isinstance(tool_calls[0], list | tuple):
        return cast(TOOL_CALLS_TYPE, tool_calls)

    tool_call_chunks = cast(_TOOL_CALL_CHUNKS_TYPE, tool_calls)
    merged: dict[int, TOOL_CALL_TYPE] = {}
    for chunk in tool_call_chunks:
        for partial in chunk:
            idx = partial.get("index", 0)
            tool_call = merged.setdefault(
                idx, {"type": "function", "function": {"arguments": ""}}
            )
            if partial.get("id"):
                tool_call["id"] = partial["id"]
            if partial.get("type"):
                tool_call["type"] = partial["type"]
            fn = partial.get("function") or {}
            if fn.get("name"):
                tool_call["function"]["name"] = fn["name"]
            if fn.get("arguments"):
                tool_call["function"]["arguments"] += fn["arguments"]
    return tuple(merged[i] for i in sorted(merged))


class TextModelOutput(
    msgspec.Struct,
    tag=True,
    kw_only=True,
    frozen=True,
    omit_defaults=True,
    array_like=True,
    gc=False,
):  # type: ignore[call-arg]
    """Structured output from a text model.

    Supports main output, optional reasoning (e.g. chain-of-thought), and tool calls.
    Text fields are strings for non-streaming responses or tuples for streaming.
    Entry zero in every streamed field belongs to the same first meaningful delta.
    Fields that start later use an empty first entry ("" for text, () for tools).
    Remaining entries hold the tail; text entries may be aggregated. Tool calls
    are a flat tuple for non-streaming or a tuple of delta batches for streaming.
    A str output beside streamed reasoning is the joined-content layout of
    existing event logs; all of that output follows the first delta.

    AT-RISK (gc=False): Has mutable container field `tool_calls`. Any change that
    mutates `tool_calls` after construction or stores cyclic references in it
    must be audited; if so, remove gc=False.

    Attributes:
        output: Main model output. Defaults to empty string.
        reasoning: Optional reasoning trace. Defaults to None.
        tool_calls: Optional structured tool calls. Defaults to None.
                    Placed after reasoning so wire-format with array_like=True is
                    backward compatible (missing trailing elements decode as default).
    """

    output: OUTPUT_ELEM_TYPE = ""
    reasoning: OUTPUT_ELEM_TYPE | None = None
    tool_calls: _TOOL_CALL_ELEM_TYPE | None = None

    def __post_init__(self):
        """Convert list to tuple for output, reasoning, and tool_calls to preserve immutability."""
        if isinstance(self.output, list):
            msgspec.structs.force_setattr(self, "output", tuple(self.output))
        if self.reasoning is not None and isinstance(self.reasoning, list):
            msgspec.structs.force_setattr(self, "reasoning", tuple(self.reasoning))
        if self.tool_calls is not None and isinstance(self.tool_calls, list):
            msgspec.structs.force_setattr(self, "tool_calls", tuple(self.tool_calls))

    def __str__(self) -> str:
        """Return the full output as a single string (joins tuple chunks if streaming)."""
        parts = []
        if self.reasoning:
            if isinstance(self.reasoning, str):
                parts.append(self.reasoning)
            elif isinstance(self.reasoning, tuple):
                parts.extend(self.reasoning)

        if self.output:
            if isinstance(self.output, str):
                parts.append(self.output)
            elif isinstance(self.output, tuple):
                parts.extend(self.output)

        tool_calls = merge_tool_calls(self.tool_calls)
        if tool_calls:
            parts.append(msgspec.json.encode(list(tool_calls)).decode())

        # NOTE: Not sure how output is formatted - there *might* need to be a space or separator between
        # reasoning and output depending on the accumulator / API.
        return "".join(parts)

    def text_after_first_chunk(self) -> str:
        """Return the full output text excluding the first chunk.

        For TPOT calculation: token_count(text_after_first_chunk) gives the
        number of tokens generated after the first chunk, which is the TPOT
        denominator.

        For non-streaming (str fields), there is no "first chunk" concept so
        this returns an empty string.

        All streamed fields exclude entry zero, including tool-call batches.
        """
        content, reasoning, tool_calls = self.as_message_parts_after_first_chunk()
        text = (reasoning or "") + content
        if tool_calls:
            text += msgspec.json.encode(list(tool_calls)).decode()
        return text

    def as_message_parts(
        self,
    ) -> tuple[str, str | None, TOOL_CALLS_TYPE | None]:
        """Return (content, reasoning, tool_calls) for chat-template tokenization."""
        if isinstance(self.output, str):
            content = self.output
        else:
            content = "".join(self.output)

        reasoning_str: str | None = None
        if self.reasoning:
            if isinstance(self.reasoning, str):
                reasoning_str = self.reasoning
            else:
                reasoning_str = "".join(self.reasoning)

        return content, reasoning_str, merge_tool_calls(self.tool_calls)

    def as_message_parts_after_first_chunk(
        self,
    ) -> tuple[str, str | None, TOOL_CALLS_TYPE | None]:
        """Drop the aligned first entry in each streamed field for TPOT."""
        if isinstance(self.output, tuple):
            content = "".join(self.output[1:])
        elif isinstance(self.reasoning, tuple) and self.reasoning:
            # Joined-content layout of existing event logs (see class docstring).
            content = self.output
        else:
            content = ""
        reasoning = (
            "".join(self.reasoning[1:]) or None
            if isinstance(self.reasoning, tuple)
            else None
        )
        tool_calls = None
        if self.tool_calls and isinstance(self.tool_calls[0], list | tuple):
            tool_calls = merge_tool_calls(self.tool_calls[1:])
        return content, reasoning, tool_calls


OUTPUT_TYPE = TextModelOutput


class PromptData(
    msgspec.Struct,
    tag=True,
    kw_only=True,
    frozen=True,
    omit_defaults=True,
    array_like=True,
    gc=False,
):  # type: ignore[call-arg]
    """Prompt input data attached to ISSUED events for ISL computation.

    AT-RISK (gc=False): Has mutable container fields ``messages``, ``tools``,
    and ``chat_template_kwargs``. Any change that introduces cyclic references
    must be audited; if cycles become possible, remove ``gc=False``.

    Exactly one of ``text``, ``token_ids``, or ``messages`` should be set:
    - ``text``: raw prompt string (OpenAI path) — requires tokenization for ISL.
    - ``token_ids``: pre-tokenized token ID list (SGLang/Harmonize path) — ISL is len().
    - ``messages``: structured chat history rendered with the model's template.

    Attributes:
        text: Raw prompt string. Set when the adapter sends text prompts.
        token_ids: Pre-computed token IDs. Set when the adapter pre-tokenizes (e.g. SGLang).
        messages: Structured messages sent to a chat-completions endpoint.
        tools: Tool declarations accompanying ``messages``.
        chat_template_kwargs: Model-specific arguments used to render ``messages``.
        chat_template: Per-request template used to render ``messages``.
        tool_choice: Tool-selection mode passed to the chat template.
    """

    text: str | None = None
    token_ids: tuple[int, ...] | None = None
    messages: tuple[dict[str, Any], ...] | None = None
    tools: tuple[dict[str, Any], ...] | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    chat_template: str | None = None
    tool_choice: str | dict[str, Any] | None = None


class ErrorData(
    msgspec.Struct,
    tag=True,
    kw_only=True,
    frozen=True,
    omit_defaults=True,
    array_like=True,
    gc=False,
):  # type: ignore[call-arg]
    """Structured error information.

    Attributes:
        error_type: Name of error. If possible, should be a qualified error type (e.g. "msgspec.DecodeError")..
        error_message: Optional human-readable message. Defaults to empty string.
    """

    error_type: str
    error_message: str = ""

    def __str__(self) -> str:
        """Human-readable string: 'type: message' if message present, else 'type'."""
        return (
            f"{self.error_type}: {self.error_message}"
            if self.error_message
            else self.error_type
        )


class PhaseType(str, Enum):
    """Phase types control tracking and reporting behavior.

    This lives in core because ``PhaseData`` carries it over the metrics wire.
    The metrics aggregator and standalone detector need it, and importing it
    from the load generator would pull that import graph into the metrics
    subprocess.
    """

    PERFORMANCE = "performance"
    ACCURACY = "accuracy"
    WARMUP = "warmup"


class PhaseData(
    msgspec.Struct,
    tag=True,
    kw_only=True,
    frozen=True,
    omit_defaults=True,
    array_like=True,
    gc=False,
):  # type: ignore[call-arg]
    """Data carried by a ``PHASE_START`` event.

    All fields are scalar, so ``gc=False`` is safe.

    ``num_turns`` has the same meaning for single-turn and agentic workloads:
    turns issued in one pass over the dataset. A turn is a sample. Single-turn
    workloads report the sample count for a pass. Agentic workloads report every
    turn across every conversation. ``num_trajectories`` carries the conversation
    count, so mean turns per trajectory is derivable.

    Attributes:
        phase_type: Which phase this is.
        drain_after: Whether in-flight requests are drained before the next phase.
        num_turns: Turns (samples) issued in one pass over the dataset.
        num_trajectories: Conversations, for agentic workloads; 0 otherwise.
    """

    phase_type: PhaseType
    drain_after: bool
    num_turns: int
    num_trajectories: int = 0


class Query(
    msgspec.Struct,
    frozen=True,
    kw_only=True,
    array_like=True,
    omit_defaults=True,
    gc=False,
):  # type: ignore[call-arg]
    """Represents a single inference query to be sent to an endpoint.

    A Query encapsulates all information needed to make an HTTP request to
    an inference endpoint, including the request payload and any custom headers.

    This is the primary unit of work in the benchmarking system. Each Query
    is tracked through its complete lifecycle from creation to completion.

    Attributes:
        id: Unique identifier for this query (auto-generated UUID).
        data: Request payload as a dictionary (typically contains prompt, model, etc.).
        headers: HTTP headers to include in the request (e.g., authorization).
        created_at: Timestamp when query was created (seconds since epoch).

    Example:
        >>> query = Query(
        ...     data={"prompt": "Hello", "model": "Qwen/Qwen3-8B", "max_tokens": 100},
        ...     headers={"Authorization": "Bearer token123"},
        ... )

    Note:
        gc=False: Safe because data/headers are simple key-value pairs without cycles.
        Do NOT store self-referential or cyclic structures in data/headers fields.

        array_like=True: Encodes as array instead of object (e.g., ["id", {...}, 0.0]
        instead of {"id": ..., "data": ..., ...}). Provides ~6-50% size reduction and
        ~6-29% ser/des speedup for ZMQ transport depending on payload size.

        omit_defaults=True: Has no effect together with array_like=True, which always
        encodes every field; kept for intent only.
    """

    id: str = msgspec.field(default_factory=lambda: str(uuid.uuid4()))
    data: dict[str, Any] = msgspec.field(default_factory=dict)
    headers: dict[str, str] = msgspec.field(default_factory=dict)
    created_at: float = msgspec.field(default_factory=time.time)


# gc=False: audit 2026-03: metadata dict is only ever read, never mutated after construction.
class QueryResult(
    msgspec.Struct,
    tag="query_result",
    kw_only=True,
    frozen=True,
    array_like=True,
    omit_defaults=True,
    gc=False,
):  # type: ignore[call-arg]
    """Result of a completed inference query.

    AT-RISK (gc=False): Has mutable container field `metadata`. Any change that
    mutates `metadata` after construction or stores this struct in a container
    referenced by this struct must be audited; if so, remove gc=False.

    Represents the outcome of processing a Query, including the response text,
    metadata, and any error information. The completed_at timestamp is
    automatically set to ensure accurate timing measurements.

    This struct is frozen (immutable) to prevent accidental modification of
    benchmark results, which is critical for reproducibility and fairness.

    Attributes:
        id: Query identifier (matches the originating Query.id).
        response_output: Generated response from the endpoint (None if error).
                         Prefer TextModelOutput; str is supported but will be deprecated.
        metadata: Additional response metadata (token counts, model info, etc.).
        error: Structured error if query failed (None if successful).
        completed_at: High-resolution timestamp (nanoseconds, monotonic clock).
                      Auto-set in __post_init__ to prevent tampering.

    Note:
        The completed_at field is intentionally set internally to prevent
        benchmark result manipulation. Users must not override this timestamp.

        gc=False: Safe because metadata contains only scalar key-value pairs.
        Do NOT store cyclic references in metadata or response_output fields.

        omit_defaults=True: Has no effect together with array_like=True, which always
        encodes every field; kept for intent only. Do NOT add fields: carry extra
        per-response data (e.g. server token counts) in metadata.

        array_like=True: Encodes as array instead of object (e.g. ["id", "chunk", false, {}]
        instead of {"id": ..., "response_chunk": ..., ...}). Reduces payload size.
    """

    id: str = ""
    response_output: OUTPUT_TYPE | None = None
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)
    error: ErrorData | None = None
    completed_at: int | msgspec.UnsetType = msgspec.UNSET

    def __post_init__(self):
        """Set completion timestamp automatically.

        This method is called during struct initialization and forcibly sets
        the completed_at timestamp using the monotonic clock. This ensures
        timing measurements cannot be manipulated by callers.

        Note:
            Uses msgspec.structs.force_setattr to bypass frozen=True protection.
        """
        # Disallow user setting completed_at time to prevent cheating.
        # Timestamp must be generated internally
        # Note that this will also be regenerated during encode+decode. This is
        # intentional, since timestamps in child and parent processes may be different
        # due to how monotonic_ns works.
        msgspec.structs.force_setattr(self, "completed_at", time.monotonic_ns())

    def get_response_output_string(self) -> str:
        """Get the response output as a string."""
        if isinstance(self.response_output, TextModelOutput):
            return str(self.response_output)
        elif isinstance(self.response_output, str):
            return self.response_output
        else:
            return "<EMPTY>"


# ``QueryResult.metadata`` keys carrying the server's per-request token usage.
PROMPT_TOKENS_KEY: Final = "prompt_tokens"
COMPLETION_TOKENS_KEY: Final = "completion_tokens"


def well_formed_count(value: object) -> int | None:
    """Return ``value`` if it is a usable token count, else ``None``.

    Only an exact ``int`` in ``[0, TOKEN_HDR_HIGH]`` qualifies: ``bool`` (an
    ``int`` subclass), floats, strings, negatives and out-of-range counts do not.
    """
    # Exact type check: ``isinstance`` would accept ``bool``.
    if type(value) is int and 0 <= value <= TOKEN_HDR_HIGH:  # noqa: E721
        return value
    return None


# A malformed ``usage`` comes from the endpoint, so it recurs on every response:
# warn on the first one only, once per process (each HTTP worker is its own
# process), never per frame.
_malformed_usage_warned = False


def _warn_malformed_usage(what: str, value: object) -> None:
    global _malformed_usage_warned
    if _malformed_usage_warned:
        return
    _malformed_usage_warned = True
    logger.warning(
        "Ignoring malformed server usage %s: %s (type '%s'); token counts must be "
        "ints in [0, %d]. Further malformed usage values are not logged.",
        what,
        reprlib.repr(value),
        type(value).__name__,
        TOKEN_HDR_HIGH,
    )


def server_usage_count(value: object, key: str) -> int | None:
    """``well_formed_count`` for a count the server reported under ``key``.

    A non-null value that is not well formed triggers the once-per-process
    malformed-usage warning; null (absent) does not.
    """
    count = well_formed_count(value)
    if count is None and value is not None:
        _warn_malformed_usage(f"'{key}'", value)
    return count


def server_usage_counts(usage: object) -> tuple[int | None, int | None]:
    """Read ``(prompt_tokens, completion_tokens)`` from a JSON ``usage`` object.

    Each count goes through ``server_usage_count``. A non-null ``usage`` that is
    not a ``dict`` yields ``(None, None)`` and triggers the once-per-process
    malformed-usage warning.
    """
    if usage is None:
        return None, None
    if not isinstance(usage, dict):
        _warn_malformed_usage("object", usage)
        return None, None
    return (
        server_usage_count(usage.get(PROMPT_TOKENS_KEY), PROMPT_TOKENS_KEY),
        server_usage_count(usage.get(COMPLETION_TOKENS_KEY), COMPLETION_TOKENS_KEY),
    )


def put_server_usage(
    metadata: dict[str, Any],
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> None:
    """Write each non-``None`` count into ``metadata`` under its usage key."""
    if prompt_tokens is not None:
        metadata[PROMPT_TOKENS_KEY] = prompt_tokens
    if completion_tokens is not None:
        metadata[COMPLETION_TOKENS_KEY] = completion_tokens


class StreamChunk(
    msgspec.Struct,
    tag="stream_chunk",
    frozen=True,
    kw_only=True,
    array_like=True,
    omit_defaults=True,
    gc=False,
):  # type: ignore[call-arg]
    """A single chunk from a streaming inference response.

    Streaming responses are sent incrementally as the model generates text.
    Each StreamChunk represents one piece of the generation, enabling real-time
    display and accurate Time-To-First-Token (TTFT) measurements.

    Multiple StreamChunks with the same id collectively form the complete response.
    The final QueryResult (sent by the worker after all chunks) signals completion.

    Attributes:
        id: Query identifier (matches the originating Query.id).
        response_chunk: Partial response text for this chunk (delta, not cumulative).
        metadata: Additional metadata for this chunk (timing, token info, etc.).

    Note:
        gc=False: Safe because metadata contains only scalar key-value pairs.
        Do NOT store cyclic references in metadata field.

        omit_defaults=True: Has no effect together with array_like=True, which always
        encodes every field; kept for intent only. Do NOT add fields: carry extra
        data in metadata.

        array_like=True: Encodes as array instead of object (e.g. ["id", "chunk", {}]
        instead of {"id": ..., "response_chunk": ..., ...}). Reduces payload size.
    """

    id: str = ""
    response_chunk: str = ""
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)


# Type aliases for clarity
QueryId = str
DatasetId = str
EndpointId = str
