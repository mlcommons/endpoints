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
msgspec types for OpenAI API serialization/deserialization.
"""

import builtins
import numbers
from typing import Any

import msgspec

# ============================================================================
# Multimodal content (OpenAI vision format)
# ============================================================================

# prompt/system content: str for text, list[dict] for multimodal
# e.g. [{"type": "text", "text": "..."}, {"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}]
ChatMessageContent = str | list[dict[str, Any]]

# ============================================================================
# SSE (Server-Sent Events) Types for OpenAI streaming format
# ============================================================================


# NOTE(vir): msgspec usage
# omit_defaults=True: Fields with static defaults are omitted if value equals default (ie those not using default_factory)
# gc=False: audit 2026-05: all container fields are populated at construction and never mutated.
# frozen=True: Makes structs immutable and hashable, also enables faster struct decoding
#              (direct attribute access via fixed memory offset vs hash table lookup)


# gc=False: audit 2026-05: tool_calls is set at construction; frozen=True blocks field reassignment.
class SSEDelta(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, gc=False):  # type: ignore[call-arg]
    """SSE delta object containing content.

    AT-RISK (gc=False): Has mutable container field `tool_calls`. Any change that
    mutates `tool_calls` after construction or stores cyclic references in it
    must be audited; if so, remove gc=False.
    """

    role: str | None = None
    content: str | None = None
    reasoning_content: str | None = None  # SGLang / DeepSeek field name
    reasoning: str | None = None  # vLLM field name
    tool_calls: list[dict[str, Any]] | None = None


class SSEChoice(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, gc=False
):  # type: ignore[call-arg]
    """SSE choice object containing delta."""

    delta: SSEDelta | None = None
    finish_reason: str | None = None


# Server ``usage`` fields below are typed ``object``: msgspec decodes any JSON
# value into builtins without raising, so a malformed ``usage`` never fails the
# frame or body it rides in. Counts are validated at capture by
# ``server_usage_counts``. gc=False stays safe: a JSON-decoded builtin cannot
# reference the struct that holds it, so no cycle can form.
class SSEMessage(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, gc=False
):  # type: ignore[call-arg]
    """SSE message structure for OpenAI streaming responses."""

    choices: tuple[SSEChoice, ...] = ()
    usage: object = None  # validated by server_usage_counts


# ============================================================================
# OpenAI Chat Completion Types
# ============================================================================


# gc=False: audit 2026-05: content/tool_calls set at construction; frozen=True blocks field reassignment.
class ChatMessage(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, gc=False
):  # type: ignore[call-arg]
    """Chat message in OpenAI format.

    AT-RISK (gc=False): Has mutable container fields `content` (list[dict] for multimodal)
    and `tool_calls`. Any change that mutates these after construction or stores cyclic
    references in them must be audited; if so, remove gc=False.

    content: str for text-only messages; list[dict] for multimodal (vision);
             None for tool-dispatching assistant messages.
    tool_calls: list of tool call objects for assistant messages that invoke tools.
    tool_call_id: correlates a tool result message to its tool call.
    """

    role: str
    content: ChatMessageContent | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    reasoning_content: str | None = None


# gc=False: single bool field, no containers
class StreamOptions(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, gc=False
):  # type: ignore[call-arg]
    """OpenAI ``stream_options`` request object."""

    include_usage: bool | None = None


# Shared by every request that asks for the final usage frame; the struct is
# frozen, so reusing one instance avoids a per-request allocation.
STREAM_OPTIONS_INCLUDE_USAGE = StreamOptions(include_usage=True)


def requests_multiple_choices(n: object) -> bool:
    """Whether a request's ``n`` asks for more than one choice.

    Server usage then sums the tokens of every choice while only ``choices[0]``
    is measured. ``n`` is whatever the dataset row holds: usually absent, a
    numpy scalar from a parquet or HuggingFace column, a float when the column
    has gaps (NaN compares False), never a bool.
    """
    # Most requests carry no n: skip the ABC isinstance check for them.
    if n is None:
        return False
    # float(): a numpy scalar's own comparison returns np.bool_, not bool.
    return isinstance(n, numbers.Real) and not isinstance(n, bool) and float(n) > 1


# gc=False: audit 2026-05: request containers set at construction; frozen=True blocks field reassignment.
class ChatCompletionRequest(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, gc=False
):  # type: ignore[call-arg]
    """OpenAI chat completion request.

    AT-RISK (gc=False): Has mutable container fields `messages`, `tools`,
    `logit_bias`, and `chat_template_kwargs`. Any change that mutates these
    after construction or stores cyclic references in them must be audited; if
    so, remove gc=False.
    """

    model: str
    messages: list[ChatMessage]
    temperature: float | None = None
    max_completion_tokens: int | None = None
    stream: bool | None = None
    stream_options: StreamOptions | None = None
    seed: int | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    n: int | None = None
    stop: str | list[str] | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    user: str | None = None
    chat_template: str | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None


# gc=False: audit 2026-05: tool_calls set at construction; frozen=True blocks field reassignment.
class ChatCompletionResponseMessage(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, gc=False
):  # type: ignore[call-arg]
    """Response message from OpenAI.

    ``content`` and ``refusal`` are nullable per the OpenAI spec and vLLM
    routinely omits them (e.g. when the model returns no text or no refusal
    block), so they default to ``None`` to allow successful decoding.
    """

    role: str
    content: str | None = None
    refusal: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    reasoning_content: str | None = None  # SGLang / DeepSeek field name
    reasoning: str | None = None  # vLLM field name


class ChatCompletionChoice(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, gc=False
):  # type: ignore[call-arg]
    """A single choice in the completion response.

    ``finish_reason`` may be omitted in non-final SSE chunks; default to
    ``None`` so decoding intermediate frames does not fail.
    """

    index: int
    message: ChatCompletionResponseMessage
    finish_reason: str | None = None


# gc=False: audit 2026-05: choices set at construction; frozen=True blocks field reassignment.
class ChatCompletionResponse(
    msgspec.Struct,
    frozen=True,
    kw_only=True,
    omit_defaults=False,
    gc=False,
):  # type: ignore[call-arg]
    """OpenAI chat completion response.

    Most servers (vLLM, Dynamo, etc.) legitimately omit a number of these
    fields — e.g. ``usage`` is only emitted on the final SSE chunk,
    ``system_fingerprint`` is rarely populated, and ``created``/``model``
    can be missing in some response variants. All of these get safe
    defaults so the decoder accepts whatever the server sends.
    """

    id: str
    object: str = "chat.completion"
    created: int = 0
    model: str = ""
    choices: list[ChatCompletionChoice]
    # builtins.object: the ``object`` field above shadows the builtin here.
    usage: builtins.object = None  # validated by server_usage_counts
    system_fingerprint: str | None = None


# ============================================================================
# OpenAI Text Completion Types (POST /v1/completions)
# Used by OpenAITextCompletionsAdapter for vLLM with pre-tokenized token IDs.
# ============================================================================


class TextCompletionRequest(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, gc=False
):  # type: ignore[call-arg]
    """OpenAI text completion request (/v1/completions)."""

    model: str
    prompt: str | list[int]
    temperature: float | None = None
    max_tokens: int | None = None
    min_tokens: int | None = None
    skip_special_tokens: bool | None = None
    stream: bool | None = None
    stream_options: StreamOptions | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    n: int | None = None
    stop: str | list[str] | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None


class TextCompletionChoice(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, gc=False
):  # type: ignore[call-arg]
    """A single choice in the text completion response."""

    index: int
    text: str
    finish_reason: str | None = None


class TextCompletionResponse(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=False, gc=False
):  # type: ignore[call-arg]
    """OpenAI text completion response."""

    id: str
    object: str = "text_completion"
    created: int
    model: str
    choices: list[TextCompletionChoice]
    # builtins.object: the ``object`` field above shadows the builtin here.
    usage: builtins.object = None  # validated by server_usage_counts


class TextCompletionSSEChoice(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, gc=False
):  # type: ignore[call-arg]
    """SSE choice for text completions streaming (uses text, not delta.content)."""

    text: str = ""
    finish_reason: str | None = None


class TextCompletionSSEMessage(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, gc=False
):  # type: ignore[call-arg]
    """SSE message structure for /v1/completions streaming responses."""

    choices: tuple[TextCompletionSSEChoice, ...] = ()
    usage: object = None  # validated by server_usage_counts


# ============================================================================
# OpenAI Audio Transcription Types (POST /v1/audio/transcriptions)
# Used by OpenAITranscriptionsAdapter for Whisper-class ASR endpoints.
# ============================================================================


class TranscriptionResponse(
    msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True, gc=False
):  # type: ignore[call-arg]
    """Response body for `response_format=json`.

    The request is multipart/form-data, so there is no matching request struct -
    the adapter encodes form fields directly. Server-specific extras (duration,
    language, usage) decode away: msgspec ignores unknown fields.
    """

    text: str
