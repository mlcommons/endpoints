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
Msgspec-based OpenAI adapter for fast serialization/deserialization.
"""

import time
from typing import Any

import msgspec
from inference_endpoint.config.schema import ModelParams, StreamingMode
from inference_endpoint.core.types import (
    Query,
    QueryResult,
    TextModelOutput,
    put_server_usage,
    server_usage_counts,
)
from inference_endpoint.dataset_manager.transforms import (
    AddStaticColumns,
    ColumnFilter,
    Transform,
)

# Import base class and shared SSE types
from inference_endpoint.endpoint_client.adapter_protocol import (
    HttpRequestAdapter,
    raise_if_raw_stream_error,
    raise_if_stream_error,
)

from .types import (
    STREAM_OPTIONS_INCLUDE_USAGE,
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseMessage,
    ChatMessage,
    SSEChoice,
    SSEMessage,
    requests_multiple_choices,
)

# ============================================================================
# msgspec-based OpenAI Adapter
# ============================================================================


def _chat_message_from_dict(msg: dict) -> "ChatMessage":
    """Build a ChatMessage from a dict, forwarding all supported fields."""
    return ChatMessage(
        role=msg["role"],
        content=msg.get("content"),
        name=msg.get("name"),
        tool_calls=msg.get("tool_calls"),
        tool_call_id=msg.get("tool_call_id"),
        reasoning_content=msg.get("reasoning_content"),
    )


class OpenAIMsgspecAdapter(HttpRequestAdapter):
    """OpenAI adapter using msgspec for serialization/deserialization."""

    # Reusable encoders/decoders
    _request_encoder: msgspec.json.Encoder = msgspec.json.Encoder()
    _response_encoder: msgspec.json.Encoder = msgspec.json.Encoder()
    _response_decoder: msgspec.json.Decoder = msgspec.json.Decoder(
        ChatCompletionResponse
    )
    _sse_decoder: msgspec.json.Decoder = msgspec.json.Decoder(SSEMessage)

    @classmethod
    def dataset_transforms(cls, model_params: ModelParams) -> list[Transform]:
        metadata: dict[str, Any] = {
            "model": model_params.name,
            "temperature": model_params.temperature,
            "seed": model_params.seed,
            "top_p": model_params.top_p,
            "top_k": model_params.top_k,
            "repetition_penalty": model_params.repetition_penalty,
            "presence_penalty": model_params.presence_penalty,
            "frequency_penalty": model_params.frequency_penalty,
            "chat_template_kwargs": model_params.chat_template_kwargs,
        }
        if model_params.streaming == StreamingMode.ON:
            metadata["stream"] = True
        metadata["max_completion_tokens"] = model_params.max_new_tokens

        # These fields are used in .to_endpoint_request() but don't exist in ModelParams,
        # so they currently cannot be configured unless they are specified in the dataset file
        # or added with a custom transform in the pipeline.
        # See: https://platform.openai.com/docs/api-reference/chat/create for more details on
        # what the fields mean.
        allowed = [
            "system",
            "messages",
            "tools",
            "tool_choice",
            "name",  # NOT the model name, but rather a proper noun like 'Bob' for the LLM to keep track of entities
            "n",
            "stop",
            "logit_bias",
            "user",
            "chat_template",
        ]
        return [
            ColumnFilter(required_columns=["prompt"], optional_columns=allowed),
            AddStaticColumns(metadata),
        ]

    @classmethod
    def encode_query(cls, query: Query, *, include_usage: bool) -> bytes:
        """Encode a Query directly to bytes for HTTP transmission."""
        request = cls.to_endpoint_request(query, include_usage=include_usage)
        return cls.encode_request(request)

    @classmethod
    def decode_response(cls, response_bytes: bytes, query_id: str) -> QueryResult:
        """Decode HTTP response bytes directly to QueryResult."""
        openai_response = cls.decode_endpoint_response(response_bytes)
        return cls.from_endpoint_response(openai_response, result_id=query_id)

    @classmethod
    def decode_sse_message(cls, json_bytes: bytes) -> SSEChoice | SSEMessage | None:
        """Decode an SSE frame to the part of it the accumulator consumes.

        Returns the first ``SSEChoice`` for a frame without usage (the common
        case), ``None`` for a frame with neither usage nor choices, and the
        whole ``SSEMessage`` for a frame that carries usage.
        """
        try:
            msg = cls._sse_decoder.decode(json_bytes)
        except msgspec.ValidationError:
            raise_if_raw_stream_error(json_bytes)
            raise
        raise_if_stream_error(msg.error)
        if msg.usage is None:
            return msg.choices[0] if msg.choices else None
        return msg

    # ========================================================================
    # Internal APIs
    # ========================================================================

    @classmethod
    def to_endpoint_request(
        cls, query: Query, *, include_usage: bool
    ) -> ChatCompletionRequest:
        """
        Convert a Query to an OpenAI request struct.

        Builds [system, user] from prompt and system. Both accept text (str) or
        multimodal content (list of content parts, e.g. [{"type": "text", "text": "..."},
        {"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}]).

        Args:
            query: Input query with prompt and parameters
            include_usage: Ask for the final usage frame on a streaming request
                with at most one choice (see ``HttpRequestAdapter.encode_query``).

        Returns:
            msgspec.Struct ChatCompletionRequest
        """
        if "messages" in query.data:
            messages = [_chat_message_from_dict(m) for m in query.data["messages"]]
        else:
            if "prompt" not in query.data:
                raise ValueError("prompt not found in query.data")

            messages = [
                ChatMessage(
                    role="user",
                    content=query.data["prompt"],
                    name=query.data.get("name"),
                ),
            ]
            if "system" in query.data:
                messages.insert(
                    0,
                    ChatMessage(
                        role="system",
                        content=query.data["system"],
                    ),
                )

        stream = query.data.get("stream")
        n = query.data.get("n")
        return ChatCompletionRequest(
            model=query.data.get("model", "no-model-name"),
            messages=messages,
            stream=stream,
            stream_options=(
                STREAM_OPTIONS_INCLUDE_USAGE
                if include_usage and stream and not requests_multiple_choices(n)
                else None
            ),
            max_completion_tokens=query.data.get("max_completion_tokens"),
            temperature=query.data.get("temperature"),
            seed=query.data.get("seed"),
            top_p=query.data.get("top_p"),
            top_k=query.data.get("top_k"),
            repetition_penalty=query.data.get("repetition_penalty"),
            n=n,
            presence_penalty=query.data.get("presence_penalty"),
            frequency_penalty=query.data.get("frequency_penalty"),
            stop=query.data.get("stop"),
            logit_bias=query.data.get("logit_bias"),
            user=query.data.get("user"),
            chat_template=query.data.get("chat_template"),
            chat_template_kwargs=query.data.get("chat_template_kwargs"),
            tools=query.data.get("tools"),
            tool_choice=query.data.get("tool_choice"),
        )

    @classmethod
    def encode_request(cls, request: ChatCompletionRequest) -> bytes:
        """Encode request to JSON bytes using msgspec."""
        return cls._request_encoder.encode(request)

    @classmethod
    def decode_endpoint_response(cls, response_bytes: bytes) -> ChatCompletionResponse:
        """Decode response from JSON bytes using msgspec."""
        return cls._response_decoder.decode(response_bytes)

    @classmethod
    def from_endpoint_response(
        cls, response: ChatCompletionResponse, result_id: str | None = None
    ) -> QueryResult:
        """Convert an OpenAI response struct to a QueryResult."""
        if not response.choices:
            raise ValueError("Response must contain at least one choice")

        message = response.choices[0].message
        metadata: dict[str, Any] = {}
        if response.choices[0].finish_reason:
            metadata["finish_reason"] = response.choices[0].finish_reason
        if message.tool_calls:
            metadata["tool_calls"] = message.tool_calls
        # Usage sums every choice while only the first is measured.
        if len(response.choices) == 1:
            put_server_usage(metadata, *server_usage_counts(response.usage))

        assert not (
            message.reasoning_content and message.reasoning
        ), "Response contains both 'reasoning_content' and 'reasoning'; expected exactly one"
        reasoning = message.reasoning_content or message.reasoning
        if reasoning:
            metadata["reasoning_content"] = reasoning

        # Keep `output` as the textual content only. Structured tool calls live in
        # the dedicated `tool_calls` field; TextModelOutput.__str__ serializes them
        # once for scoring. Serializing them into `output` here too would make
        # __str__ emit the JSON twice, corrupting it for downstream parsers.
        output_text = message.content or ""

        tool_calls_tuple = tuple(message.tool_calls) if message.tool_calls else None
        return QueryResult(
            id=result_id or response.id,
            response_output=TextModelOutput(
                output=output_text,
                reasoning=reasoning,
                tool_calls=tool_calls_tuple,
            ),
            metadata=metadata,
        )

    @classmethod
    def to_endpoint_response(cls, result: QueryResult) -> ChatCompletionResponse:
        """
        Convert a QueryResult to an OpenAI response struct.

        Args:
            result: QueryResult to convert

        Returns:
            ChatCompletionResponse struct
        """
        return ChatCompletionResponse(
            id=result.id,
            created=int(time.time()),
            model="model",
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatCompletionResponseMessage(
                        role="assistant",
                        content=result.get_response_output_string(),
                    ),
                    finish_reason="stop",
                )
            ],
        )
