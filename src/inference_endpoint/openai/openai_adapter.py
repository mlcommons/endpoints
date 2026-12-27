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

import time
from typing import Any

import msgspec
from inference_endpoint.core.types import Query, QueryResult, TextModelOutput
from inference_endpoint.endpoint_client.adapter_protocol import (
    HttpRequestAdapter,
    raise_if_raw_stream_error,
    raise_if_stream_error,
)

from ..config.schema import ModelParams, StreamingMode
from ..dataset_manager.transforms import AddStaticColumns, ColumnFilter, Transform
from .openai_types_gen import (
    ChatCompletionResponseMessage,
    Choice,
    CreateChatCompletionRequest,
    CreateChatCompletionResponse,
    FinishReason,
    Logprobs,
    ModelIdsShared,
    Object7,
    ReasoningEffort,
    Role3,
    Role5,
    Role6,
    ServiceTier,
)
from .types import SSEChoice, SSEMessage


class OpenAIAdapter(HttpRequestAdapter):
    """Adapter for OpenAI API."""

    @classmethod
    def dataset_transforms(cls, model_params: ModelParams) -> list[Transform]:
        metadata = {
            "model": model_params.name,
            "stream": (model_params.streaming == StreamingMode.ON),
            "max_completion_tokens": model_params.max_new_tokens,
            "temperature": model_params.temperature,
            "seed": model_params.seed,
            "top_p": model_params.top_p,
            "top_k": model_params.top_k,
            "repetition_penalty": model_params.repetition_penalty,
            "presence_penalty": model_params.presence_penalty,
            "frequency_penalty": model_params.frequency_penalty,
        }

        return [
            ColumnFilter(
                required_columns=["prompt"],
                optional_columns=["system", "tools"],
            ),
            AddStaticColumns(metadata),
        ]

    @classmethod
    def encode_query(cls, query: Query, *, include_usage: bool) -> bytes:
        """Encode a Query to bytes for HTTP transmission; ignores ``include_usage``."""
        request = cls.to_endpoint_request(query)
        return cls.encode_request(request)

    @classmethod
    def decode_response(cls, response_bytes: bytes, query_id: str) -> QueryResult:
        """Decode HTTP response bytes to QueryResult."""
        openai_response = cls.decode_endpoint_response(response_bytes)
        return cls.from_endpoint_response(openai_response, result_id=query_id)

    @classmethod
    def decode_sse_message(cls, json_bytes: bytes) -> SSEChoice | None:
        """Decode SSE message and return SSEChoice (delta + finish_reason)."""
        try:
            msg = msgspec.json.decode(json_bytes, type=SSEMessage)
        except msgspec.ValidationError:
            raise_if_raw_stream_error(json_bytes)
            raise
        raise_if_stream_error(msg.error)
        if not msg.choices:
            return None
        return msg.choices[0]

    # ========================================================================
    # Internal APIs
    # ========================================================================

    @classmethod
    def to_endpoint_request(cls, query: Query) -> CreateChatCompletionRequest:
        """Convert a Query to an OpenAI request.

        Supports both single-turn (prompt/system) and agentic inference (messages array) formats.
        """
        if "messages" in query.data and isinstance(query.data["messages"], list):
            messages = query.data["messages"]
        else:
            if "prompt" not in query.data:
                raise ValueError("prompt not found in query.data")

            messages = [{"role": Role5.user.value, "content": query.data["prompt"]}]
            if "system" in query.data:
                messages.insert(
                    0, {"role": Role3.system.value, "content": query.data["system"]}
                )

        request = CreateChatCompletionRequest(
            model=ModelIdsShared(query.data.get("model", "no-model-name")),
            reasoning_effort=ReasoningEffort.medium,
            messages=messages,
            stream=query.data.get("stream", False),
            max_completion_tokens=query.data.get("max_completion_tokens", 100),
            temperature=query.data.get("temperature", 0.7),
            seed=query.data.get("seed"),
            presence_penalty=query.data.get("presence_penalty"),
            frequency_penalty=query.data.get("frequency_penalty"),
            tools=query.data.get("tools"),
        )
        return request

    @classmethod
    def from_endpoint_response(
        cls,
        response: CreateChatCompletionResponse,
        result_id: str | None = None,
    ) -> QueryResult:
        """Convert an OpenAI response to a QueryResult."""
        if not response.choices:
            raise ValueError("Response must contain at least one choice")

        if result_id is None:
            result_id = response.id

        choice = response.choices[0]
        metadata: dict[str, Any] = {}
        if choice.finish_reason:
            metadata["finish_reason"] = choice.finish_reason.value
        if choice.message.tool_calls:
            raw_tool_calls = [
                tc.model_dump(mode="json") for tc in choice.message.tool_calls.root
            ]
            metadata["tool_calls"] = raw_tool_calls
        else:
            raw_tool_calls = None

        tool_calls_tuple = tuple(raw_tool_calls) if raw_tool_calls else None
        return QueryResult(
            id=result_id,
            response_output=TextModelOutput(
                output=choice.message.content or "",
                tool_calls=tool_calls_tuple,
            ),
            metadata=metadata,
        )

    @classmethod
    def to_endpoint_response(cls, result: QueryResult) -> CreateChatCompletionResponse:
        """Convert a QueryResult to an OpenAI response."""
        return CreateChatCompletionResponse(
            id=result.id,
            choices=[
                Choice(
                    finish_reason=FinishReason.stop,
                    index=0,
                    message=ChatCompletionResponseMessage(
                        content=result.get_response_output_string(),
                        role=Role6.assistant,
                        refusal="",
                    ),
                    logprobs=Logprobs(content=[], refusal=[]),
                )
            ],
            created=int(time.time()),
            model="model",
            object=Object7.chat_completion,
            service_tier=ServiceTier.auto,
        )

    @classmethod
    def encode_request(cls, request: CreateChatCompletionRequest) -> bytes:
        """Encode request to JSON bytes using msgspec."""
        return msgspec.json.encode(request.model_dump(mode="json"))

    @classmethod
    def decode_endpoint_response(
        cls, response_bytes: bytes
    ) -> CreateChatCompletionResponse:
        """Decode response from JSON bytes using msgspec."""
        response_dict = msgspec.json.decode(response_bytes)

        # Set default values for optional fields if missing
        response_dict["choices"][0]["message"]["refusal"] = ""
        response_dict["choices"][0]["logprobs"] = {"content": [], "refusal": []}
        if (
            "content" not in response_dict["choices"][0]["message"]
            or response_dict["choices"][0]["message"]["content"] is None
        ):
            response_dict["choices"][0]["message"]["content"] = ""
        return CreateChatCompletionResponse(**response_dict, ignore_extra=True)
