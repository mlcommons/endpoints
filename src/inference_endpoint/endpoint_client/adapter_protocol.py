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

"""Base class for HTTP request adapters."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import msgspec

from inference_endpoint.core.types import Query, QueryResult

if TYPE_CHECKING:
    from inference_endpoint.config.schema import ModelParams
    from inference_endpoint.dataset_manager.transforms import Transform

logger = logging.getLogger(__name__)


class StreamErrorEvent(RuntimeError):
    """The endpoint reported an error inside a stream that began with HTTP 200."""


def raise_if_stream_error(error: object) -> None:
    """Raise ``StreamErrorEvent`` when an SSE frame's ``error`` field is non-empty.

    Matches OpenAI/vLLM/SGLang streaming error payloads and Issue #606's
    truthiness contract. Absent, ``None``, ``False``, ``0``, ``0.0``, ``""``,
    ``[]``, and ``{}`` are treated as non-errors to avoid false positives when
    servers emit empty/falsy error sentinels alongside valid choices.
    """
    if error:
        raise StreamErrorEvent(error)


def raise_if_raw_stream_error(json_bytes: bytes) -> None:
    """Check raw JSON bytes for a truthy top-level ``error`` after ValidationError."""
    raw = msgspec.json.decode(json_bytes)
    if isinstance(raw, dict):
        raise_if_stream_error(raw.get("error"))


class HttpRequestAdapter(ABC):
    """
    Abstract base class for HTTP request adapters.

    Adapters convert between internal Query/QueryResult types and
    endpoint-specific formats (e.g., OpenAI, custom formats).
    """

    # SSE (Server-Sent Events) is an HTTP standard
    # Pre-compiled regex for extracting SSE data fields with JSON content
    # Matches "data: {json content}" and captures the JSON part
    SSE_DATA_PATTERN: re.Pattern[bytes] = re.compile(rb"data:\s*(\{[^\n]+\})")

    @classmethod
    @abstractmethod
    def dataset_transforms(
        cls,
        model_params: ModelParams,
    ) -> list[Transform]:
        """Returns a list of transforms to apply to the dataset such that each row,
        when converted to a dictionary, can be used as the `.data` field of a Query.

        It is expected that these transforms will be applied after other transforms,
        such that the input dataframe will contain a column `prompt` (and optionally
        `system`). There can be any arbitrary number of extraneous columns in the
        dataframe, which must be filtered out. As such, all adapter dataset transforms
        should include a `ColumnFilter` transform to ensure that when a row is converted
        to a dictionary, only the necessary keys are present.

        Args:
            model_params: The model parameters for the endpoint to use
        """
        raise NotImplementedError("dataset_transforms not implemented")

    @classmethod
    @abstractmethod
    def encode_query(cls, query: Query, *, include_usage: bool) -> bytes:
        """
        Encode a Query to bytes for HTTP transmission.

        Args:
            query: Input query with prompt and parameters
            include_usage: The run's ``stream_include_usage`` setting. Adapters
                whose API has ``stream_options`` ask for the final usage frame
                on streaming requests with at most one choice; the others
                accept and ignore it.

        Returns:
            Encoded request bytes ready for HTTP POST
        """
        raise NotImplementedError("encode_query not implemented")

    @classmethod
    @abstractmethod
    def decode_response(cls, response_bytes: bytes, query_id: str) -> QueryResult:
        """
        Decode HTTP response bytes to QueryResult.

        Args:
            response_bytes: Raw bytes from HTTP response
            query_id: ID for the query (to associate with result)

        Returns:
            QueryResult with extracted content
        """
        raise NotImplementedError("decode_response not implemented")

    @classmethod
    @abstractmethod
    def decode_sse_message(cls, json_bytes: bytes) -> Any:
        """
        Decode SSE message and return adapter-specific chunk object.

        The OpenAI adapters (chat and completions) return
        ``SSEChoice | SSEMessage | None``: the first ``SSEChoice`` for a frame
        without ``usage`` (the common case), ``None`` for a frame with neither
        usage nor choices, and the whole ``SSEMessage`` for a frame that
        carries usage. A malformed ``usage`` value never fails the decode;
        counts are validated when the accumulator captures them.

        Args:
            json_bytes: Raw JSON bytes from SSE stream

        Returns:
            Adapter-specific chunk object passed to accumulator.add_chunk(),
            or None for a frame with nothing to accumulate
        """
        raise NotImplementedError("decode_sse_message not implemented")

    @classmethod
    def parse_sse_chunk(cls, buffer: bytes, end_pos: int) -> list[Any]:
        """Parse SSE chunk and extract all chunk objects.

        Extracts JSON documents from SSE stream and decodes each to a chunk
        object. Filters None returns from decode_sse_message. A frame that fails
        to decode is skipped on its own, so later frames in the same read (e.g.
        a trailing usage frame) are still returned. At most one warning is
        logged per call, after all frames are processed.

        Args:
            buffer: Byte buffer containing SSE data
            end_pos: End position in buffer to parse up to

        Returns:
            List of chunk objects extracted from the SSE chunk
        """
        json_docs = cls.SSE_DATA_PATTERN.findall(buffer[:end_pos])
        parsed: list[Any] = []
        n_bad = 0
        first_exc_name = ""
        for json_doc in json_docs:
            try:
                content = cls.decode_sse_message(json_doc)
            except (msgspec.DecodeError, msgspec.ValidationError) as exc:
                if not n_bad:
                    first_exc_name = type(exc).__name__
                n_bad += 1
                continue
            if content is not None:
                parsed.append(content)
        if n_bad:
            logger.warning(
                "skipping %d malformed SSE frame(s) (%s)", n_bad, first_exc_name
            )
        return parsed
