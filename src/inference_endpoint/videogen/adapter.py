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

"""Adapter for trtllm-serve's POST /v1/videos/generations endpoint."""

import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from inference_endpoint.core.types import (
    Query,
    QueryResult,
    StreamChunk,
    TextModelOutput,
)
from inference_endpoint.dataset_manager.transforms import ColumnFilter, RejectColumns
from inference_endpoint.endpoint_client.adapter_protocol import HttpRequestAdapter

from .types import VideoPathRequest, VideoPathResponse, VideoPayloadResponse

_BINARY_FALLBACK_ENV = "INFERENCE_ENDPOINT_VIDEOGEN_FALLBACK_DIR"

# The MLPerf T2V rules fix the initial latent (fixed_latent.pt). It is a server
# input, loaded once at startup like the weights, not a per-request field.
# Request fields the server names differently, refused at load so a dataset
# written for them does not silently fall back to the defaults.
_RENAMED_FIELD_REASONS = {
    "guidance_scale_2": "set it under extra_params (extra_params.guidance_scale_2)",
    "boundary_ratio": "set it under extra_params (extra_params.boundary_ratio)",
    "output_format": "the request field is format",
}

_LATENT_PATH_REASON = (
    "the fixed initial latent is a server input, not a request field; load "
    "the reference fixed_latent.pt on the server and declare its sha256 as "
    "fixed_latent_sha256 in point.yaml"
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from inference_endpoint.config.schema import ModelParams
    from inference_endpoint.dataset_manager.transforms import Transform


def _video_file_suffix(body: bytes) -> str | None:
    """Return ".mp4" or ".avi" for a raw video body, else None."""
    if len(body) >= 8 and body[4:8] == b"ftyp":
        return ".mp4"
    if len(body) >= 12 and body[:4] == b"RIFF" and body[8:12] == b"AVI ":
        return ".avi"
    return None


def _is_blank(value: object) -> bool:
    """True for a value a dataset left unset: None or a float NaN."""
    return value is None or (isinstance(value, float) and math.isnan(value))


class VideoGenAdapter(HttpRequestAdapter):
    """Adapter for trtllm-serve POST /v1/videos/generations.

    `response_format` is read from `query.data` (default "path") and is *not*
    derived from BenchmarkConfig.benchmark_mode. Callers that want the video
    file must set `response_format="file"` in the dataset rows, typically via
    an `AddStaticColumns` transform.
    """

    # The request fields a submission run (one bound to a `submission_ref`)
    # may take from the dataset. Every other field is a generation setting the
    # MLPerf T2V reference fixes, so a new request field is locked by default:
    # the checker credits every clip with the catalog's frames per sample.
    SUBMISSION_DATASET_FIELDS = (
        "prompt",
        "negative_prompt",
        "format",
        "response_format",
    )

    @classmethod
    def submission_overrides(cls, fields: "Iterable[str]") -> list[str]:
        """The sample fields that would override a reference-fixed setting.

        Args:
            fields: The field names the loaded samples carry.
        Returns:
            list[str]: The locked request fields the samples set, in field order.
        """
        present = set(fields)
        return [
            f
            for f in VideoPathRequest.model_fields
            if f in present and f not in cls.SUBMISSION_DATASET_FIELDS
        ]

    @classmethod
    def dataset_transforms(cls, model_params: "ModelParams") -> "list[Transform]":
        # ColumnFilter keeps the request fields and drops every other column;
        # RejectColumns refuses the names a dataset may still carry for a
        # request field, which would otherwise be dropped without a word.
        request_fields = list(VideoPathRequest.model_fields.keys())
        return [
            RejectColumns(
                {"latent_path": _LATENT_PATH_REASON, **_RENAMED_FIELD_REASONS}
            ),
            ColumnFilter(
                required_columns=["prompt"],
                optional_columns=[f for f in request_fields if f != "prompt"],
            ),
        ]

    @classmethod
    def encode_query(cls, query: Query, *, include_usage: bool) -> bytes:
        """Serialise query.data to VideoPathRequest JSON bytes.

        Only `prompt` is required. All other fields fall back to defaults on
        VideoPathRequest but can be overridden via query.data. Streaming is
        not supported — `stream=True` raises. `include_usage` is ignored: the
        endpoint reports no token usage.
        """
        data = query.data
        if "prompt" not in data:
            raise KeyError(
                f"'prompt' not found in query.data keys: {list(data.keys())}"
            )
        if data.get("stream"):
            raise ValueError(
                "VideoGenAdapter is non-streaming; remove `stream` from query.data."
            )
        known = VideoPathRequest.model_fields.keys()
        # A field a row leaves blank reads as NaN when other rows set it
        # (pandas fills the column), so it takes the request default too.
        req = VideoPathRequest.model_validate(
            {k: data[k] for k in known if k in data and not _is_blank(data[k])}
        )
        # exclude_none so optional fields with value None fall back to
        # server-side defaults; fields explicitly set in query.data
        # (e.g. negative_prompt from the bundled JSONL) are forwarded.
        # VideoPathRequest mirrors the trtllm-serve schema, so it is sent as is.
        return req.model_dump_json(exclude_none=True).encode()

    @classmethod
    def decode_response(cls, response_bytes: bytes, query_id: str) -> QueryResult:
        """Deserialise trtllm-serve response to QueryResult.

        A video file (returned for response_format="file") is saved to
        $INFERENCE_ENDPOINT_VIDEOGEN_FALLBACK_DIR and returned as a path.
        Anything else is parsed as JSON.
        """
        suffix = _video_file_suffix(response_bytes)
        if suffix is not None:
            return cls._decode_binary_response(response_bytes, query_id, suffix)
        return cls._decode_json_response(response_bytes, query_id)

    @classmethod
    def _normalize_server_job(cls, raw: dict) -> dict:
        """Map trtllm-serve's OpenAI-style VideoJob onto this client's shape.

        The server returns a VideoJob (openai_protocol.py: id, object, status,
        created_at, model, prompt, size, fps, duration, output_path,
        output_paths, timing_metrics, ...). VideoPathResponse declares
        extra="forbid" and wants video_id/video_path, so an unmapped VideoJob
        fails with "4 validation errors" and the sample is scored as an error
        even though the server generated the video.

        Bodies already in the client shape pass through unchanged.
        """
        if "video_id" in raw or "video_bytes" in raw:
            return raw
        if "id" not in raw:
            return raw

        status = raw.get("status")
        if raw.get("error"):
            raise ValueError(f"server reported video job error: {raw['error']}")
        if status is not None and status != "completed":
            raise ValueError(f"video job not completed (status={status!r})")

        path = raw.get("output_path")
        if not path:
            paths = raw.get("output_paths") or []
            path = paths[0] if paths else None
        if not path:
            raise ValueError(
                "server VideoJob carried no output_path/output_paths; "
                "response_format='path' may be disabled server-side"
            )

        return {"video_id": raw["id"], "video_path": path}

    @classmethod
    def _decode_json_response(cls, response_bytes: bytes, query_id: str) -> QueryResult:
        raw = cls._normalize_server_job(json.loads(response_bytes))
        # Truthiness check, not key presence: a server that returns
        # `"video_bytes": null` belongs in the video_path branch.
        if isinstance(raw.get("video_bytes"), str):
            resp_bytes = VideoPayloadResponse.model_validate(raw)
            return QueryResult(
                id=query_id,
                metadata={
                    "video_id": resp_bytes.video_id,
                    "video_bytes": resp_bytes.video_bytes,
                },
            )
        resp_path = VideoPathResponse.model_validate(raw)
        # Mirror video_path into response_output so the event log carries it
        # to the accuracy scorer (VBench reads videos by path).
        return QueryResult(
            id=query_id,
            response_output=TextModelOutput(output=resp_path.video_path),
            metadata={
                "video_id": resp_path.video_id,
                "video_path": resp_path.video_path,
            },
        )

    @classmethod
    def _decode_binary_response(
        cls, response_bytes: bytes, query_id: str, suffix: str = ".mp4"
    ) -> QueryResult:
        fallback_dir = os.environ.get(_BINARY_FALLBACK_ENV)
        if not fallback_dir:
            raise RuntimeError(
                f"trtllm-serve returned binary video bytes "
                f"({len(response_bytes)} B), but {_BINARY_FALLBACK_ENV} is not "
                "set. Point it at a shared-filesystem directory so the adapter "
                "can persist responses for downstream scoring."
            )
        out_path = Path(fallback_dir) / f"{query_id}{suffix}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(response_bytes)
        return QueryResult(
            id=query_id,
            response_output=TextModelOutput(output=str(out_path)),
            metadata={"video_id": query_id, "video_path": str(out_path)},
        )

    @classmethod
    def decode_sse_message(cls, json_bytes: bytes) -> str:
        raise NotImplementedError("VideoGenAdapter does not use SSE streaming")


class VideoGenAccumulator:
    """SSE accumulator stub for HTTPClientConfig contract.

    Video generation requests are non-streaming HTTP, so this class should
    never be exercised. `get_final_output` raises rather than returning an
    empty `QueryResult`, because the worker's SSE path swallows the
    `NotImplementedError` from `decode_sse_message` and would otherwise
    surface zero-output queries as successful.
    """

    def __init__(self, query_id: str, stream_all_chunks: bool) -> None:
        self.query_id = query_id
        # stream_all_chunks is intentionally ignored: non-streaming endpoint.

    def add_chunk(self, delta: Any) -> StreamChunk | None:
        return None

    def get_final_output(self) -> QueryResult:
        raise RuntimeError(
            "VideoGenAccumulator.get_final_output called: video generation is "
            "non-streaming — check HTTPClientConfig.streaming and query.data['stream']."
        )
