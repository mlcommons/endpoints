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

"""Unit tests for VideoGenAdapter and VideoGenAccumulator (trtllm-native API)."""

import json

import pandas as pd
import pytest
from inference_endpoint.config.schema import ModelParams
from inference_endpoint.core.types import APIType, Query, QueryResult, TextModelOutput
from inference_endpoint.dataset_manager.transforms import (
    ColumnFilter,
    RejectColumns,
    apply_transforms,
)
from inference_endpoint.endpoint_client.accumulator_protocol import (
    SSEAccumulatorProtocol,
)
from inference_endpoint.videogen.adapter import VideoGenAccumulator, VideoGenAdapter
from inference_endpoint.videogen.types import (
    VideoPathRequest,
    VideoPathResponse,
    VideoPayloadResponse,
)


@pytest.mark.unit
class TestVideoGenAdapter:
    def test_encode_query_produces_valid_json(self):
        query = Query(id="q1", data={"prompt": "a golden retriever running"})
        payload = json.loads(VideoGenAdapter.encode_query(query, include_usage=False))
        assert payload["prompt"] == "a golden retriever running"

    def test_encode_query_default_response_format_is_video_path(self):
        """Perf mode default — server saves to Lustre, returns path only."""
        query = Query(id="q1", data={"prompt": "ocean waves"})
        payload = json.loads(VideoGenAdapter.encode_query(query, include_usage=False))
        assert payload["response_format"] == "path"

    def test_encode_query_accuracy_mode_requests_the_file(self):
        """Accuracy mode override: query.data opts in to the video file."""
        query = Query(
            id="q1", data={"prompt": "ocean waves", "response_format": "file"}
        )
        payload = json.loads(VideoGenAdapter.encode_query(query, include_usage=False))
        assert payload["response_format"] == "file"

    def test_encode_query_uses_mlperf_defaults(self):
        query = Query(id="q1", data={"prompt": "ocean waves"})
        payload = json.loads(VideoGenAdapter.encode_query(query, include_usage=False))
        assert payload["fps"] == 16
        assert payload["seconds"] == pytest.approx(5.0)
        assert payload["size"] == "1280x720"
        assert payload["num_inference_steps"] == 20
        assert payload["guidance_scale"] == pytest.approx(4.0)
        assert payload["extra_params"] == {
            "guidance_scale_2": pytest.approx(3.0),
            "boundary_ratio": pytest.approx(0.875),
        }
        assert payload["format"] == "auto"
        assert payload["seed"] == 42

    def test_the_wire_is_the_request_as_dumped(self):
        # VideoPathRequest mirrors trtllm-serve's schema: no client-only names.
        query = Query(id="q1", data={"prompt": "test"})
        payload = json.loads(VideoGenAdapter.encode_query(query, include_usage=False))
        expected = VideoPathRequest(prompt="test").model_dump(exclude_none=True)
        assert payload == expected

    def test_a_blank_field_takes_the_default(self):
        # pandas fills NaN into a column that only some rows set.
        query = Query(
            id="q1",
            data={"prompt": "é", "guidance_scale": float("nan"), "seed": None},
        )
        body = VideoGenAdapter.encode_query(query, include_usage=False)
        payload = json.loads(body)
        assert payload["guidance_scale"] == pytest.approx(4.0)
        assert payload["seed"] == 42
        assert b"NaN" not in body
        assert "é".encode() in body

    def test_encode_query_allows_override_via_data(self):
        query = Query(
            id="q1",
            data={"prompt": "test", "seed": 99, "fps": 24, "guidance_scale": 6.0},
        )
        payload = json.loads(VideoGenAdapter.encode_query(query, include_usage=False))
        assert payload["seed"] == 99
        assert payload["fps"] == 24
        assert payload["guidance_scale"] == pytest.approx(6.0)

    def test_encode_query_includes_negative_prompt(self):
        query = Query(id="q1", data={"prompt": "test", "negative_prompt": "blurry"})
        payload = json.loads(VideoGenAdapter.encode_query(query, include_usage=False))
        assert payload["negative_prompt"] == "blurry"

    def test_encode_query_omits_negative_prompt_when_absent(self):
        """exclude_none=True so server can apply its own default."""
        query = Query(id="q1", data={"prompt": "test"})
        payload = json.loads(VideoGenAdapter.encode_query(query, include_usage=False))
        assert "negative_prompt" not in payload

    def test_encode_query_ignores_latent_path(self):
        # The fixed latent is a server input; a stray key never reaches the wire
        # (the dataset load refuses the column, see test_dataset_rejects_latent_path).
        query = Query(
            id="q1", data={"prompt": "test", "latent_path": "/data/fixed_latent.pt"}
        )
        payload = json.loads(VideoGenAdapter.encode_query(query, include_usage=False))
        assert "latent_path" not in payload

    def test_encode_query_omits_latent_path_when_absent(self):
        query = Query(id="q1", data={"prompt": "test"})
        payload = json.loads(VideoGenAdapter.encode_query(query, include_usage=False))
        assert "latent_path" not in payload
        assert "latent_path" not in payload.get("extra_params", {})

    def test_encode_query_missing_prompt_raises(self):
        query = Query(id="q1", data={"seed": 42})
        with pytest.raises(KeyError):
            VideoGenAdapter.encode_query(query, include_usage=False)

    def test_encode_query_rejects_stream_true(self):
        query = Query(id="q1", data={"prompt": "test", "stream": True})
        with pytest.raises(ValueError, match="non-streaming"):
            VideoGenAdapter.encode_query(query, include_usage=False)

    def test_decode_response_returns_video_bytes_in_metadata(self):
        resp = VideoPayloadResponse(
            video_id="video_abc123",
            video_bytes="dGVzdCB2aWRlbyBjb250ZW50",
        )
        result = VideoGenAdapter.decode_response(resp.model_dump_json().encode(), "q1")
        assert isinstance(result, QueryResult)
        assert result.id == "q1"
        assert result.error is None
        assert result.response_output is None
        assert result.metadata == {
            "video_id": "video_abc123",
            "video_bytes": "dGVzdCB2aWRlbyBjb250ZW50",
        }

    def test_decode_response_returns_video_path_in_metadata(self):
        """Perf-mode decode branch — covered separately from integration.

        video_path is also mirrored into response_output so the event log
        carries it to the accuracy scorer (VBench reads videos by path).
        """
        resp = VideoPathResponse(
            video_id="vid_perf_001",
            video_path="/lustre/videos/vid_perf_001.mp4",
        )
        result = VideoGenAdapter.decode_response(resp.model_dump_json().encode(), "q1")
        assert isinstance(result, QueryResult)
        assert result.id == "q1"
        assert result.error is None
        assert result.response_output == TextModelOutput(
            output="/lustre/videos/vid_perf_001.mp4"
        )
        assert result.metadata == {
            "video_id": "vid_perf_001",
            "video_path": "/lustre/videos/vid_perf_001.mp4",
        }

    def test_decode_response_with_ftyp_binary_writes_fallback(
        self, tmp_path, monkeypatch
    ):
        """trtllm-serve builds that return raw mp4 bytes for response_format=video_path:
        adapter sniffs the ISO BMFF `ftyp` box, persists to $INFERENCE_ENDPOINT_VIDEOGEN_FALLBACK_DIR,
        and returns a QueryResult carrying only the path (keeps IPC frame small)."""
        monkeypatch.setenv("INFERENCE_ENDPOINT_VIDEOGEN_FALLBACK_DIR", str(tmp_path))
        body = b"\x00\x00\x00\x20ftypisom" + b"\x00" * 32
        result = VideoGenAdapter.decode_response(body, "qbin")
        out = tmp_path / "qbin.mp4"
        assert out.exists() and out.read_bytes() == body
        assert result.response_output == TextModelOutput(output=str(out))
        assert result.metadata == {"video_id": "qbin", "video_path": str(out)}

    def test_decode_response_avi_binary_writes_fallback(self, tmp_path, monkeypatch):
        monkeypatch.setenv("INFERENCE_ENDPOINT_VIDEOGEN_FALLBACK_DIR", str(tmp_path))
        body = b"RIFF\x00\x00\x00\x00AVI LIST" + b"\x00" * 16
        result = VideoGenAdapter.decode_response(body, "qavi")
        assert (tmp_path / "qavi.avi").read_bytes() == body
        assert result.metadata["video_path"] == str(tmp_path / "qavi.avi")

    def test_decode_response_maps_server_path_envelope(self):
        body = json.dumps({"id": "video_1", "output_path": "/out/v.mp4"}).encode()
        result = VideoGenAdapter.decode_response(body, "q1")
        assert result.metadata == {"video_id": "video_1", "video_path": "/out/v.mp4"}
        assert result.response_output == TextModelOutput(output="/out/v.mp4")

    def test_decode_response_uses_first_output_paths_entry(self):
        body = json.dumps(
            {
                "id": "video_2",
                "status": "completed",
                "output_paths": ["/a.mp4", "/b.mp4"],
            }
        ).encode()
        result = VideoGenAdapter.decode_response(body, "q2")
        assert result.metadata["video_path"] == "/a.mp4"

    @pytest.mark.parametrize(
        "job, match",
        [
            ({"id": "v", "error": "boom"}, "error"),
            ({"id": "v", "status": "failed", "output_path": "/x"}, "not completed"),
            ({"id": "v", "status": "completed"}, "no output_path"),
        ],
    )
    def test_decode_response_rejects_unusable_server_job(self, job, match):
        with pytest.raises(ValueError, match=match):
            VideoGenAdapter.decode_response(json.dumps(job).encode(), "q3")

    def test_decode_response_binary_without_env_raises(self, monkeypatch):
        monkeypatch.delenv("INFERENCE_ENDPOINT_VIDEOGEN_FALLBACK_DIR", raising=False)
        body = b"\x00\x00\x00\x20ftypisom" + b"\x00" * 16
        with pytest.raises(
            RuntimeError, match="INFERENCE_ENDPOINT_VIDEOGEN_FALLBACK_DIR"
        ):
            VideoGenAdapter.decode_response(body, "qbin")

    def test_decode_sse_message_raises_not_implemented(self):
        with pytest.raises(NotImplementedError):
            VideoGenAdapter.decode_sse_message(b"{}")

    def test_dataset_transforms_reject_latent_then_filter(self):
        params = ModelParams()
        transforms = VideoGenAdapter.dataset_transforms(params)
        assert [type(t) for t in transforms] == [RejectColumns, ColumnFilter]
        assert set(transforms[0].reasons) == {
            "latent_path",
            "guidance_scale_2",
            "boundary_ratio",
            "output_format",
        }
        cf = transforms[1]
        assert cf.required_columns == ["prompt"]
        # Optional columns mirror VideoPathRequest fields except prompt itself.
        expected_optional = {f for f in VideoPathRequest.model_fields if f != "prompt"}
        assert set(cf.optional_columns or []) == expected_optional

    def test_dataset_rejects_latent_path(self):
        df = pd.DataFrame([{"prompt": "a cat", "latent_path": "/data/fixed_latent.pt"}])
        with pytest.raises(ValueError, match="fixed_latent_sha256"):
            apply_transforms(df, VideoGenAdapter.dataset_transforms(ModelParams()))

    @pytest.mark.parametrize(
        "column, hint",
        [
            ("guidance_scale_2", "extra_params"),
            ("boundary_ratio", "extra_params"),
            ("output_format", "format"),
        ],
    )
    def test_dataset_rejects_a_field_the_server_names_differently(self, column, hint):
        df = pd.DataFrame([{"prompt": "a cat", column: 1}])
        with pytest.raises(ValueError, match=hint):
            apply_transforms(df, VideoGenAdapter.dataset_transforms(ModelParams()))

    def test_dataset_without_latent_path_loads(self):
        df = pd.DataFrame([{"prompt": "a cat", "seed": 42}])
        out = apply_transforms(df, VideoGenAdapter.dataset_transforms(ModelParams()))
        assert set(out.columns) == {"prompt", "seed"}

    def test_default_route_is_trtllm_native(self):
        assert APIType.VIDEOGEN.default_route() == "v1/videos/generations"


@pytest.mark.unit
class TestVideoGenAccumulator:
    def test_add_chunk_always_returns_none(self):
        acc = VideoGenAccumulator(query_id="q1", stream_all_chunks=True)
        assert acc.add_chunk("anything") is None
        assert acc.add_chunk(None) is None

    def test_get_final_output_raises_because_videogen_is_non_streaming(self):
        acc = VideoGenAccumulator(query_id="q1", stream_all_chunks=False)
        with pytest.raises(RuntimeError, match="non-streaming"):
            acc.get_final_output()

    def test_satisfies_sse_accumulator_protocol(self):
        assert isinstance(VideoGenAccumulator("q1", False), SSEAccumulatorProtocol)
