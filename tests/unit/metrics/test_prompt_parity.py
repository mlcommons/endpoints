# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import msgspec
import pytest
from inference_endpoint.commands.benchmark.prompt_parity import compare_prompt_counts
from inference_endpoint.core.record import EventRecord, EventType, SampleEventType
from inference_endpoint.core.types import TextModelOutput
from inference_endpoint.openai.accumulator import OpenAISSEAccumulator
from inference_endpoint.openai.openai_msgspec_adapter import OpenAIMsgspecAdapter


def issued(key, count):
    return EventRecord(
        event_type=SampleEventType.ISSUED,
        sample_uuid=key,
        conversation_id="conversation",
        turn=3,
        expected_prompt_tokens=count,
    )


def completed(key, count):
    return EventRecord(
        event_type=SampleEventType.COMPLETE,
        sample_uuid=key,
        data=TextModelOutput(output="answer"),
        prompt_tokens=count,
        completion_tokens=1,
    )


def check(tmp_path, *records):
    path = tmp_path / "events.jsonl"
    path.write_bytes(
        b"".join(
            msgspec.json.encode(r, enc_hook=EventType.encode_hook) + b"\n"
            for r in records
        )
    )
    return compare_prompt_counts(path, {"a", "b"})


@pytest.mark.unit
def test_offsetting_deltas_and_reordered_completions(tmp_path):
    result = check(
        tmp_path,
        issued("a", 100),
        issued("b", 100),
        completed("b", 108),
        completed("a", 92),
    )
    assert result["matched"] == result["mismatched"] == 2
    assert [m["delta"] for m in result["mismatches"]] == [-8, 8]
    assert result["mismatches"][0] == {
        "sample_uuid": "a",
        "conversation_id": "conversation",
        "turn": 3,
        "expected": 100,
        "reported": 92,
        "delta": -8,
    }
    assert result["status"] == "mismatch"


@pytest.mark.unit
def test_identity_and_coverage(tmp_path):
    result = check(
        tmp_path, issued("a", 100), completed("b", 100), completed("outside", 100)
    )
    assert result["matched"] == 0
    assert result["unavailable"] == 2
    assert result["status"] == "unverified"


@pytest.mark.unit
@pytest.mark.parametrize("count", [msgspec.UNSET, 0, 100])
def test_partial_or_duplicate_usage(tmp_path, count):
    events = [
        issued("a", 100),
        completed("a", 100),
        issued("b", 100),
        completed("b", count),
    ]
    if count == 100:
        events.append(completed("b", 101))
    result = check(tmp_path, *events)
    assert result["matched"] == result["unavailable"] == 1
    assert result["status"] == "unverified"
    assert result["duplicate_requests"] == int(count == 100)


@pytest.mark.unit
def test_one_token_difference_and_absent_dataset_count(tmp_path):
    result = check(
        tmp_path,
        issued("a", 1000),
        completed("a", 1001),
        issued("b", msgspec.UNSET),
        completed("b", 100),
    )
    assert result["mismatched"] == result["missing_reference"] == 1
    assert result["mismatches"][0]["delta"] == 1


@pytest.mark.unit
@pytest.mark.parametrize("partial", [False, True])
def test_repeated_stream_usage_keeps_one_full_prompt_count(tmp_path, partial):
    usage = {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 80}}
    if not partial:
        usage["completion_tokens"] = 1
    frames = [
        {"choices": [{"delta": {"content": "answer"}}]},
        {"choices": [], "usage": usage},
        {"choices": [], "usage": usage},
    ]
    wire = (
        b"".join(b"data: " + msgspec.json.encode(f) + b"\n\n" for f in frames)
        + b"data: [DONE]\n\n"
    )
    stream = OpenAISSEAccumulator("a", stream_all_chunks=True)
    for chunk in OpenAIMsgspecAdapter.parse_sse_chunk(wire, len(wire)):
        stream.add_chunk(chunk)
    response = stream.get_final_output()
    terminal = EventRecord(
        event_type=SampleEventType.COMPLETE,
        sample_uuid="a",
        data=response.response_output,
        prompt_tokens=response.metadata.get("prompt_tokens", msgspec.UNSET),
        completion_tokens=response.metadata.get("completion_tokens", msgspec.UNSET),
    )
    result = check(
        tmp_path, issued("a", 100), terminal, issued("b", 10), completed("b", 10)
    )
    assert result["status"] == ("unverified" if partial else "pass")
    assert result["matched"] == (1 if partial else 2)
    assert result["missing_server"] == int(partial)
