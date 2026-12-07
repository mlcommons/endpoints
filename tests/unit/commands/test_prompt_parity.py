# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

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
    assert result.compared == result.mismatched == 2
    examples = [
        json.loads(line)
        for line in (tmp_path / result.mismatch_file).read_text().splitlines()
    ]
    assert [example["delta"] for example in examples] == [-8, 8]
    assert examples[0] == {
        "sample_uuid": "a",
        "conversation_id": "conversation",
        "turn": 3,
        "expected": 100,
        "reported": 92,
        "delta": -8,
    }
    assert result.status == "mismatch"


@pytest.mark.unit
def test_identity_and_coverage(tmp_path):
    result = check(
        tmp_path, issued("a", 100), completed("b", 100), completed("outside", 100)
    )
    assert result.compared == 0
    assert result.unavailable == 2
    assert result.status == "unverified"


@pytest.mark.unit
@pytest.mark.parametrize("count", [msgspec.UNSET, 0])
def test_unusable_server_usage(tmp_path, count):
    result = check(
        tmp_path,
        issued("a", 100),
        completed("a", 100),
        issued("b", 100),
        completed("b", count),
    )
    assert result.compared == result.missing_server == 1
    assert result.status == "unverified"


@pytest.mark.unit
def test_duplicate_completion(tmp_path):
    result = check(
        tmp_path,
        issued("a", 100),
        completed("a", 100),
        issued("b", 100),
        completed("b", 100),
        completed("b", 101),
    )
    assert result.compared == result.duplicate_requests == 1
    assert result.unavailable == 1


@pytest.mark.unit
def test_one_token_difference(tmp_path):
    result = check(
        tmp_path,
        issued("a", 1000),
        completed("a", 1001),
        issued("b", 100),
        completed("b", 100),
    )
    assert result.mismatched == 1
    assert result.min_delta == result.max_delta == 1


@pytest.mark.unit
def test_absent_dataset_count(tmp_path):
    result = check(
        tmp_path,
        issued("a", 100),
        completed("a", 100),
        issued("b", msgspec.UNSET),
        completed("b", 100),
    )
    assert result.status == "unverified"
    assert result.missing_reference == result.unavailable == 1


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
    assert result.status == ("unverified" if partial else "pass")
    assert result.compared == (1 if partial else 2)
    assert result.missing_server == int(partial)


@pytest.mark.unit
def test_blank_lines_corruption_duplicate_issue_and_failed_turn(tmp_path):
    from inference_endpoint.commands.benchmark.prompt_parity import (
        prompt_parity_for_report,
    )

    assert prompt_parity_for_report(tmp_path).compared is None
    (tmp_path / "sample_idx_map.json").write_text('{"performance":{"a":0,"b":1}}')
    assert prompt_parity_for_report(tmp_path).unavailable == 2
    check(
        tmp_path,
        issued("a", 7),
        completed("a", 7),
        EventRecord(event_type=SampleEventType.COMPLETE, sample_uuid="b"),
    )
    path = tmp_path / "events.jsonl"
    with path.open("ab") as f:
        f.write(b"\n")
    result = prompt_parity_for_report(tmp_path)
    assert result.failed_or_skipped == 1 and result.missing_reference == 0
    assert result.malformed_events == 0
    with path.open("ab") as f:
        f.write(
            b"corrupt\n"
            + msgspec.json.encode(issued("a", 7), enc_hook=EventType.encode_hook)
        )
    result = prompt_parity_for_report(tmp_path)
    assert result.malformed_events == result.duplicate_requests == 1
    assert result.compared == 0
