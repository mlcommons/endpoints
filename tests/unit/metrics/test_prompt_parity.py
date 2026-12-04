# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import msgspec
import pytest
from inference_endpoint.commands.benchmark.prompt_parity import compare_prompt_counts
from inference_endpoint.core.record import EventRecord, EventType, SampleEventType
from inference_endpoint.core.types import PromptData, TextModelOutput
from inference_endpoint.openai.accumulator import OpenAISSEAccumulator
from inference_endpoint.openai.openai_msgspec_adapter import OpenAIMsgspecAdapter


def issued(key, count):
    return EventRecord(
        event_type=SampleEventType.ISSUED,
        sample_uuid=key,
        data=PromptData(token_ids=(1,) * count),
    )


def completed(key, count):
    return EventRecord(
        event_type=SampleEventType.COMPLETE,
        sample_uuid=key,
        data=TextModelOutput(output="answer"),
        prompt_tokens=count,
        completion_tokens=1,
    )


def check(tmp_path, *records, absolute=0, relative=0):
    path = tmp_path / "events.jsonl"
    path.write_bytes(
        b"".join(
            msgspec.json.encode(r, enc_hook=EventType.encode_hook) + b"\n"
            for r in records
        )
    )
    return compare_prompt_counts(
        path, {"a", "b"}, None, absolute=absolute, relative=relative
    )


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
    assert result["min_delta"] == -8
    assert result["max_delta"] == 8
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
def test_relative_and_absolute_tolerance_inclusive(tmp_path):
    result = check(
        tmp_path,
        issued("a", 10),
        completed("a", 11),
        issued("b", 1000),
        completed("b", 980),
        relative=0.02,
        absolute=1,
    )
    assert result["status"] == "pass"
    assert result["matched"] == 2


@pytest.mark.unit
@pytest.mark.parametrize("keep,expected_flags", [(True, 0), (False, 1)])
def test_cached_chat_prompt_includes_replayed_reasoning(tmp_path, keep, expected_flags):
    class ReferenceTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["add_generation_prompt"] and kwargs["tokenize"]
            assert kwargs["chat_template"] == "test template"
            assert kwargs["enable_thinking"] is False
            return range(100 + len(messages[0]["reasoning_content"]))

    data = PromptData(
        messages=(
            {
                "role": "assistant",
                "content": "prior turn",
                "reasoning_content": "thinking",
            },
        ),
        chat_template="test template",
        chat_template_kwargs={"enable_thinking": False},
    )
    records = [
        EventRecord(event_type=SampleEventType.ISSUED, sample_uuid="a", data=data),
        completed("a", 108 if keep else 100),
    ]
    path = tmp_path / "events.jsonl"
    path.write_bytes(
        b"".join(
            msgspec.json.encode(r, enc_hook=EventType.encode_hook) + b"\n"
            for r in records
        )
    )
    result = compare_prompt_counts(
        path, {"a"}, ReferenceTokenizer(), absolute=0, relative=0
    )
    assert result["matched"] == 1
    assert result["mismatched"] == expected_flags


@pytest.mark.unit
def test_incompatible_template_is_unverified(tmp_path):
    class Tokenizer:
        def get_chat_template(self, **kwargs):
            return "different template"

    prompt = PromptData(messages=({"role": "user", "content": "example"},))
    issue = EventRecord(event_type=SampleEventType.ISSUED, sample_uuid="a", data=prompt)
    path = tmp_path / "events.jsonl"
    path.write_bytes(
        b"\n".join(
            msgspec.json.encode(r, enc_hook=EventType.encode_hook)
            for r in (issue, completed("a", 7))
        )
    )
    result = compare_prompt_counts(
        path, {"a"}, Tokenizer(), absolute=0, relative=0, template_sha256="0" * 64
    )
    assert result["status"] == "unverified"
    assert result["missing_reference"] == result["unavailable"] == 1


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
