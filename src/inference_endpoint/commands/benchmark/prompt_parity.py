# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare each performance request's reference prompt length to its final usage."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import msgspec

from inference_endpoint.commands.benchmark.full_run_osl import load_performance_uuids
from inference_endpoint.core.record import (
    ErrorEventType,
    EventRecord,
    EventType,
    SampleEventType,
    leading_event_topic,
)
from inference_endpoint.core.types import TextModelOutput
from inference_endpoint.metrics.report import ParityStatus, PromptParity
from inference_endpoint.metrics.token_count_basis import (
    ServerUsage,
    classify_server_usage,
)


class _Issued(msgspec.Struct):
    """Skip decoding the full conversation on the common ISSUED path."""

    sample_uuid: str
    conversation_id: str = ""
    turn: int | None = None
    expected_prompt_tokens: int | None = None


def compare_prompt_counts(path: Path, population: set[str]) -> PromptParity:
    issued: dict[str, tuple[str, int | None, int | None]] = {}
    reported: dict[str, int | None] = {}
    duplicates: set[str] = set()
    malformed = 0
    failed: set[str] = set()
    issue_topic = SampleEventType.ISSUED.topic_bytes  # type: ignore[attr-defined]
    topics = {
        issue_topic,
        SampleEventType.COMPLETE.topic_bytes,  # type: ignore[attr-defined]
        ErrorEventType.GENERIC.topic_bytes,  # type: ignore[attr-defined]
    }
    issue_decoder = msgspec.json.Decoder(_Issued)
    decoder = msgspec.json.Decoder(type=EventRecord, dec_hook=EventType.decode_hook)
    with path.open("rb") as events:
        for line in events:
            topic = leading_event_topic(line)
            if topic is not None and topic not in topics:
                continue
            try:
                if topic == issue_topic:
                    issue = issue_decoder.decode(line)
                    record = None
                else:
                    record = decoder.decode(line)
                    if record.event_type == SampleEventType.ISSUED:
                        value = record.expected_prompt_tokens
                        issue = _Issued(
                            record.sample_uuid,
                            record.conversation_id,
                            record.turn,
                            value if isinstance(value, int) else None,
                        )
                        record = None
            except msgspec.DecodeError:
                if line.strip():
                    malformed += 1
                continue
            if record is None:
                key = issue.sample_uuid
                if key in population:
                    if key in issued:
                        duplicates.add(key)
                    issued[key] = (
                        issue.conversation_id,
                        issue.turn,
                        issue.expected_prompt_tokens,
                    )
                continue
            key = record.sample_uuid
            if key not in population:
                continue
            if record.event_type == ErrorEventType.GENERIC:
                failed.add(key)
            elif record.event_type == SampleEventType.COMPLETE:
                if record.data is None:
                    failed.add(key)
                if key in reported:
                    duplicates.add(key)
                reported[key] = None
                if isinstance(record.data, TextModelOutput) and isinstance(
                    record.prompt_tokens, int
                ):
                    usage = classify_server_usage(
                        record.prompt_tokens, record.completion_tokens, record.data
                    )
                    if usage is not ServerUsage.MISSING:
                        reported[key] = record.prompt_tokens

    compared = mismatched = missing_reference = missing_server = 0
    minimum: int | None = None
    maximum: int | None = None
    detail = path.with_name("prompt_parity_mismatches.jsonl")
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("wb") as details:
            for key in sorted(population - failed):
                conversation, turn, expected = issued.get(key, ("", None, None))
                server = reported.get(key)
                missing_reference += expected is None
                missing_server += server is None
                if key in duplicates or expected is None or server is None:
                    continue
                compared += 1
                delta = server - expected
                if delta:
                    mismatched += 1
                    minimum = delta if minimum is None else min(minimum, delta)
                    maximum = delta if maximum is None else max(maximum, delta)
                    details.write(
                        msgspec.json.encode(
                            {
                                "sample_uuid": key,
                                "conversation_id": conversation,
                                "turn": turn,
                                "expected": expected,
                                "reported": server,
                                "delta": delta,
                            }
                        )
                        + b"\n"
                    )
        if mismatched:
            temp.replace(detail)
        else:
            detail.unlink(missing_ok=True)
    finally:
        temp.unlink(missing_ok=True)
    unavailable = len(population) - compared
    status = ParityStatus.PASS
    if mismatched:
        status = ParityStatus.MISMATCH
    elif unavailable or malformed or not compared:
        status = ParityStatus.UNVERIFIED
    return PromptParity(
        status=status,
        expected_requests=len(population),
        compared=compared,
        mismatched=mismatched,
        unavailable=unavailable,
        missing_reference=missing_reference,
        missing_server=missing_server,
        duplicate_requests=len(duplicates),
        failed_or_skipped=len(failed),
        malformed_events=malformed,
        min_delta=minimum,
        max_delta=maximum,
        mismatch_file=detail.name if mismatched else None,
    )


def prompt_parity_for_report(report_dir: Path) -> PromptParity:
    population = load_performance_uuids(report_dir)
    if not population:
        return PromptParity(
            status=ParityStatus.UNVERIFIED,
            reason="Performance request identities unavailable",
        )
    try:
        return compare_prompt_counts(report_dir / "events.jsonl", population)
    except OSError as exc:
        return PromptParity(
            status=ParityStatus.UNVERIFIED,
            reason=str(exc),
            expected_requests=len(population),
            unavailable=len(population),
        )
