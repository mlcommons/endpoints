# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare each performance request's reference prompt length to its final usage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import msgspec

from inference_endpoint.commands.benchmark.full_run_osl import load_performance_uuids
from inference_endpoint.core.record import (
    EventRecord,
    EventType,
    SampleEventType,
    leading_event_topic,
)
from inference_endpoint.core.types import TextModelOutput
from inference_endpoint.metrics.token_count_basis import (
    ServerUsage,
    classify_server_usage,
)


def compare_prompt_counts(path: Path, population: set[str]) -> dict[str, Any]:
    issued: dict[str, tuple[str, int | None, int | None]] = {}
    reported: dict[str, int | None] = {}
    duplicates: set[str] = set()
    malformed = 0
    topics = {SampleEventType.ISSUED.topic_bytes, SampleEventType.COMPLETE.topic_bytes}  # type: ignore[attr-defined]
    decoder = msgspec.json.Decoder(type=EventRecord, dec_hook=EventType.decode_hook)
    with path.open("rb") as events:
        for line in events:
            topic = leading_event_topic(line)
            if topic is not None and topic not in topics:
                continue
            try:
                record = decoder.decode(line)
            except msgspec.DecodeError:
                malformed += 1
                continue
            key = record.sample_uuid
            if key not in population:
                continue
            if record.event_type == SampleEventType.ISSUED:
                if key in issued:
                    duplicates.add(key)
                count = record.expected_prompt_tokens
                issued[key] = (
                    record.conversation_id,
                    record.turn,
                    count if isinstance(count, int) else None,
                )
            elif record.event_type == SampleEventType.COMPLETE:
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

    mismatches = []
    matched = 0
    missing_reference = 0
    missing_server = 0
    for key in sorted(population):
        conversation, turn, expected = issued.get(key, ("", None, None))
        server = reported.get(key)
        missing_reference += expected is None
        missing_server += server is None
        if key in duplicates or expected is None or server is None:
            continue
        matched += 1
        if server != expected:
            mismatches.append(
                {
                    "sample_uuid": key,
                    "conversation_id": conversation,
                    "turn": turn,
                    "expected": expected,
                    "reported": server,
                    "delta": server - expected,
                }
            )
    unavailable = len(population) - matched
    status = "pass"
    if mismatches:
        status = "mismatch"
    elif unavailable or malformed or not matched:
        status = "unverified"
    return {
        "status": status,
        "expected_requests": len(population),
        "matched": matched,
        "mismatched": len(mismatches),
        "unavailable": unavailable,
        "missing_reference": missing_reference,
        "missing_server": missing_server,
        "duplicate_requests": len(duplicates),
        "malformed_events": malformed,
        "mismatches": mismatches,
    }


def prompt_parity_for_report(report_dir: Path) -> dict[str, Any]:
    population = load_performance_uuids(report_dir)
    if not population:
        return {
            "status": "unverified",
            "reason": "Performance request identities unavailable",
        }
    try:
        return compare_prompt_counts(report_dir / "events.jsonl", population)
    except OSError as exc:
        return {
            "status": "unverified",
            "reason": str(exc),
            "unavailable": len(population),
        }
