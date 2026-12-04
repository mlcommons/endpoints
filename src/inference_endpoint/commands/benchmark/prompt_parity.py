# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare each performance request's reference prompt length to its final usage."""

from __future__ import annotations

import hashlib
import logging
import statistics
from pathlib import Path
from typing import Any

import msgspec

from inference_endpoint.async_utils.services.metrics_aggregator.token_metrics import (
    count_prompt_tokens,
    load_reference_tokenizer,
)
from inference_endpoint.commands.benchmark.full_run_osl import load_performance_uuids
from inference_endpoint.core.record import (
    EventRecord,
    EventType,
    SampleEventType,
    leading_event_topic,
)
from inference_endpoint.core.types import PromptData, TextModelOutput
from inference_endpoint.metrics.token_count_basis import (
    ServerUsage,
    classify_server_usage,
)

logger = logging.getLogger(__name__)


def _reject_fallback(exc: Exception, _: str) -> None:
    raise ValueError("Reference chat template could not render the prompt") from exc


def _expected(
    data: PromptData, tokenizer: Any, template_sha256: str | None
) -> int | None:
    if data.token_ids is not None:
        return len(data.token_ids)
    if tokenizer is None:
        return None
    if data.messages is not None:
        if template_sha256 is not None:
            template = tokenizer.get_chat_template(
                chat_template=data.chat_template, tools=data.tools
            )
            if hashlib.sha256(template.encode()).hexdigest() != template_sha256:
                return None
        return count_prompt_tokens(
            tokenizer,
            data.messages,
            data.tools,
            data.chat_template_kwargs,
            data.chat_template,
            data.tool_choice,
            _reject_fallback,
        )
    if data.text is not None:
        return len(tokenizer.encode(data.text, add_special_tokens=False))
    return None


def compare_prompt_counts(
    path: Path,
    population: set[str],
    tokenizer: Any,
    *,
    absolute: int,
    relative: float,
    template_sha256: str | None = None,
) -> dict[str, Any]:
    expected: dict[str, int | None] = {}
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
                if key in expected:
                    duplicates.add(key)
                expected[key] = None
                if isinstance(record.data, PromptData):
                    try:
                        expected[key] = _expected(
                            record.data, tokenizer, template_sha256
                        )
                    except Exception:  # noqa: BLE001 - one unrenderable request is unavailable
                        logger.debug(
                            "Could not render prompt for %s", key, exc_info=True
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

    deltas = []
    flagged = 0
    for key in population - duplicates:
        client, server = expected.get(key), reported.get(key)
        if client is None or server is None:
            continue
        delta = server - client
        deltas.append(delta)
        flagged += abs(delta) > max(absolute, relative * client)
    unavailable = len(population) - len(deltas)
    status = "pass"
    if flagged:
        status = "mismatch"
    elif unavailable or malformed or not deltas:
        status = "unverified"
    return {
        "status": status,
        "expected_requests": len(population),
        "matched": len(deltas),
        "mismatched": flagged,
        "unavailable": unavailable,
        "duplicate_requests": len(duplicates),
        "malformed_events": malformed,
        "missing_server": sum(reported.get(k) is None for k in population),
        "missing_reference": sum(expected.get(k) is None for k in population),
        "min_delta": min(deltas, default=None),
        "median_delta": statistics.median(deltas) if deltas else None,
        "max_delta": max(deltas, default=None),
        "absolute_tolerance": absolute,
        "relative_tolerance": relative,
    }


def prompt_parity_for_report(
    report_dir: Path,
    tokenizer_name: str | None,
    absolute: int,
    relative: float,
    template_sha256: str | None = None,
) -> dict[str, Any]:
    population = load_performance_uuids(report_dir)
    if not population:
        return {
            "status": "unverified",
            "reason": "Performance request identities unavailable",
        }
    tokenizer = None
    if tokenizer_name:
        try:
            tokenizer = load_reference_tokenizer(tokenizer_name)
        except Exception:  # noqa: BLE001 - token IDs still provide a reference
            logger.warning(
                "Prompt parity reference tokenizer unavailable", exc_info=True
            )
    try:
        result = compare_prompt_counts(
            report_dir / "events.jsonl",
            population,
            tokenizer,
            absolute=absolute,
            relative=relative,
            template_sha256=template_sha256,
        )
    except OSError as exc:
        return {
            "status": "unverified",
            "reason": str(exc),
            "unavailable": len(population),
        }
    result["required_template_sha256"] = template_sha256
    result["tokenizer"] = tokenizer_name
    if tokenizer is not None:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None:
            result["tokenizer_sha256"] = hashlib.sha256(
                backend.to_str().encode()
            ).hexdigest()
        template = getattr(tokenizer, "chat_template", None)
        if isinstance(template, str):
            result["default_template_sha256"] = hashlib.sha256(
                template.encode()
            ).hexdigest()
    return result
