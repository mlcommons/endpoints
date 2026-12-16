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

"""Inline tool-call match of a verbatim agent replay (``agentic_tool_call_inline``)."""

import json
from pathlib import Path

import msgspec
import pandas as pd
import pytest
from inference_endpoint.config.schema import ScorerMethod
from inference_endpoint.core.record import EventRecord, EventType, SampleEventType
from inference_endpoint.core.types import TextModelOutput
from inference_endpoint.dataset_manager.agentic_inference_dataset import (
    AgenticInferenceDataset,
)
from inference_endpoint.evaluation.scoring import Scorer
from inference_endpoint.evaluation.tool_call_match_scorer import (
    AgenticToolCallInlineScorer,
    continues_history,
    first_call_label,
    shell_command_category,
)

pytestmark = pytest.mark.unit

TOOLS = [
    {"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
    for n in ("shell", "update_plan", "answer")
]


def _call(name: str, **args) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _shell(command: str) -> dict:
    return _call("shell", command=command)


@pytest.mark.parametrize(
    ("command", "category"),
    [
        ("cd /home/user && click 100 200 && sleep 0.3 && screenshot", "gui_input"),
        ("screenshot", "gui_observe"),
        ("zoom 375 51 4", "gui_observe"),
        ("sleep 2", "wait"),
        ("ls -la ~/project && cat package.json", "file_read"),
        ("echo hello", "file_read"),
        ("echo hello > out.txt", "file_write"),
        ("cp a.txt b.txt", "file_write"),
        ("python3 -c 'print(1)'", "python"),
        ("timeout 30 python3 run.py", "python"),
        ("FOO=1 pip install openpyxl", "system"),
        ("nohup soffice --calc data.xlsx &", "app_launch"),
        ("wmctrl -a Chrome", "window"),
        ("ls /tmp | grep x && key ctrl+s", "gui_input"),
        ("python3 - <<EOF\nclick 1 2\nEOF", "python"),  # heredoc body skipped
        ("frobnicate --all", "other"),
    ],
)
def test_shell_command_category(command, category):
    assert shell_command_category(json.dumps({"command": command})) == category


def test_shell_command_category_bad_arguments():
    assert shell_command_category("{not json") == "invalid_json"
    assert shell_command_category(json.dumps({"command": "  "})) == "no_command"
    assert shell_command_category({"command": "ls"}) == "file_read"


def test_first_call_label():
    assert first_call_label(None) == "none"
    assert first_call_label([]) == "none"
    assert first_call_label([_call("update_plan", plan=[])]) == "update_plan"
    assert first_call_label([_shell("ls"), _call("answer")]) == "shell:file_read"


def test_registered():
    assert Scorer.get("agentic_tool_call_inline") is AgenticToolCallInlineScorer
    assert ScorerMethod.AGENTIC_TOOL_CALL_INLINE.value == "agentic_tool_call_inline"


def _rows(conversation_id: str, replies: list[dict | None]) -> list[dict]:
    """Verbatim client turns whose request k+1 appends ``replies[k]`` (None: a context reset)."""
    messages: list[dict] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    rows = [
        {
            "conversation_id": conversation_id,
            "turn": 1,
            "role": "user",
            "content": "",
            "messages": list(messages),
            "tools": TOOLS,
        }
    ]
    for turn, reply in enumerate(replies, start=2):
        if reply is None:
            messages = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "again"},
            ]
        else:
            messages = messages + [
                {"role": "assistant", "content": None, "tool_calls": reply["calls"]},
                {"role": "tool", "content": "ok", "tool_call_id": "c"},
            ]
        rows.append(
            {
                "conversation_id": conversation_id,
                "turn": turn,
                "role": "user",
                "content": "",
                "messages": list(messages),
                "tools": TOOLS,
            }
        )
    return rows


def _write_report(report_dir: Path, outputs: dict[tuple[str, int], list[dict] | None]):
    """ISSUED for every key; COMPLETE with the given tool calls unless the value is None."""
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "sample_idx_map.json").write_bytes(
        msgspec.json.encode({"performance": {}})
    )
    encoder = msgspec.json.Encoder(enc_hook=EventType.encode_hook)
    with (report_dir / "events.jsonl").open("wb") as f:
        for (conversation_id, turn), calls in outputs.items():
            uuid = f"{conversation_id}-{turn}"
            f.write(
                encoder.encode(
                    EventRecord(
                        event_type=SampleEventType.ISSUED,
                        sample_uuid=uuid,
                        conversation_id=conversation_id,
                        turn=turn,
                    )
                )
                + b"\n"
            )
            if calls is None:
                continue
            f.write(
                encoder.encode(
                    EventRecord(
                        event_type=SampleEventType.COMPLETE,
                        sample_uuid=uuid,
                        conversation_id=conversation_id,
                        turn=turn,
                        data=TextModelOutput(tool_calls=calls),
                    )
                )
                + b"\n"
            )


def test_scores_first_call_label_against_the_recorded_reply(tmp_path):
    dataset = AgenticInferenceDataset(
        pd.DataFrame(
            # a: recorded shell click, then update_plan; turn 3 has no recorded reply
            _rows(
                "a",
                [{"calls": [_shell("click 1 2")]}, {"calls": [_call("update_plan")]}],
            )
            # b: turn 2 starts over (context reset), so turn 1 has no recorded reply
            + _rows("b", [None])
            # c: the recorded reply calls a tool the request does not declare
            + _rows("c", [{"calls": [_call("browser")]}])
        )
    )
    report_dir = tmp_path / "report"
    _write_report(
        report_dir,
        {
            ("a", 1): [_shell("screenshot")],  # same tool, other category: no match
            ("a", 2): [_call("update_plan")],  # match
            ("a", 3): [_shell("ls")],  # unscored
            ("b", 1): [_shell("ls")],  # unscored
            ("c", 1): [_call("browser")],  # unscored
        },
    )

    score, repeats = AgenticToolCallInlineScorer(
        "performance", dataset, report_dir
    ).score()

    assert score == 0.5
    assert repeats == 1
    scores = json.loads((report_dir / "scores.json").read_text())
    assert scores["tool_name_match"] == 1.0
    assert scores["turns"] == {
        "recorded_replies": 3,
        "undeclared_tool": 1,
        "scorable": 2,
        "issued": 2,
        "missing": 0,
        "scored": 2,
        "matched": 1,
    }
    assert scores["labels"]["recorded"] == {"shell:gui_input": 1, "update_plan": 1}
    assert scores["labels"]["model"] == {"shell:gui_observe": 1, "update_plan": 1}


_SCREENSHOT = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
_PLACEHOLDER = {"type": "text", "text": "[Image omitted by context cleaning]"}


def test_continues_history():
    system = {"role": "system", "content": "sys"}
    user = {"role": "user", "content": [{"type": "text", "text": "task"}, _SCREENSHOT]}
    cleaned = {**user, "content": [user["content"][0], _PLACEHOLDER]}
    reply = {"role": "assistant", "content": None, "tool_calls": [_shell("ls")]}
    tool = {"role": "tool", "content": "ok", "tool_call_id": "c"}

    # A screenshot replaced by a placeholder in an earlier message still continues.
    assert continues_history([system, user], [system, cleaned, reply, tool])
    assert not continues_history([system, user], [system, user])
    # A reset: a different system prompt, or another earlier reply.
    assert not continues_history(
        [system, user], [{"role": "system", "content": "summary"}, user, reply, tool]
    )
    other = {**reply, "tool_calls": [_call("update_plan")]}
    assert not continues_history(
        [system, user, reply, tool], [system, user, other, tool, reply]
    )
    assert not continues_history([system, user], [system, reply, reply])


def test_a_longer_request_after_a_context_reset_has_no_recorded_reply(tmp_path):
    rows = _rows("a", [{"calls": [_shell("click 1 2")]}])
    # Turn 3 starts over from a compacted history that happens to be longer than
    # turn 2's request; its assistant message at turn 2's length is not turn 2's reply.
    compacted = [
        {"role": "system", "content": "sys, with a summary of the session"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": None, "tool_calls": [_call("update_plan")]},
        {"role": "tool", "content": "ok", "tool_call_id": "c"},
        {"role": "assistant", "content": None, "tool_calls": [_call("answer")]},
        {"role": "tool", "content": "ok", "tool_call_id": "d"},
    ]
    assert len(compacted) > len(rows[1]["messages"])
    rows.append({**rows[1], "turn": 3, "messages": compacted})
    dataset = AgenticInferenceDataset(pd.DataFrame(rows))
    report_dir = tmp_path / "report"
    _write_report(
        report_dir,
        {("a", 1): [_shell("click 3 4")], ("a", 2): [_call("answer")]},
    )

    score, _ = AgenticToolCallInlineScorer("performance", dataset, report_dir).score()

    assert score == 1.0
    scores = json.loads((report_dir / "scores.json").read_text())
    assert scores["turns"]["recorded_replies"] == 1
    assert scores["turns"]["scored"] == 1


def test_a_cleaned_screenshot_keeps_the_recorded_reply(tmp_path):
    rows = _rows("a", [{"calls": [_shell("click 1 2")]}])
    task = {"type": "text", "text": "task"}
    # Turn 1 sends a screenshot; turn 2 repeats that message with a placeholder.
    rows[0]["messages"][1] = {"role": "user", "content": [task, _SCREENSHOT]}
    rows[1]["messages"][1] = {"role": "user", "content": [task, _PLACEHOLDER]}
    dataset = AgenticInferenceDataset(pd.DataFrame(rows))
    report_dir = tmp_path / "report"
    _write_report(report_dir, {("a", 1): [_shell("click 3 4")]})

    score, _ = AgenticToolCallInlineScorer("performance", dataset, report_dir).score()

    assert score == 1.0
    scores = json.loads((report_dir / "scores.json").read_text())
    assert scores["turns"]["recorded_replies"] == 1


def test_issued_turn_without_output_scores_zero(tmp_path):
    dataset = AgenticInferenceDataset(
        pd.DataFrame(_rows("a", [{"calls": [_shell("click 1 2")]}, {"calls": []}]))
    )
    report_dir = tmp_path / "report"
    _write_report(report_dir, {("a", 1): None, ("a", 2): []})

    score, _ = AgenticToolCallInlineScorer("performance", dataset, report_dir).score()

    # turn 1 issued with no output: 0; turn 2 recorded and model both call nothing: 1
    assert score == 0.5
    scores = json.loads((report_dir / "scores.json").read_text())
    assert scores["turns"]["missing"] == 1
    assert scores["labels"]["recorded"] == {"shell:gui_input": 1, "none": 1}


def test_repeated_trajectories_are_scored_per_repeat(tmp_path):
    dataset = AgenticInferenceDataset(
        pd.DataFrame(_rows("a", [{"calls": [_call("update_plan")]}]))
    )
    report_dir = tmp_path / "report"
    _write_report(
        report_dir,
        {("a", 1): [_call("update_plan")], ("a__repeat_2", 1): [_shell("ls")]},
    )

    score, repeats = AgenticToolCallInlineScorer(
        "performance", dataset, report_dir
    ).score()

    assert score == 0.5
    assert repeats == 2
