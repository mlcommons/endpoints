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

"""Inline tool-call match of a verbatim agent replay (example 12's ``h_cua_perf``).

Every client turn of a verbatim replay carries the whole recorded request
(``messages``), so the recorded reply to turn ``k`` is the assistant message that
turn ``k + 1``'s request appends right after turn ``k``'s messages, when that
request continues turn ``k``'s history (:func:`continues_history`). The scorer
compares the first tool call of the model's reply with the first call of that
recorded reply: the tool name and, for ``shell``, the category of the command
(:func:`shell_command_category`).
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from typing import Any

from ..dataset_manager.agentic_inference_dataset import AgenticInferenceDataset
from .scoring import AgenticInferenceInlineScorer

logger = logging.getLogger(__name__)

# Shell command categories, by the first word of each piece of a command. The
# words are the GUI helpers of the recorded agent's desktop shell and common
# Unix commands.
_GUI_INPUT = frozenset(
    {
        "click", "double_click", "doubleclick", "triple_click", "tripleclick",
        "right_click", "rightclick", "middle_click", "drag", "move", "mousemove",
        "scroll", "key", "keys", "hotkey", "text", "type", "typewrite", "press",
        "mouse_down", "mouse_up", "copy", "paste", "clip", "xclip",
    }
)  # fmt: skip
_GUI_OBSERVE = frozenset({"screenshot", "zoom", "capture", "show", "coords"})
_WINDOW = frozenset(
    {
        "focus", "wmctrl", "xdotool", "activate", "close_window", "maximize",
        "minimize", "windows",
    }
)  # fmt: skip
_APP_LAUNCH = frozenset(
    {
        "code", "libreoffice", "soffice", "gimp", "vlc", "thunderbird",
        "google-chrome", "chrome", "chromium", "firefox", "xdg-open", "nautilus",
        "gnome-terminal", "gedit", "evince", "eog", "okular", "gnome-text-editor",
    }
)  # fmt: skip
_FILE_READ = frozenset(
    {
        "ls", "cat", "head", "tail", "find", "grep", "egrep", "rg", "stat", "file",
        "wc", "tree", "du", "df", "less", "more", "which", "whoami", "id", "pwd",
        "ps", "pgrep", "env", "printenv", "diff", "cmp", "md5sum", "sha256sum",
        "xxd", "od", "strings", "zipinfo", "sqlite3", "jq", "xmllint", "pdftotext",
        "exiftool", "identify", "ffprobe", "readlink", "realpath", "test", "[",
    }
)  # fmt: skip
_FILE_WRITE = frozenset(
    {
        "cp", "mv", "rm", "mkdir", "touch", "tee", "sed", "awk", "chmod", "chown",
        "ln", "tar", "zip", "unzip", "gzip", "gunzip", "convert", "ffmpeg",
        "truncate", "install", "rsync", "patch", "dd", "perl",
    }
)  # fmt: skip
_SYSTEM = frozenset(
    {
        "apt", "apt-get", "pip", "pip3", "sudo", "systemctl", "gsettings", "dconf",
        "xrandr", "timedatectl", "kill", "pkill", "killall", "crontab",
        "update-alternatives", "git", "curl", "wget", "npm", "node", "docker",
        "make", "gcc",
    }
)  # fmt: skip
_WAIT = frozenset({"sleep", "wait"})
# Leading words skipped before the word that names a piece of a command.
_SKIPPED_WORDS = frozenset(
    {"timeout", "nohup", "env", "exec", "then", "do", "if", "else", "fi", "done",
     "{", "}", "!"}
)  # fmt: skip
_LEADING_CD_RE = re.compile(r"^\s*(cd\s+[^;&|]+(&&|;)\s*)+")
_HEREDOC_RE = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?.*?\n\1\s*$", re.S | re.M)
_PIECE_SEPARATOR_RE = re.compile(r"&&|\|\||;|\||\n")
_ENV_ASSIGNMENT_RE = re.compile(r"^\w+=")
_WRITE_REDIRECT_RE = re.compile(r"(^|[^2&])>{1,2}\s*[^&\s]")


def _command_words(command: str) -> list[str]:
    """The word that names each piece of ``command`` (``a && b | c`` -> ``[a, b, c]``)."""
    command = _LEADING_CD_RE.sub("", command)
    body = _HEREDOC_RE.sub("<<HEREDOC", command)
    words: list[str] = []
    for piece in _PIECE_SEPARATOR_RE.split(body):
        piece = piece.strip().lstrip("(").strip()
        if not piece:
            continue
        tokens = piece.split()
        while tokens and (
            _ENV_ASSIGNMENT_RE.match(tokens[0]) or tokens[0] in _SKIPPED_WORDS
        ):
            tokens = tokens[1:]
            if tokens and tokens[0].replace(".", "").isdigit():  # timeout 30 cmd
                tokens = tokens[1:]
        if tokens:
            words.append(tokens[0].rsplit("/", 1)[-1])
    return words


def _word_category(word: str) -> str:
    if word in _GUI_INPUT:
        return "gui_input"
    if word in _GUI_OBSERVE:
        return "gui_observe"
    if word in _WINDOW:
        return "window"
    if word in _APP_LAUNCH:
        return "app_launch"
    if word.startswith("python"):
        return "python"
    if word in _WAIT:
        return "wait"
    if word in _SYSTEM:
        return "system"
    if word in _FILE_WRITE:
        return "file_write"
    if word in _FILE_READ:
        return "file_read"
    if word in ("echo", "printf"):
        return "echo"
    return "other"


def shell_command_category(arguments: Any) -> str:
    """Category of a ``shell`` tool call, from its ``command`` argument.

    The command is split into pieces on ``&&``, ``||``, ``;``, ``|`` and line
    breaks (after any leading ``cd``; heredoc bodies are skipped), each piece is
    named by its first word, and the command takes the first category, in this
    order, that any piece falls in: ``gui_input``, ``app_launch``, ``window``,
    ``python``, ``system``, ``file_write`` (including a ``>`` redirection of
    ``echo`` or ``cat``), ``file_read`` (including ``echo``), ``gui_observe``,
    ``wait`` (when that is all the command does), else ``other``. A call whose
    arguments are not a JSON object is ``invalid_json``; one with no command is
    ``no_command``.

    Example:
        ``{"command": "cd /tmp && click 10 20 && sleep 1 && screenshot"}`` is
        ``gui_input``; ``{"command": "screenshot"}`` is ``gui_observe``.
    """
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
    except json.JSONDecodeError:
        return "invalid_json"
    command = args.get("command") if isinstance(args, dict) else None
    if not isinstance(command, str) or not command.strip():
        return "no_command"
    words = _command_words(command)
    categories = [_word_category(w) for w in words]
    found = set(categories) - {"wait"}
    redirect_write = bool(
        _WRITE_REDIRECT_RE.search(re.sub(r"<<.*", "", command, flags=re.S))
    )
    for category in ("gui_input", "app_launch", "window", "python", "system"):
        if category in found:
            return category
    if (
        "file_write" in found
        or (redirect_write and "echo" in found)
        or (redirect_write and "file_read" in found and "cat" in words)
    ):
        return "file_write"
    if "file_read" in found or "echo" in found:
        return "file_read"
    if "gui_observe" in found:
        return "gui_observe"
    if categories and all(c == "wait" for c in categories):
        return "wait"
    return "other"


def _tool_name(tool_call: Any) -> str | None:
    if not isinstance(tool_call, dict):
        return None
    fn = tool_call.get("function")
    if isinstance(fn, dict):
        name = fn.get("name")
        return name if isinstance(name, str) else None
    return None


def first_call_label(tool_calls: Any) -> str:
    """Label of a reply by its first tool call: ``none``, the tool name, or ``shell:<category>``.

    Example:
        A reply whose first call is ``shell`` with ``{"command": "ls -la"}``
        is ``shell:file_read``; one whose first call is ``update_plan`` is
        ``update_plan``; a reply with no tool call is ``none``.
    """
    if not isinstance(tool_calls, list | tuple) or not tool_calls:
        return "none"
    first = tool_calls[0]
    name = _tool_name(first)
    if name is None:
        return "none"
    if name == "shell":
        return "shell:" + shell_command_category(first["function"].get("arguments"))
    return name


def _declared_tools(row: dict[str, Any]) -> set[str] | None:
    """Names of the tools the request declares, or ``None`` when it declares none."""
    tools = row.get("tools")
    if not isinstance(tools, list | tuple) or not tools:
        return None
    names = {_tool_name(t) for t in tools}
    names.discard(None)
    return {n for n in names if n is not None} or None


def continues_history(messages: Any, next_messages: Any) -> bool:
    """Whether the next request repeats ``messages`` and adds to them (no context reset).

    Each of ``messages`` must reappear at the same position in ``next_messages``
    with the same role, and system and assistant messages must be equal. User and
    tool messages may differ, because the recording agent replaces older
    screenshots in them with a text placeholder as the session goes on.

    Example:
        ``[system, user(screenshot)]`` followed by ``[system, user(placeholder),
        assistant, tool]`` continues; followed by ``[other system, user,
        assistant, tool]`` (a reset whose new history is longer) does not.
    """
    if not isinstance(messages, list | tuple) or not isinstance(
        next_messages, list | tuple
    ):
        return False
    if len(next_messages) <= len(messages):
        return False
    for old, new in zip(messages, next_messages, strict=False):
        if not isinstance(old, dict) or not isinstance(new, dict):
            return False
        role = old.get("role")
        if new.get("role") != role:
            return False
        if role not in ("user", "tool") and old != new:
            return False
    return True


class AgenticToolCallInlineScorer(
    AgenticInferenceInlineScorer, scorer_id="agentic_tool_call_inline"
):
    """Inline accuracy of a verbatim agent replay: first tool call vs the recorded reply.

    For each issued client turn whose recorded reply can be read off the dataset
    (see the module docstring), the turn scores 1 when the model's first tool
    call has the same label as the recorded reply's (:func:`first_call_label`),
    else 0; an issued turn with no model output scores 0. A turn is not scored
    when it is the last of its conversation, when the next turn's request does
    not continue its messages (a context reset, :func:`continues_history`), or
    when the recorded reply calls
    a tool the request does not declare. The score is the mean over scored
    turns; ``scores.json`` also carries the tool-name-only match and the label
    counts.
    """

    def _expected_assistant_turns(self) -> dict[tuple[str, int], dict[str, Any]]:
        """Recorded replies keyed by ``(conversation_id, client turn)``.

        Example:
            Turn 1 with messages ``[system, user]`` followed by turn 2 with
            ``[system, user, assistant(tool_calls=[...]), tool]`` gives
            ``expected[(conv, 1)]["tool_calls"]`` = that assistant message's calls.
        """
        assert isinstance(self.dataset, AgenticInferenceDataset)
        assert self.dataset.dataframe is not None
        rows_by_conversation: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.dataset.dataframe.to_dict("records"):
            if row.get("role") not in ("user", "tool"):
                continue
            if not isinstance(row.get("messages"), list | tuple):
                continue
            rows_by_conversation[str(row.get("conversation_id"))].append(row)

        expected: dict[tuple[str, int], dict[str, Any]] = {}
        for conversation_id, rows in rows_by_conversation.items():
            rows.sort(key=lambda r: int(r.get("turn") or 0))
            for row, next_row in zip(rows, rows[1:], strict=False):
                messages, next_messages = row["messages"], next_row["messages"]
                if not continues_history(messages, next_messages):
                    continue
                reply = next_messages[len(messages)]
                if not isinstance(reply, dict) or reply.get("role") != "assistant":
                    continue
                turn = int(row.get("turn") or 0)
                expected[(conversation_id, turn)] = {
                    "tool_calls": reply.get("tool_calls"),
                    "_declared_tools": _declared_tools(row),
                    "_assistant_turn": turn,
                }
        return expected

    def score(self) -> tuple[float | None, int]:
        """Score the replay; writes ``scores.json`` and returns (score, repeats)."""
        if not isinstance(self.dataset, AgenticInferenceDataset):
            raise TypeError(
                "AgenticToolCallInlineScorer requires an AgenticInferenceDataset"
            )
        assert (
            self.dataset.dataframe is not None
        ), f"Dataset {self.dataset} has no dataframe loaded"

        expected = self._expected_assistant_turns()
        scorable: dict[tuple[str, int], str] = {}
        n_undeclared = 0
        for key, reply in expected.items():
            declared = reply["_declared_tools"]
            calls = reply.get("tool_calls") or []
            if declared is not None and any(
                _tool_name(c) not in declared for c in calls
            ):
                n_undeclared += 1
                continue
            scorable[key] = first_call_label(calls)

        issued_turns, model_turns = self._issued_and_completed_model_turns(
            set(scorable)
        )
        issued_repeats = sorted({key[1] for key in issued_turns})

        n_scored = n_label_match = n_name_match = n_missing = 0
        recorded_labels: Counter[str] = Counter()
        model_labels: Counter[str] = Counter()
        for conversation_id, repeat_id, turn in sorted(issued_turns):
            want = scorable[(conversation_id, turn)]
            model = model_turns.get((conversation_id, repeat_id, turn))
            if model is None:
                n_missing += 1
                got = "missing"
            else:
                got = first_call_label(model.get("tool_calls"))
            n_scored += 1
            n_label_match += got == want
            n_name_match += got.split(":", 1)[0] == want.split(":", 1)[0]
            recorded_labels[want] += 1
            model_labels[got] += 1

        final_score = round(n_label_match / n_scored, 4) if n_scored else None
        result: dict[str, Any] = {
            "score": final_score,
            "tool_name_match": (
                round(n_name_match / n_scored, 4) if n_scored else None
            ),
            "turns": {
                "recorded_replies": len(expected),
                "undeclared_tool": n_undeclared,
                "scorable": len(scorable),
                "issued": len(issued_turns),
                "missing": n_missing,
                "scored": n_scored,
                "matched": n_label_match,
            },
            "labels": {
                "recorded": dict(recorded_labels.most_common()),
                "model": dict(model_labels.most_common()),
            },
        }
        out_path = self.report_dir / self.scores_filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        logger.info(
            "Tool-call match %s over %d turns (tool name only %s)",
            final_score,
            n_scored,
            result["tool_name_match"],
        )
        return final_score, len(issued_repeats)
