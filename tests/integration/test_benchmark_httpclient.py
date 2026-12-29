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

"""Integration tests: the HTTP client benchmark utility against a real stub server."""

import argparse
import json
import re
import socket
import urllib.request
from pathlib import Path

import pytest
from inference_endpoint.testing.max_throughput_server import MaxThroughputServer
from inference_endpoint.utils.benchmark_httpclient import (
    _restart_server,
    run_benchmark,
    run_single,
    run_sweep,
)

from tests.test_helpers import parse_sse_frames


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    # Shared to pay the worker start-up once; every test reconfigures the
    # payload (via _restart_server or the code under test) before relying on it.
    # A fixed port, as main() uses: with port=0 the stub moves to a new port
    # on every restart, which would strand the benchmark's endpoint URL.
    srv = MaxThroughputServer(
        host="127.0.0.1", port=_free_port(), output_length=8, num_workers=1, quiet=True
    )
    srv.start()
    yield srv
    srv.stop()


def _chat(srv: MaxThroughputServer, stream: bool) -> bytes:
    req = urllib.request.Request(
        f"{srv.url}/v1/chat/completions",
        data=json.dumps({"stream": stream}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.read()


def _find(pattern: str, out: str) -> str:
    """First group of *pattern* in the captured output; fails if absent."""
    match = re.search(pattern, out)
    assert match is not None, f"{pattern!r} not in output"
    return match[1]


def _args(**overrides) -> argparse.Namespace:
    ns = argparse.Namespace(
        duration=0.3,
        workers=[1],
        max_connections=[4],
        prompt_length=[8],
        stream_interval=[1],
        streaming=False,
        track_memory=False,
        max_concurrency=16,
        send_batch=4,
        pin=False,
        _stream_interval_pcts=None,
    )
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


@pytest.mark.integration
def test_run_benchmark_completes_every_request_within_concurrency_cap(server):
    _restart_server(server, 12, stream=False)
    stats = run_benchmark(
        endpoint_url=f"{server.url}/v1/chat/completions",
        duration=0.5,
        num_workers=1,
        max_connections=4,
        prompt="hello",
        track_memory=False,
        max_concurrency=8,
        send_batch=4,
        max_total_time=10.0,
    )
    assert stats.sent > 0
    assert stats.received == stats.sent
    assert stats.errors == 0
    assert 0 < stats.peak_inflight <= 8
    assert stats.send_elapsed_ns >= 500_000_000
    assert stats.total_elapsed_ns >= stats.send_elapsed_ns


@pytest.mark.integration
def test_run_benchmark_counts_refused_requests_as_errors():
    stats = run_benchmark(
        endpoint_url=f"http://127.0.0.1:{_free_port()}/v1/chat/completions",
        duration=0.3,
        num_workers=1,
        max_connections=4,
        prompt="hello",
        track_memory=False,
        max_concurrency=8,
        send_batch=4,
        max_total_time=10.0,
    )
    assert stats.sent > 0
    assert stats.errors == stats.sent
    assert stats.received == 0


@pytest.mark.integration
def test_restart_server_serves_new_payload_on_same_port(server):
    url = server.url
    _restart_server(server, 20, stream=False)
    assert server.url == url
    body = json.loads(_chat(server, stream=False))
    assert body["choices"][0]["message"]["content"] == "x" * 20

    _restart_server(server, 9, stream=True, stream_interval=3)
    frames = parse_sse_frames(_chat(server, stream=True))
    contents = [f["choices"][0]["delta"].get("content") for f in frames[:3]]
    assert contents == ["xxx", "xxx", "xxx"]


@pytest.mark.integration
def test_run_single_reports_all_requests_completed(server, capsys):
    run_single(_args(), f"{server.url}/v1/chat/completions", server)
    out = capsys.readouterr().out
    sent = int(_find(r"Total Sent:\s+([\d,]+)", out).replace(",", ""))
    recv = int(_find(r"Total Recv:\s+([\d,]+)", out).replace(",", ""))
    assert sent > 0
    assert recv == sent
    assert "did not complete" not in out
    # run_single reconfigures the stub for the requested prompt length.
    assert (
        len(json.loads(_chat(server, False))["choices"][0]["message"]["content"]) == 8
    )


def _summary_rows(out: str) -> list[list[str]]:
    """Data rows of the sweep summary table, split into cells."""
    rows = []
    for line in out.split("Sweep Summary")[1].splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 1 and cells[0].replace(",", "").isdigit():
            rows.append(cells)
    return rows


def _saved_plot(out: str) -> Path:
    return Path(_find(r"Plot saved to: (\S+)", out))


@pytest.mark.integration
def test_run_sweep_runs_each_combination_and_restarts_server(server, capsys, tmp_path):
    args = _args(prompt_length=[8, 16], output_dir=tmp_path / "plots")
    run_sweep(
        args,
        [("prompt_length", [8, 16])],
        f"{server.url}/v1/chat/completions",
        server,
    )
    out = capsys.readouterr().out
    plot = _saved_plot(out)
    try:
        assert "Sweep 1/2: prompt_length=8" in out
        assert "Sweep 2/2: prompt_length=16" in out
        rows = _summary_rows(out)
        assert [r[0] for r in rows] == ["8", "16"]
        assert all(r[-1] == "0.0%" for r in rows)  # no errors
        assert all(int(r[1].replace(",", "")) > 0 for r in rows)  # send rate
        assert plot.read_bytes().startswith(b"\x89PNG")
        assert plot.parent == (tmp_path / "plots").resolve()
    finally:
        plot.unlink(missing_ok=True)
    # The stub was left serving the last combination's payload.
    assert (
        len(json.loads(_chat(server, False))["choices"][0]["message"]["content"]) == 16
    )


@pytest.mark.integration
def test_run_sweep_streaming_resolves_intervals_from_prompt_length(
    server, capsys, tmp_path
):
    args = _args(
        streaming=True,
        prompt_length=[4],
        _stream_interval_pcts=[0.0, 1.0],
        output_dir=tmp_path,
    )
    run_sweep(args, [], f"{server.url}/v1/chat/completions", server)
    out = capsys.readouterr().out
    plot = _saved_plot(out)
    try:
        assert "Total: 2 iterations" in out
        assert "Sweep 1/2: stream_interval=1" in out
        assert "Sweep 2/2: stream_interval=4" in out
        rows = _summary_rows(out)
        assert [r[0] for r in rows] == ["1", "4"]
        assert all(r[-1] == "0.0%" for r in rows)
    finally:
        plot.unlink(missing_ok=True)
