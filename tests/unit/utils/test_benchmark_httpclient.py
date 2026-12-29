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

import argparse
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from inference_endpoint.utils import benchmark_httpclient as bh
from inference_endpoint.utils.benchmark_httpclient import (
    BenchmarkStats,
    LiveDisplay,
    MemoryStats,
    SweepResult,
    _compute_derived_stats,
    _fmt_si,
    _linspace_int,
    _make_sweep_result,
    _plot_config,
    _resolve_stream_intervals,
    _stall_pct,
    _wait_for_port_free,
    build_prompt,
    collect_sweep_params,
    generate_sweep_plot,
    get_process_memory,
    int_or_range,
    print_sweep_summary,
)

# ---------------------------------------------------------------------------
# Range parsing
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "spec,expected",
    [
        ("8", [8]),
        ("-1", [-1]),
        ("4:6", [4, 5, 6]),
        ("3:3", [3]),
        ("1:10:3", [1, 4, 7, 10]),
        ("1:9:3", [1, 4, 7, 9]),
        ("1:32::5", [1, 9, 16, 24, 32]),
        ("1:3::5", [1, 2, 3]),
        ("7:9::1", [7]),
        ("-1,2048", [-1, 2048]),
        (" 1, 4 ,", [1, 4]),
    ],
)
def test_int_or_range_parses_spec(spec, expected):
    assert int_or_range(spec) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "spec,message",
    [
        ("x", "Invalid integer in range spec"),
        ("1:x", "Invalid integer in range spec"),
        ("1,x", "Invalid integer in comma-separated list"),
        ("1:x::3", "Invalid integer in linspace spec"),
        ("1:5::x", "Invalid integer in linspace spec"),
        ("5:3", r"Range start \(5\) must be <= stop \(3\)"),
        ("5:3:1", r"Range start \(5\) must be <= stop \(3\)"),
        ("5:3::2", r"Range start \(5\) must be <= stop \(3\)"),
        ("1:5:0", "Step must be positive"),
        ("1:5:-1", "Step must be positive"),
        ("1:5::0", "Number of points must be positive"),
        ("1:2:3:4", "Too many ':'"),
        ("5::3", "start:end::N"),
        ("1:5::2::3", "start:end::N"),
    ],
)
def test_int_or_range_rejects_invalid_spec(spec, message):
    with pytest.raises(argparse.ArgumentTypeError, match=message):
        int_or_range(spec)


@pytest.mark.unit
@pytest.mark.parametrize("spec", [",", " , ", ",,"])
def test_int_or_range_rejects_list_without_values(spec):
    with pytest.raises(argparse.ArgumentTypeError, match="no values"):
        int_or_range(spec)


@pytest.mark.unit
def test_int_or_range_rejects_extra_fields_before_linspace_count():
    with pytest.raises(argparse.ArgumentTypeError, match="start:end::N"):
        int_or_range("1:2:3::4")


@pytest.mark.unit
def test_linspace_includes_both_endpoints_exactly():
    assert _linspace_int(0, 10, 3) == [0, 5, 10]
    assert _linspace_int(100, 101, 2) == [100, 101]


@pytest.mark.unit
def test_collect_sweep_params_keeps_only_multi_valued_params():
    assert collect_sweep_params([1, 2], [64], [10, 20, 30]) == [
        ("num_workers", [1, 2]),
        ("prompt_length", [10, 20, 30]),
    ]
    assert collect_sweep_params([1], [64], [10]) == []


@pytest.mark.unit
def test_collect_sweep_params_sweeps_stream_interval_only_when_given():
    assert collect_sweep_params([1], [64], [10], stream_intervals=[1, 5]) == [
        ("stream_interval", [1, 5])
    ]
    assert collect_sweep_params([1], [64], [10], stream_intervals=[1]) == []


# ---------------------------------------------------------------------------
# Derived statistics
# ---------------------------------------------------------------------------


def _stats(**overrides: Any) -> BenchmarkStats:
    fields: dict[str, Any] = {
        "sent": 1000,
        "received": 900,
        "errors": 50,
        "send_elapsed_ns": 2_000_000_000,
        "total_elapsed_ns": 3_000_000_000,
        "stall_ns": 500_000_000,
        "sse_events_per_response": 5,
    }
    fields.update(overrides)
    return BenchmarkStats(**fields)


@pytest.mark.unit
def test_derived_stats_use_send_window_for_send_rate_and_total_for_recv():
    send_s, total_s, send_rate, recv_rate, sse_rate, outstanding = (
        _compute_derived_stats(_stats())
    )
    assert (send_s, total_s) == (2.0, 3.0)
    assert send_rate == 500.0  # 1000 sent / 2 s
    assert recv_rate == 300.0  # 900 received / 3 s
    assert sse_rate == 1500.0  # 300 resp/s * 5 events
    assert outstanding == 50  # 1000 - 900 - 50


@pytest.mark.unit
def test_derived_stats_are_zero_for_zero_durations():
    zero = _stats(send_elapsed_ns=0, total_elapsed_ns=0)
    assert _compute_derived_stats(zero)[2:5] == (0.0, 0.0, 0.0)
    assert _stall_pct(zero) == 0.0


@pytest.mark.unit
def test_stall_pct_is_share_of_send_window():
    assert _stall_pct(_stats()) == 25.0  # 0.5 s of 2 s


@pytest.mark.unit
def test_sweep_result_bounds_come_from_interval_samples():
    stats = _stats(send_rate_samples=[400.0, 600.0], recv_rate_samples=[200.0, 350.0])
    r = _make_sweep_result({"num_workers": 2}, stats)
    assert r.param_values == {"num_workers": 2}
    assert (r.send_rate, r.recv_rate, r.sse_rate) == (500.0, 300.0, 1500.0)
    assert (r.send_rate_min, r.send_rate_max) == (400.0, 600.0)
    assert (r.recv_rate_min, r.recv_rate_max) == (200.0, 350.0)
    assert (r.sse_rate_min, r.sse_rate_max) == (1000.0, 1750.0)
    assert r.outstanding == 50
    assert r.error_rate == 5.0  # 50 / 1000
    assert r.stall_pct == 25.0


@pytest.mark.unit
def test_sweep_result_bounds_fall_back_to_means_without_samples():
    r = _make_sweep_result({}, _stats())
    assert (r.send_rate_min, r.send_rate_max) == (500.0, 500.0)
    assert (r.recv_rate_min, r.recv_rate_max) == (300.0, 300.0)
    assert (r.sse_rate_min, r.sse_rate_max) == (1500.0, 1500.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    "output_length,fractions,expected",
    [
        (10, [0.0, 0.5, 1.0], [1, 5, 10]),
        (1, [0.0, 0.5, 1.0], [1]),  # all collapse to one event per char
        (3, [0.1], [1]),  # never below 1 char per event
        (7, [1.0, 0.0], [1, 7]),  # sorted
    ],
)
def test_resolve_stream_intervals(output_length, fractions, expected):
    assert _resolve_stream_intervals(output_length, fractions) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "length,expected",
    [(0, ""), (5, "hello"), (12, "hello world "), (14, "hello world he")],
)
def test_build_prompt_has_exact_length(length, expected):
    assert build_prompt(length) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "value,expected",
    [
        (0, "0"),
        (999, "999"),
        (1000, "1K"),
        (1500, "1.5K"),
        (-1500, "-1.5K"),
        (1_000_000, "1.0M"),
        (1_250_000, "1.25M"),
        (2e9, "2.0B"),
        (2.5e9, "2.5B"),
    ],
)
def test_fmt_si(value, expected):
    assert _fmt_si(value) == expected


# ---------------------------------------------------------------------------
# Memory and port helpers
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_process_memory_is_none_for_unknown_pid():
    assert get_process_memory(2**31 - 1) is None


@pytest.mark.unit
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_process_memory_reads_own_rss_from_proc():
    mem = get_process_memory(os.getpid())
    assert mem is not None
    assert mem.pid == os.getpid()
    assert mem.rss_mb > 0


@pytest.mark.unit
def test_wait_for_port_free_returns_at_once_for_free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    start = time.monotonic()
    _wait_for_port_free("127.0.0.1", port, timeout=2.0)
    assert time.monotonic() - start < 1.0


@pytest.mark.unit
def test_wait_for_port_free_gives_up_after_timeout_without_raising():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        start = time.monotonic()
        _wait_for_port_free("127.0.0.1", port, timeout=0.3)
        assert time.monotonic() - start >= 0.3


# ---------------------------------------------------------------------------
# Live display
# ---------------------------------------------------------------------------


class _Clock:
    def __init__(self, t: float = 100.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.mark.unit
def test_live_display_reports_interval_rates_and_records_samples(monkeypatch, capsys):
    clock = _Clock()
    monkeypatch.setattr(bh.time, "monotonic", clock)
    stats = BenchmarkStats(sse_events_per_response=4)
    display = LiveDisplay(stats, streaming=True)

    stats.sent, stats.received, stats.errors = 300, 200, 10
    clock.t += 2.0
    display._print_stats()

    stats.sent, stats.received = 400, 300
    clock.t += 1.0
    display._print_stats()

    assert stats.send_rate_samples == [150.0, 100.0]
    assert stats.recv_rate_samples == [100.0, 100.0]
    first, second = capsys.readouterr().out.splitlines()
    assert "Send/s:       150" in first
    assert "Recv/s:       100" in first
    assert "SSE-pkts/s:       400" in first  # 100 resp/s * 4 events
    assert "InFlight:       90" in first  # 300 - 200 - 10
    assert "InFlight:       90" in second  # 400 - 300 - 10


@pytest.mark.unit
def test_live_display_final_partial_interval_is_not_sampled(monkeypatch, capsys):
    clock = _Clock()
    monkeypatch.setattr(bh.time, "monotonic", clock)
    stats = BenchmarkStats()
    display = LiveDisplay(stats)
    stats.sent = 10
    clock.t += 0.2
    display._print_stats(record_sample=False)
    assert stats.send_rate_samples is None
    assert "SSE-pkts/s" not in capsys.readouterr().out


@pytest.mark.unit
def test_live_display_sums_memory_of_main_and_worker_processes(monkeypatch, capsys):
    mem = {
        os.getpid(): MemoryStats(pid=os.getpid(), rss_mb=100.0, shm_mb=10.0),
        11: MemoryStats(pid=11, rss_mb=20.5, shm_mb=1.0),
        12: MemoryStats(pid=12, rss_mb=30.0, shm_mb=2.0),
    }
    monkeypatch.setattr(bh, "get_process_memory", mem.get)
    display = LiveDisplay(BenchmarkStats(), track_memory=True)
    display.set_worker_pids([11, 12, 13])  # 13 has exited: skipped
    display._print_stats()
    assert "RSS:   150.5MB | SHM:    13.0MB" in capsys.readouterr().out


@pytest.mark.unit
def test_live_display_memory_is_na_without_main_process_stats(monkeypatch, capsys):
    monkeypatch.setattr(bh, "get_process_memory", lambda pid: None)
    LiveDisplay(BenchmarkStats(), track_memory=True)._print_stats()
    assert "Mem: N/A" in capsys.readouterr().out


@pytest.mark.unit
def test_live_display_thread_prints_until_stopped(capsys):
    stats = BenchmarkStats()
    display = LiveDisplay(stats, interval=0.02)
    display.start()
    deadline = time.monotonic() + 5.0
    while not stats.send_rate_samples and time.monotonic() < deadline:
        time.sleep(0.01)
    display.stop()
    assert stats.send_rate_samples  # at least one full interval recorded
    n_samples = len(stats.send_rate_samples)
    n_lines = len(capsys.readouterr().out.splitlines())
    assert n_lines == n_samples + 1  # plus the unsampled final line


# ---------------------------------------------------------------------------
# Sweep summary and plots
# ---------------------------------------------------------------------------


def _result(params: dict[str, int], rate: float, stall: float = 0.0) -> SweepResult:
    return SweepResult(
        param_values=params,
        stats=BenchmarkStats(),
        send_rate=rate,
        recv_rate=rate / 2,
        sse_rate=rate * 3,
        outstanding=7,
        error_rate=1.5,
        stall_pct=stall,
        send_rate_min=rate * 0.9,
        send_rate_max=rate * 1.1,
        recv_rate_min=rate * 0.4,
        recv_rate_max=rate * 0.6,
        sse_rate_min=rate * 2,
        sse_rate_max=rate * 4,
    )


@pytest.mark.unit
def test_sweep_summary_prints_one_row_per_result(capsys):
    results = [
        _result({"num_workers": 1, "prompt_length": 32}, 12_000),
        _result({"num_workers": 2, "prompt_length": 32}, 24_000, stall=3.25),
    ]
    print_sweep_summary(["num_workers", "prompt_length"], results)
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if line.rstrip().endswith("1.5%")]
    assert len(rows) == 2
    cells = [c.strip() for c in rows[1].split("|")]
    assert cells == ["2", "32", "24,000", "12,000", "7", "3.2%", "1.5%"]
    assert "SSE-pkts/s" not in out


@pytest.mark.unit
def test_sweep_summary_adds_sse_column_when_streaming(capsys):
    print_sweep_summary(["num_workers"], [_result({"num_workers": 4}, 1000)], True)
    out = capsys.readouterr().out
    assert "SSE-pkts/s" in out
    row = next(line for line in out.splitlines() if line.rstrip().endswith("1.5%"))
    assert [c.strip() for c in row.split("|")][3] == "3,000"


def _plot_args(streaming: bool = False, pin: bool = True, **extra):
    ns = argparse.Namespace(
        duration=1.0,
        max_concurrency=64,
        streaming=streaming,
        stream_interval=[1],
        pin=pin,
        _stream_interval_pcts=None,
    )
    for k, v in extra.items():
        setattr(ns, k, v)
    return ns


@pytest.mark.unit
def test_plot_config_lists_only_non_default_flags():
    assert _plot_config(_plot_args()) == ["duration=1.0", "max_concurrency=64"]
    assert _plot_config(_plot_args(streaming=True, pin=False, stream_interval=[8])) == [
        "duration=1.0",
        "max_concurrency=64",
        "streaming=True",
        "stream_interval=8",
        "pin=False",
    ]
    # Auto stream intervals are swept, so no single value is reported.
    pct_args = _plot_args(streaming=True, stream_interval=[8])
    pct_args._stream_interval_pcts = [0.0, 1.0]
    assert "stream_interval=8" not in _plot_config(pct_args)


def _sweep_results(sweeps: list[tuple[str, list[int]]], stall: float):
    names = [n for n, _ in sweeps]
    grids: list[dict[str, int]] = [{}]
    for name, values in sweeps:
        grids = [{**g, name: v} for g in grids for v in values]
    return names, [
        _result(g, 1000.0 + 10 * sum(g.values()), stall=stall) for g in grids
    ]


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.mark.unit
@pytest.mark.parametrize(
    "sweeps,streaming,stall",
    [
        ([("num_workers", [1, 2, 4])], False, 0.0),
        ([("prompt_length", [8, 16]), ("num_workers", [1, 2])], True, 5.0),
        (
            [
                ("num_workers", [1, 2]),
                ("prompt_length", [1, 2, 3, 4, 5, 6, 7]),  # > 6 lines: colormap
                ("max_connections", [8, 16]),
            ],
            False,
            0.0,
        ),
        (
            [
                ("num_workers", [1, 2]),
                ("prompt_length", [10, 1000]),
                ("max_connections", [8, 16]),
                ("stream_interval", [1, 5]),
            ],
            True,
            0.0,
        ),
    ],
    ids=["1-param", "2-params-stall", "3-params-cmap", "4-params"],
)
def test_sweep_plot_writes_png_for_each_layout(
    capsys, tmp_path, sweeps, streaming, stall
):
    _, results = _sweep_results(sweeps, stall)
    generate_sweep_plot(
        sweeps, results, _plot_args(streaming=streaming, output_dir=tmp_path)
    )
    line = next(
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("Plot saved to: ")
    )
    path = Path(line.removeprefix("Plot saved to: "))
    assert path.parent == tmp_path.resolve()
    assert path.read_bytes().startswith(_PNG_MAGIC)


@pytest.mark.unit
def test_sweep_plot_avoids_existing_files_and_symlinks(tmp_path, capsys):
    output_dir = tmp_path / "nested" / "plots"
    sweeps = [("num_workers", [1, 2])]
    _, results = _sweep_results(sweeps, 0.0)
    args = _plot_args(output_dir=output_dir)
    generate_sweep_plot(sweeps, results, args)
    first = Path(capsys.readouterr().out.strip().removeprefix("Plot saved to: "))
    original = first.read_bytes()
    target = tmp_path / "target"
    target.write_bytes(b"do not overwrite")
    first.with_name(first.stem + "_1.png").symlink_to(target)
    generate_sweep_plot(sweeps, results, args)
    second = Path(capsys.readouterr().out.strip().removeprefix("Plot saved to: "))
    assert second.name == first.stem + "_2.png"
    assert first.read_bytes() == original
    assert target.read_bytes() == b"do not overwrite"
    assert second.read_bytes().startswith(_PNG_MAGIC)
    dangling = first.with_name(first.stem + "_3.png")
    dangling.symlink_to(tmp_path / "missing-target")
    generate_sweep_plot(sweeps, results, args)
    third = Path(capsys.readouterr().out.strip().removeprefix("Plot saved to: "))
    assert third.name == first.stem + "_4.png"
    assert dangling.is_symlink()
    assert not (tmp_path / "missing-target").exists()


@pytest.mark.unit
def test_sweep_plot_reports_directory_errors(tmp_path, capsys):
    output_dir = tmp_path / "not-a-directory"
    output_dir.write_text("keep")
    sweeps = [("num_workers", [1, 2])]
    _, results = _sweep_results(sweeps, 0.0)
    with pytest.raises(FileExistsError):
        generate_sweep_plot(sweeps, results, _plot_args(output_dir=output_dir))
    assert "Plot saved to" not in capsys.readouterr().out
    assert output_dir.read_text() == "keep"


@pytest.mark.unit
def test_sweep_plot_defaults_to_cwd(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    sweeps = [("num_workers", [1, 2])]
    _, results = _sweep_results(sweeps, 0.0)
    generate_sweep_plot(sweeps, results, _plot_args())
    path = Path(capsys.readouterr().out.strip().removeprefix("Plot saved to: "))
    assert path.parent == tmp_path.resolve()
    assert path.read_bytes().startswith(_PNG_MAGIC)


@pytest.mark.unit
def test_sweep_plot_is_skipped_without_matplotlib(monkeypatch, capsys):
    monkeypatch.setattr(bh, "plt", None)
    sweeps = [("num_workers", [1, 2])]
    _, results = _sweep_results(sweeps, 0.0)
    generate_sweep_plot(sweeps, results, _plot_args())
    out = capsys.readouterr().out
    assert "Matplotlib not installed" in out
    assert "Plot saved to" not in out


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


class _FakeServer:
    """Records the lifecycle main() drives; never binds a port."""

    instances: list["_FakeServer"] = []

    def __init__(self, *, host: str, port: int, num_workers: int):
        self.host, self.port, self.num_workers = host, port, num_workers
        self.url = f"http://{host}:{port}"
        self.started = self.stopped = False
        _FakeServer.instances.append(self)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


@pytest.fixture
def run_main(monkeypatch):
    """Run main() with argv, capturing which runner it picks and with what.

    Process-global side effects (GC thresholds, the event-loop policy and
    signal handlers) are neutralized; argument handling stays real.
    """
    calls: list[tuple[str, tuple]] = []
    _FakeServer.instances = []
    monkeypatch.setattr(bh.gc, "set_threshold", lambda *a: None)
    monkeypatch.setattr(bh.uvloop, "install", lambda: None)
    monkeypatch.setattr(bh.signal, "signal", lambda *a: None)
    monkeypatch.setattr(bh, "MaxThroughputServer", _FakeServer)
    monkeypatch.setattr(bh, "run_single", lambda *a: calls.append(("single", a)))
    monkeypatch.setattr(bh, "run_sweep", lambda *a: calls.append(("sweep", a)))

    def _run(*argv: str):
        calls.clear()
        monkeypatch.setattr(sys, "argv", ["benchmark_httpclient", *argv])
        bh.main()
        assert len(calls) == 1
        return calls[0]

    return _run


@pytest.mark.unit
def test_main_runs_single_benchmark_against_external_endpoint(run_main):
    kind, (args, endpoint, server) = run_main("--endpoint", "http://h:1/v1")
    assert kind == "single"
    assert (endpoint, server) == ("http://h:1/v1", None)
    assert args.prompt_length == [1000]  # documented default
    assert args.workers == [-1]
    assert args.send_batch == 32
    assert _FakeServer.instances == []


@pytest.mark.unit
def test_main_sweeps_ranged_params(run_main):
    kind, (args, sweeps, endpoint, server) = run_main(
        "--endpoint", "http://h:1/v1", "-w", "2:4", "-c", "-1,2048"
    )
    assert kind == "sweep"
    assert args.output_dir == Path(".")
    assert sweeps == [("num_workers", [2, 3, 4]), ("max_connections", [-1, 2048])]


@pytest.mark.unit
def test_main_accepts_output_dir(run_main, tmp_path):
    output_dir = tmp_path / "my plots"
    kind, (args, _, _, _) = run_main(
        "--endpoint", "http://h:1/v1", "-w", "1,2", "--output-dir", str(output_dir)
    )
    assert kind == "sweep"
    assert args.output_dir == output_dir


@pytest.mark.unit
def test_main_sweeps_stream_interval_only_when_streaming(run_main):
    _, (_, sweeps, _, _) = run_main(
        "--endpoint", "http://h:1/v1", "--stream", "--stream-interval", "1,8"
    )
    assert sweeps == [("stream_interval", [1, 8])]
    kind, _ = run_main("--endpoint", "http://h:1/v1", "--stream-interval", "1,8")
    assert kind == "single"


@pytest.mark.unit
def test_main_full_preset_fills_only_unset_params(run_main):
    kind, (args, sweeps, _, _) = run_main(
        "--endpoint", "http://h:1/v1", "--full", "-w", "3"
    )
    assert kind == "sweep"
    assert args.workers == [3]
    assert [name for name, _ in sweeps] == ["prompt_length"]
    assert args._stream_interval_pcts is None  # non-streaming


@pytest.mark.unit
def test_main_full_streaming_resolves_stream_intervals_per_prompt(run_main):
    _, (args, sweeps, _, _) = run_main(
        "--endpoint", "http://h:1/v1", "--full", "--stream"
    )
    assert args._stream_interval_pcts == [0.0, 0.5, 1.0]
    # Derived from prompt_length inside run_sweep, not a static dimension.
    assert [name for name, _ in sweeps] == ["num_workers", "prompt_length"]


@pytest.mark.unit
def test_main_launches_local_server_and_stops_it_on_failure(monkeypatch, run_main):
    def boom(*a):
        raise RuntimeError("benchmark failed")

    monkeypatch.setattr(bh, "run_single", boom)
    with pytest.raises(RuntimeError, match="benchmark failed"):
        run_main("--server-workers", "2")
    (server,) = _FakeServer.instances
    assert (server.port, server.num_workers) == (12345, 2)
    assert server.started and server.stopped


@pytest.mark.unit
def test_main_points_runner_at_local_server_chat_endpoint(run_main):
    _, (_, endpoint, server) = run_main()
    assert endpoint == "http://127.0.0.1:12345/v1/chat/completions"
    assert server is _FakeServer.instances[0]
    assert server.stopped
