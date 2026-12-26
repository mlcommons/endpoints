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

"""Integration test: full accuracy scoring pipeline with echo server.

The echo server returns the user message content unchanged. We create a
dataset where some prompts match their ground_truth (correct) and some
don't (incorrect), then verify the scorer produces the expected accuracy.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import msgspec.json
import pandas as pd
import psutil
import pytest
import yaml
from inference_endpoint.commands.benchmark.execute import run_benchmark
from inference_endpoint.config.schema import (
    AccuracyConfig,
    BenchmarkConfig,
    DatasetType,
    EndpointConfig,
    LoadPattern,
    LoadPatternType,
    ModelParams,
    Settings,
    StreamingMode,
    TestMode,
    TestType,
)
from inference_endpoint.config.schema import Dataset as DatasetConfig
from inference_endpoint.endpoint_client.config import HTTPClientConfig


def _create_accuracy_dataset(tmp_path: Path) -> Path:
    """Create a CSV dataset with some correct and some incorrect ground truths.

    The echo server returns the prompt verbatim. So:
    - If ground_truth == prompt → score 1.0 (correct)
    - If ground_truth != prompt → score 0.0 (incorrect)

    Dataset: 5 samples, 3 correct + 2 incorrect = 60% accuracy.
    """
    data = {
        "prompt": [
            "alpha",  # correct: echo returns "alpha", ground_truth is "alpha"
            "beta",  # correct
            "gamma",  # correct
            "What is the answer?",  # INCORRECT: echo returns prompt, ground_truth is "42"
            "Tell me a joke",  # INCORRECT: echo returns prompt, ground_truth is "knock knock"
        ],
        "ground_truth": [
            "alpha",
            "beta",
            "gamma",
            "42",
            "knock knock",
        ],
    }
    df = pd.DataFrame(data)
    csv_path = tmp_path / "accuracy_dataset.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def _create_perf_dataset(tmp_path: Path) -> Path:
    """Create a minimal perf dataset (CSV with prompt column)."""
    data = {"prompt": ["hello"] * 3}
    df = pd.DataFrame(data)
    csv_path = tmp_path / "perf_dataset.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


@pytest.mark.integration
class TestAccuracyPipeline:
    def test_accuracy_scoring_with_echo_server(
        self, mock_http_echo_server, tmp_path, caplog
    ):
        """Full end-to-end: perf phase + accuracy phase + scoring.

        Expected: 3/5 correct = 60% accuracy (0.6 score).
        """
        perf_path = _create_perf_dataset(tmp_path)
        acc_path = _create_accuracy_dataset(tmp_path)

        report_dir = tmp_path / "report"
        config = BenchmarkConfig(
            type=TestType.OFFLINE,
            endpoint_config=EndpointConfig(endpoints=[mock_http_echo_server.url]),
            model_params=ModelParams(name="echo-server", streaming=StreamingMode.OFF),
            datasets=[
                DatasetConfig(
                    path=str(perf_path),
                    type=DatasetType.PERFORMANCE,
                ),
                DatasetConfig(
                    name="echo_accuracy",
                    path=str(acc_path),
                    type=DatasetType.ACCURACY,
                    accuracy_config=AccuracyConfig(
                        eval_method="string_match",
                        ground_truth="ground_truth",
                        extractor="identity_extractor",
                    ),
                ),
            ],
            settings=Settings(
                load_pattern=LoadPattern(type=LoadPatternType.MAX_THROUGHPUT),
                client=HTTPClientConfig(
                    num_workers=1, warmup_connections=0, max_connections=10
                ),
            ),
            report_dir=str(report_dir),
        )

        with caplog.at_level("INFO"):
            run_benchmark(config, TestMode.BOTH)

        # Verify scoring artifacts were written
        assert (report_dir / "sample_idx_map.json").exists()
        assert (report_dir / "events.jsonl").exists()

        # Verify sample_idx_map has both phases
        with (report_dir / "sample_idx_map.json").open("rb") as f:
            idx_map = msgspec.json.decode(f.read())
        assert "performance" in idx_map
        assert "echo_accuracy" in idx_map
        assert len(idx_map["echo_accuracy"]) == 5  # 5 accuracy samples

        # Verify events.jsonl has COMPLETE events (EventRecord format: "sample.complete")
        events_path = report_dir / "events.jsonl"
        with events_path.open() as f:
            events = [msgspec.json.decode(line.strip()) for line in f if line.strip()]
        complete_events = [
            e for e in events if e.get("event_type") == "sample.complete"
        ]
        # Should have both perf (3) and accuracy (5) completions
        assert len(complete_events) == 8

        # Verify the accuracy artifact was written under accuracy/ with scores.
        accuracy_results_path = report_dir / "accuracy" / "accuracy_results.json"
        assert accuracy_results_path.exists()
        with accuracy_results_path.open() as f:
            accuracy_results = json.load(f)

        assert "accuracy_scores" in accuracy_results
        # accuracy_scores is a list of per-dataset entries; index by dataset_name.
        by_name = {e["dataset_name"]: e for e in accuracy_results["accuracy_scores"]}
        assert "echo_accuracy" in by_name
        score = by_name["echo_accuracy"]["score"]

        # 3 correct out of 5 = 0.6 accuracy
        assert abs(score - 0.6) < 0.01, f"Expected 0.6, got {score}"

        # Verify logs mention scoring
        assert "Score for echo_accuracy" in caplog.text


_TESTS_DIR = Path(__file__).resolve().parents[2]
_CHAR_TOKENIZER_DIR = _TESTS_DIR / "assets/tokenizers/char"


def _find_service_child_pid(
    parent_pid: int, service_needle: str, timeout_s: float = 30.0
) -> int | None:
    """Find a direct/descendant service subprocess matching ``service_needle``."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            parent = psutil.Process(parent_pid)
            for child in parent.children(recursive=True):
                try:
                    cmdline = " ".join(child.cmdline())
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
                if service_needle in cmdline:
                    return child.pid
        except psutil.NoSuchProcess:
            return None
        time.sleep(0.05)
    return None


def _wait_for_log_line(
    proc: subprocess.Popen, log_path: Path, needle: str, timeout_s: float = 60.0
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError(
                f"Benchmark exited ({proc.returncode}) before logging {needle!r}:\n"
                + log_path.read_text(errors="replace")[-3000:]
            )
        if log_path.exists() and needle in log_path.read_text(errors="replace"):
            return
        time.sleep(0.02)
    raise AssertionError(
        f"Timed out waiting for {needle!r}:\n"
        + log_path.read_text(errors="replace")[-3000:]
    )


def _collect_descendants(
    parent_pid: int, *, recursive: bool = True
) -> dict[int, float]:
    """Snapshot ``{pid: create_time}`` for children of ``parent_pid``."""
    found: dict[int, float] = {}
    try:
        children = psutil.Process(parent_pid).children(recursive=recursive)
    except psutil.NoSuchProcess:
        return found
    for child in children:
        try:
            found[child.pid] = child.create_time()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def _cleanup_process_tree(
    proc: subprocess.Popen, extra_pids: dict[int, float] | None = None
) -> None:
    """Ensure the benchmark process group and any tracked children are reaped."""
    try:
        children = psutil.Process(proc.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for child in children:
        try:
            child.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            # Child exited between discovery and kill.
            continue
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            # Process group already exited before SIGKILL.
            pass
        proc.wait(timeout=10.0)
    for pid, create_time in (extra_pids or {}).items():
        try:
            extra = psutil.Process(pid)
            if abs(extra.create_time() - create_time) < 1.0:
                extra.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            # Process already exited before cleanup.
            continue


def _assert_no_leftover_children(
    tracked_children: dict[int, float], report_dir: Path, timeout_s: float = 10.0
) -> None:
    """Verify every tracked child PID and any process referencing ``report_dir`` exited."""
    needle = str(report_dir)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        leftovers: list[str] = []
        for pid, create_time in tracked_children.items():
            try:
                child = psutil.Process(pid)
                if (
                    abs(child.create_time() - create_time) < 1.0
                    and child.status() != psutil.STATUS_ZOMBIE
                ):
                    leftovers.append(
                        f"pid={pid} ({' '.join(child.cmdline()) or child.name()})"
                    )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        for proc in psutil.process_iter(["cmdline"]):
            try:
                cmdline = " ".join(proc.info.get("cmdline") or [])
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            if needle in cmdline:
                leftovers.append(cmdline)
        if not leftovers:
            return
        time.sleep(0.1)
    raise AssertionError(f"Service child outlived the benchmark run: {leftovers}")


def _write_paced_accuracy_config(
    tmp_path: Path,
    endpoint_url: str,
    n_accuracy_samples: int = 120,
    report_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Create a paced perf+accuracy config whose ground truth equals the prompt."""
    data_path = tmp_path / "echo_data.jsonl"
    with data_path.open("w") as f:
        for i in range(n_accuracy_samples):
            f.write(
                json.dumps({"prompt": f"question {i}", "ground_truth": f"question {i}"})
                + "\n"
            )
    resolved_report_dir = report_dir or (tmp_path / "report")
    config = {
        "type": "online",
        "enable_cpu_affinity": False,
        "endpoint_config": {"endpoints": [endpoint_url]},
        "model_params": {"name": str(_CHAR_TOKENIZER_DIR), "streaming": "on"},
        "report_dir": str(resolved_report_dir),
        "datasets": [
            {"path": str(data_path), "type": "performance"},
            {
                "path": str(data_path),
                "name": "echo_accuracy",
                "type": "accuracy",
                "accuracy_config": {
                    "eval_method": "string_match",
                    "ground_truth": "ground_truth",
                    "extractor": "identity_extractor",
                },
            },
        ],
        "settings": {
            "load_pattern": {"type": "poisson", "target_qps": 40},
            "client": {
                "num_workers": 1,
                "warmup_connections": 0,
                "max_connections": 10,
            },
            "runtime": {"n_samples_to_issue": 10},
            "warmup": {"enabled": False},
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    return config_path, resolved_report_dir


@pytest.mark.integration
class TestCrashedServiceSubprocessHandling:
    def test_healthy_services_complete_and_score_accuracy(
        self, mock_http_echo_server, tmp_path
    ):
        """Control run: when all service subprocesses exit cleanly, the CLI
        exits 0 and writes a complete accuracy score."""
        config_path, report_dir = _write_paced_accuracy_config(
            tmp_path, mock_http_echo_server.url, n_accuracy_samples=10
        )
        log_path = tmp_path / "run.log"
        tracked: dict[int, float] = {}

        with log_path.open("wb") as log_f:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "inference_endpoint.main",
                    "benchmark",
                    "from-config",
                    "--config",
                    str(config_path),
                ],
                start_new_session=True,
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
            try:
                _find_service_child_pid(proc.pid, "services.event_logger")
                tracked.update(_collect_descendants(proc.pid))
                rc = proc.wait(timeout=90.0)
            finally:
                _cleanup_process_tree(proc)

        log_text = log_path.read_text(errors="replace")
        assert rc == 0, f"Expected exit code 0, got {rc}:\n{log_text[-3000:]}"
        acc_path = report_dir / "accuracy" / "accuracy_results.json"
        assert acc_path.exists()
        entry = json.loads(acc_path.read_text())["accuracy_scores"][0]
        assert entry["score"] == 1.0
        assert entry["complete"] is True
        assert entry["response_counts"] == {
            "issued": 10,
            "scored": 10,
            "empty": 0,
            "missing": 0,
        }
        _assert_no_leftover_children(tracked, report_dir)

    @pytest.mark.parametrize(
        ("sig", "expected_exit_str"),
        [
            pytest.param(signal.SIGKILL, "exit=-9", id="sigkill"),
            pytest.param(signal.SIGTERM, "exit=1", id="sigterm"),
        ],
    )
    def test_killed_event_logger_fails_run_and_skips_accuracy_scoring(
        self, mock_http_echo_server, tmp_path, sig, expected_exit_str
    ):
        """A killed or early-terminated event logger must fail the CLI with exit
        code 4 and skip accuracy scoring rather than scoring a truncated log."""
        config_path, report_dir = _write_paced_accuracy_config(
            tmp_path, mock_http_echo_server.url
        )
        log_path = tmp_path / "run.log"
        tracked: dict[int, float] = {}

        with log_path.open("wb") as log_f:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "inference_endpoint.main",
                    "benchmark",
                    "from-config",
                    "--config",
                    str(config_path),
                ],
                start_new_session=True,
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
            try:
                el_pid = _find_service_child_pid(proc.pid, "services.event_logger")
                assert el_pid is not None, "event_logger child process not found"
                _wait_for_log_line(proc, log_path, "Starting phase: echo_accuracy")
                tracked.update(_collect_descendants(proc.pid))
                os.kill(el_pid, sig)
                rc = proc.wait(timeout=90.0)
            finally:
                _cleanup_process_tree(proc)

        log_text = log_path.read_text(errors="replace")
        assert rc == 4, f"Expected exit code 4, got {rc}:\n{log_text[-3000:]}"
        assert not (report_dir / "accuracy" / "accuracy_results.json").exists()
        assert (report_dir / "performance" / "result_summary.json").exists()
        summary = json.loads(
            (report_dir / "performance" / "result_summary.json").read_text()
        )
        assert summary["output_sequence_lengths_full_run"] is None
        assert (report_dir / "events.jsonl").exists()
        assert "services.event_logger" in log_text
        assert expected_exit_str in log_text
        _assert_no_leftover_children(tracked, report_dir)

    def test_reused_report_dir_crash_clears_stale_accuracy_results(
        self, mock_http_echo_server, tmp_path
    ):
        """A crashed run targeting a reused report_dir must not leave a prior
        run's complete=true accuracy_results.json behind."""
        shared_report_dir = tmp_path / "shared_report"

        # Round 0: healthy run writes score=1.0, complete=True.
        round0_cfg, _ = _write_paced_accuracy_config(
            tmp_path,
            mock_http_echo_server.url,
            n_accuracy_samples=10,
            report_dir=shared_report_dir,
        )
        round0_log = tmp_path / "round0.log"
        tracked0: dict[int, float] = {}
        with round0_log.open("wb") as log_f:
            proc0 = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "inference_endpoint.main",
                    "benchmark",
                    "from-config",
                    "--config",
                    str(round0_cfg),
                ],
                start_new_session=True,
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
            try:
                _find_service_child_pid(proc0.pid, "services.event_logger")
                tracked0.update(_collect_descendants(proc0.pid))
                rc0 = proc0.wait(timeout=90.0)
            finally:
                _cleanup_process_tree(proc0)

        acc_path = shared_report_dir / "accuracy" / "accuracy_results.json"
        assert rc0 == 0
        assert acc_path.exists()
        first_entry = json.loads(acc_path.read_text())["accuracy_scores"][0]
        assert first_entry["score"] == 1.0
        assert first_entry["complete"] is True
        _assert_no_leftover_children(tracked0, shared_report_dir)

        # Round 1: reuse the same report_dir and kill event_logger mid-accuracy.
        round1_cfg, _ = _write_paced_accuracy_config(
            tmp_path,
            mock_http_echo_server.url,
            n_accuracy_samples=120,
            report_dir=shared_report_dir,
        )
        round1_log = tmp_path / "round1.log"
        tracked1: dict[int, float] = {}
        with round1_log.open("wb") as log_f:
            proc1 = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "inference_endpoint.main",
                    "benchmark",
                    "from-config",
                    "--config",
                    str(round1_cfg),
                ],
                start_new_session=True,
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
            try:
                el_pid = _find_service_child_pid(proc1.pid, "services.event_logger")
                assert el_pid is not None, "event_logger child process not found"
                _wait_for_log_line(proc1, round1_log, "Starting phase: echo_accuracy")
                tracked1.update(_collect_descendants(proc1.pid))
                os.kill(el_pid, signal.SIGKILL)
                rc1 = proc1.wait(timeout=90.0)
            finally:
                _cleanup_process_tree(proc1)

        assert rc1 == 4
        assert not acc_path.exists()
        summary = json.loads(
            (shared_report_dir / "performance" / "result_summary.json").read_text()
        )
        assert summary["output_sequence_lengths_full_run"] is None
        _assert_no_leftover_children(tracked1, shared_report_dir)

    def test_killed_metrics_aggregator_fails_run(self, mock_http_echo_server, tmp_path):
        """A SIGKILLed metrics aggregator must fail the CLI with exit code 4
        and identify the crashed service."""
        config_path, report_dir = _write_paced_accuracy_config(
            tmp_path, mock_http_echo_server.url, n_accuracy_samples=60
        )
        log_path = tmp_path / "run.log"
        direct_children: dict[int, float] = {}
        agg_grandchildren: dict[int, float] = {}

        with log_path.open("wb") as log_f:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "inference_endpoint.main",
                    "benchmark",
                    "from-config",
                    "--config",
                    str(config_path),
                ],
                start_new_session=True,
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
            try:
                agg_pid = _find_service_child_pid(
                    proc.pid, "services.metrics_aggregator"
                )
                assert agg_pid is not None, "metrics_aggregator child process not found"
                _wait_for_log_line(proc, log_path, "Starting phase: echo_accuracy")
                # Direct children (event_logger, metrics_aggregator, HTTP workers)
                # must all exit when the benchmark terminates; grandchildren
                # spawned internally by the SIGKILLed aggregator (tokenizer pool
                # and resource_tracker) cannot run their parent's finally, so
                # clean them up in finally without leaking them on the test host.
                direct_children.update(_collect_descendants(proc.pid, recursive=False))
                agg_grandchildren.update(_collect_descendants(agg_pid, recursive=True))
                os.kill(agg_pid, signal.SIGKILL)
                rc = proc.wait(timeout=90.0)
            finally:
                _cleanup_process_tree(proc, extra_pids=agg_grandchildren)

        log_text = log_path.read_text(errors="replace")
        assert rc == 4, f"Expected exit code 4, got {rc}:\n{log_text[-3000:]}"
        assert not (report_dir / "accuracy" / "accuracy_results.json").exists()
        assert "services.metrics_aggregator" in log_text
        assert "exit=-9" in log_text
        _assert_no_leftover_children(direct_children, report_dir)
