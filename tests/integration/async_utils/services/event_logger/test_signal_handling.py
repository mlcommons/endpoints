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

"""Integration tests for the event-logger subprocess's signal and exit contract.

Verifies the real ``python -m inference_endpoint.async_utils.services.event_logger``
process end-to-end over ZMQ IPC:

- ``SIGTERM`` before ``SessionEventType.ENDED`` flushes buffered records and exits
  non-zero (1), so the parent launcher detects an incomplete event log;
- ``SIGINT`` is ignored until the parent publishes ``SessionEventType.ENDED``;
- a normal ``SessionEventType.ENDED`` flushes and closes writers and exits 0;
- write, final flush, close, or partial multi-writer errors on ``ENDED`` close all
  writers without leaking and exit promptly with status 1 so the parent never hangs.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import msgspec
import pytest
from inference_endpoint.async_utils.event_publisher import EventPublisherService
from inference_endpoint.async_utils.services.launcher import (
    ServiceConfig,
    ServiceLauncher,
)
from inference_endpoint.async_utils.transport.zmq.context import ManagedZMQContext
from inference_endpoint.async_utils.transport.zmq.ready_check import (
    ReadyCheckReceiver,
)
from inference_endpoint.core.record import (
    EventRecord,
    EventType,
    SampleEventType,
    SessionEventType,
)

_EVENT_LOGGER_MODULE = "inference_endpoint.async_utils.services.event_logger"

# Inline child harness that registers fault-injecting writers and runs the real
# event_logger main() over ZMQ IPC so bounded exit and writer cleanup are tested
# in a real subprocess without modifying production code.
_FAULT_CHILD_SCRIPT = """
import sys
from pathlib import Path

import inference_endpoint.async_utils.services.event_logger.__main__ as mod
from inference_endpoint.async_utils.loop_manager import LoopManager
from inference_endpoint.async_utils.services.event_logger.writer import RecordWriter
from inference_endpoint.core.record import SessionEventType

fault_mode = sys.argv[1]
marker_path = Path(sys.argv[2])
sys.argv = ["event_logger", *sys.argv[3:]]


class FaultWriter(RecordWriter):
    def __init__(self, file_path, flush_interval=None, **kwargs):
        super().__init__(flush_interval=flush_interval)

    def _write_record(self, record):
        if fault_mode == "ended_write" and record.event_type == SessionEventType.ENDED:
            raise OSError("injected ENOSPC on ENDED write")

    def flush(self):
        if fault_mode in ("final_flush", "multi_writer_partial"):
            raise OSError("injected ENOSPC on final flush")
        super().flush()

    def close(self):
        if fault_mode == "writer_close":
            raise OSError("injected EIO on writer close")


class HealthySentinelWriter(RecordWriter):
    def __init__(self, file_path, flush_interval=None, **kwargs):
        super().__init__(flush_interval=flush_interval)
        self.flushed = False

    def _write_record(self, record):
        pass

    def flush(self):
        self.flushed = True
        super().flush()

    def close(self):
        marker_path.write_text(f"closed flushed={self.flushed}")


mod._WRITER_REGISTRY["fault"] = FaultWriter
mod._WRITER_REGISTRY["sentinel"] = HealthySentinelWriter
sys.exit(LoopManager().default_loop.run_until_complete(mod.main()))
"""


def _service_config(log_dir: Path, socket_dir: str, socket_name: str) -> ServiceConfig:
    return ServiceConfig(
        module=_EVENT_LOGGER_MODULE,
        args=[
            "--log-dir",
            str(log_dir),
            "--socket-dir",
            socket_dir,
            "--socket-name",
            socket_name,
            "--writers",
            "jsonl",
        ],
    )


def _publish_record(
    publisher: EventPublisherService,
    event_type: EventType,
    *,
    sample_uuid: str = "",
    ts: int = 1,
) -> None:
    publisher.publish(
        EventRecord(
            event_type=event_type,
            timestamp_ns=ts,
            sample_uuid=sample_uuid,
        )
    )
    publisher.flush()


async def _wait_for_nonempty_file(path: Path, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists() and path.stat().st_size > 0:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"Timed out waiting for non-empty file at {path}")


@pytest.mark.integration
class TestEventLoggerSignalHandling:
    @pytest.mark.asyncio
    async def test_sigterm_before_ended_flushes_and_exits_nonzero(self, tmp_path: Path):
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        events_file = log_dir / "events.jsonl"
        with ManagedZMQContext.scoped() as zmq_ctx:
            publisher = EventPublisherService(zmq_ctx)
            assert zmq_ctx.socket_dir is not None
            launcher = ServiceLauncher(zmq_ctx)
            try:
                await launcher.launch(
                    [
                        _service_config(
                            log_dir, zmq_ctx.socket_dir, publisher.socket_name
                        )
                    ],
                    timeout=30.0,
                )
                [proc] = launcher.procs
                _publish_record(publisher, SessionEventType.STARTED, ts=10)
                # Publish enough records to cross JSONLWriter's default
                # flush_interval=100 so we can confirm disk delivery without
                # a blind sleep, then publish one more buffered record before
                # sending SIGTERM.
                for i in range(100):
                    _publish_record(
                        publisher,
                        SampleEventType.ISSUED,
                        sample_uuid=f"s{i}",
                        ts=20 + i,
                    )
                await _wait_for_nonempty_file(events_file)
                _publish_record(
                    publisher,
                    SampleEventType.ISSUED,
                    sample_uuid="s-before-sigterm",
                    ts=200,
                )

                proc.terminate()
                rc = await asyncio.to_thread(proc.wait, 10.0)
            finally:
                launcher.terminate_all()
                publisher.close()

        assert rc == 1
        assert launcher.crashed_services() == [
            f"{_EVENT_LOGGER_MODULE} (pid={proc.pid} exit=1)"
        ]
        written = events_file.read_text()
        assert "session.started" in written
        assert "sample.issued" in written
        assert "session.ended" not in written

    @pytest.mark.asyncio
    async def test_ended_event_flushes_and_exits_zero(self, tmp_path: Path):
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        with ManagedZMQContext.scoped() as zmq_ctx:
            publisher = EventPublisherService(zmq_ctx)
            assert zmq_ctx.socket_dir is not None
            launcher = ServiceLauncher(zmq_ctx)
            try:
                await launcher.launch(
                    [
                        _service_config(
                            log_dir, zmq_ctx.socket_dir, publisher.socket_name
                        )
                    ],
                    timeout=30.0,
                )
                [proc] = launcher.procs
                _publish_record(publisher, SessionEventType.STARTED, ts=10)
                _publish_record(
                    publisher, SampleEventType.COMPLETE, sample_uuid="s1", ts=20
                )
                _publish_record(publisher, SessionEventType.ENDED, ts=30)
                publisher.close()

                await asyncio.to_thread(launcher.wait_for_exit, 15.0)
            finally:
                launcher.terminate_all()
                publisher.close()

        assert proc.returncode == 0
        assert launcher.crashed_services() == []
        lines = [
            line
            for line in (log_dir / "events.jsonl").read_text().splitlines()
            if line.strip()
        ]
        assert len(lines) == 3
        decoder = msgspec.json.Decoder(EventRecord, dec_hook=EventType.decode_hook)
        event_types = [decoder.decode(line.encode()).event_type for line in lines]
        assert event_types == [
            SessionEventType.STARTED,
            SampleEventType.COMPLETE,
            SessionEventType.ENDED,
        ]

    @pytest.mark.asyncio
    async def test_sigint_ignored_until_ended_exits_zero(self, tmp_path: Path):
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        readiness_path = f"el_ready_{uuid.uuid4().hex[:8]}"
        with ManagedZMQContext.scoped() as zmq_ctx:
            publisher = EventPublisherService(zmq_ctx)
            assert zmq_ctx.socket_dir is not None
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    _EVENT_LOGGER_MODULE,
                    "--log-dir",
                    str(log_dir),
                    "--socket-dir",
                    zmq_ctx.socket_dir,
                    "--socket-name",
                    publisher.socket_name,
                    "--writers",
                    "jsonl",
                    "--readiness-path",
                    readiness_path,
                    "--readiness-id",
                    "0",
                ],
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            try:
                receiver = ReadyCheckReceiver(readiness_path, zmq_ctx, count=1)
                try:
                    await receiver.wait(timeout=30.0)
                finally:
                    receiver.close()

                os.killpg(proc.pid, signal.SIGINT)
                await asyncio.sleep(0.5)
                assert proc.poll() is None, "event logger must ignore SIGINT"

                _publish_record(publisher, SessionEventType.ENDED, ts=100)
                publisher.close()
                rc = await asyncio.to_thread(proc.wait, 10.0)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5.0)
                publisher.close()

        assert rc == 0
        await _wait_for_nonempty_file(log_dir / "events.jsonl", timeout_s=2.0)
        assert "session.ended" in (log_dir / "events.jsonl").read_text()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("fault_mode", "writers"),
        [
            pytest.param("ended_write", ["fault"], id="ended-write-error"),
            pytest.param("final_flush", ["fault"], id="final-flush-error"),
            pytest.param("writer_close", ["fault"], id="writer-close-error"),
            pytest.param(
                "multi_writer_partial",
                ["fault", "sentinel"],
                id="multi-writer-partial-error",
            ),
        ],
    )
    async def test_ended_writer_failure_exits_nonzero_promptly_without_leak(
        self, tmp_path: Path, fault_mode: str, writers: list[str]
    ):
        """A write, flush, or close error on session.ended must still close all
        writers and exit 1 promptly so ServiceLauncher.wait_for_exit(None) never
        hangs and surfaces the crashed service."""
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        marker_path = tmp_path / "sentinel.marker"
        readiness_path = f"el_fault_{uuid.uuid4().hex[:8]}"

        with ManagedZMQContext.scoped() as zmq_ctx:
            publisher = EventPublisherService(zmq_ctx)
            assert zmq_ctx.socket_dir is not None
            launcher = ServiceLauncher(zmq_ctx)
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    _FAULT_CHILD_SCRIPT,
                    fault_mode,
                    str(marker_path),
                    "--log-dir",
                    str(log_dir),
                    "--socket-dir",
                    zmq_ctx.socket_dir,
                    "--socket-name",
                    publisher.socket_name,
                    "--writers",
                    *writers,
                    "--readiness-path",
                    readiness_path,
                    "--readiness-id",
                    "0",
                ],
                start_new_session=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            launcher._procs.append(proc)
            launcher._proc_modules[proc] = _EVENT_LOGGER_MODULE
            try:
                receiver = ReadyCheckReceiver(readiness_path, zmq_ctx, count=1)
                try:
                    await receiver.wait(timeout=30.0)
                finally:
                    receiver.close()

                _publish_record(publisher, SessionEventType.STARTED, ts=10)
                _publish_record(
                    publisher, SampleEventType.COMPLETE, sample_uuid="s1", ts=20
                )
                _publish_record(publisher, SessionEventType.ENDED, ts=30)
                publisher.close()

                # Bounded wait verifies wait_for_exit(None) returns promptly on
                # its own instead of hanging until a parent kill.
                async with asyncio.timeout(5.0):
                    await asyncio.to_thread(launcher.wait_for_exit, None)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5.0)
                publisher.close()

        assert proc.returncode == 1
        assert launcher.crashed_services() == [
            f"{_EVENT_LOGGER_MODULE} (pid={proc.pid} exit=1)"
        ]
        if "sentinel" in writers:
            assert marker_path.exists()
            assert marker_path.read_text() == "closed flushed=True"
