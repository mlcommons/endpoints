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


"""EventPublisherService subscriber for logging event records.

Currently supported:
    - JSONL file
    - SQL database (SQLAlchemy; default sqlite, swappable backends)
"""

import argparse
import asyncio
import importlib.util
import logging
import os
import signal
import sys
from pathlib import Path

from inference_endpoint.async_utils.loop_manager import LoopManager
from inference_endpoint.async_utils.transport.zmq.context import ManagedZMQContext
from inference_endpoint.async_utils.transport.zmq.pubsub import ZmqMessageSubscriber
from inference_endpoint.async_utils.transport.zmq.ready_check import send_ready_signal
from inference_endpoint.core.record import (
    EventRecord,
    EventRecordCodec,
    SessionEventType,
)
from inference_endpoint.utils.logging import setup_logging

from .file_writer import JSONLWriter
from .writer import RecordWriter

_HAS_SQLALCHEMY = importlib.util.find_spec("sqlalchemy") is not None
logger = logging.getLogger(__name__)


# CLI writer names to writer classes (for --writers flag)
_WRITER_REGISTRY: dict[str, type[RecordWriter]] = {
    "jsonl": JSONLWriter,
}
if _HAS_SQLALCHEMY:
    from .sql_writer import SQLWriter

    _WRITER_REGISTRY["sql"] = SQLWriter


class EventLoggerService(ZmqMessageSubscriber[EventRecord]):
    """Event logger service for logging event records.

    When SessionEventType.ENDED is received (topic 'session.ended'), the service writes
    the ENDED record, drops all subsequent events in the batch, then flushes and closes
    writers and stops the event loop.
    """

    _shutdown_received: bool = False
    _log_complete: bool = False
    _write_failed: bool = False

    def __init__(
        self,
        log_dir: Path,
        *args,
        writer_classes: tuple[type[RecordWriter], ...] = (JSONLWriter,),
        flush_interval: int | None = 100,
        shutdown_event: asyncio.Event | None = None,
        **kwargs,
    ):
        super().__init__(EventRecordCodec(), *args, **kwargs)
        self._shutdown_received = False
        self._log_complete = False
        self._write_failed = False
        self._shutdown_event = shutdown_event

        if not log_dir.exists():
            log_dir.mkdir(parents=True, exist_ok=True)

        if not log_dir.is_dir():
            raise NotADirectoryError(f"Log directory {log_dir} is not a directory")

        if not os.access(log_dir, os.W_OK):
            raise PermissionError(f"Log directory {log_dir} is not writable")

        self.writers: list[RecordWriter] = []
        for writer_class in writer_classes:
            self.writers.append(
                writer_class(log_dir / "events", flush_interval=flush_interval)
            )

    @property
    def log_complete(self) -> bool:
        """True iff SessionEventType.ENDED was written and writers flushed cleanly."""
        return self._log_complete

    def _write_record_to_writers(self, record: EventRecord) -> None:
        """Write a single record to all writers (uses write for flush-on-interval)."""
        first_error: Exception | None = None
        for writer in self.writers:
            try:
                writer.write(record)
            except Exception as exc:  # noqa: BLE001 — attempt remaining writers
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def _close_writers(self) -> None:
        """Flush and close every writer, clearing ``self.writers`` even on error."""
        first_error: Exception | None = None
        try:
            for writer in self.writers:
                try:
                    writer.flush()
                except Exception as exc:  # noqa: BLE001 — close remaining writers too
                    if first_error is None:
                        first_error = exc
                try:
                    writer.close()
                except Exception as exc:  # noqa: BLE001 — close remaining writers too
                    if first_error is None:
                        first_error = exc
        finally:
            self.writers.clear()
        if first_error is not None:
            raise first_error

    def _close_writers_and_stop(self) -> None:
        """Flush and close all writers, then schedule subscriber shutdown.

        Every writer is attempted even if an earlier flush or close raises, so
        no writer leaks and shutdown_event is always unblocked.
        """
        close_failed = False
        try:
            self._close_writers()
        except Exception:  # noqa: BLE001 — must still unblock shutdown_event on I/O error
            close_failed = True
            self._write_failed = True
            logger.exception("event logger: writer flush/close failed on session.ended")
        self._log_complete = not self._write_failed and not close_failed
        if self.loop is not None:
            self.loop.call_soon(self._request_stop)
        else:
            self._request_stop()

    async def process(self, records: list[EventRecord]) -> None:
        saw_shutdown = False
        write_error: Exception | None = None
        for record in records:
            if self._shutdown_received:
                continue
            if record.event_type == SessionEventType.ENDED:
                self._shutdown_received = True
                saw_shutdown = True
            try:
                self._write_record_to_writers(record)
            except Exception as exc:  # noqa: BLE001 — record failure and still handle ENDED
                first_failure = not self._write_failed
                self._write_failed = True
                self._log_complete = False
                if write_error is None:
                    write_error = exc
                if saw_shutdown or first_failure:
                    logger.exception("event logger: write failed")
                if saw_shutdown:
                    break
        if saw_shutdown:
            self._close_writers_and_stop()
        elif write_error is not None:
            raise write_error

    def _request_stop(self) -> None:
        """Close this subscriber and signal shutdown (or stop the loop if no shutdown_event)."""
        try:
            self.close()
        except Exception:  # noqa: BLE001 — teardown must still unblock shutdown_event
            logger.exception("event logger: writer close failed during shutdown")
            self._log_complete = False
        if self._shutdown_event is not None:
            self._shutdown_event.set()
        elif self.loop is not None and self.loop.is_running():
            self.loop.stop()

    def close(self) -> None:
        try:
            self._close_writers()
        finally:
            super().close()


def _install_signal_handlers(
    loop: asyncio.AbstractEventLoop, service: EventLoggerService
) -> None:
    def on_sigterm() -> None:
        logger.warning("event logger received SIGTERM — flushing writers")
        service._request_stop()

    loop.add_signal_handler(signal.SIGTERM, on_sigterm)
    loop.add_signal_handler(
        signal.SIGINT,
        lambda: logger.info("event logger received SIGINT — waiting for parent ENDED"),
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description="Event logger service")
    parser.add_argument("--log-dir", type=Path, required=True, help="Log directory")
    parser.add_argument(
        "--socket-dir",
        type=str,
        required=True,
        help="Directory containing ZMQ IPC sockets (must already exist)",
    )
    parser.add_argument(
        "--socket-name",
        type=str,
        required=True,
        help="Socket name within socket-dir",
    )
    parser.add_argument(
        "--writers",
        nargs="+",
        choices=list(_WRITER_REGISTRY),
        default=["jsonl"],
        metavar="WRITER",
        help=f"Writers to use (default: jsonl). Available: {', '.join(_WRITER_REGISTRY)}."
        + (
            ""
            if _HAS_SQLALCHEMY
            else " Install sqlalchemy for SQL support: pip install inference-endpoint[sql]"
        ),
    )
    parser.add_argument(
        "--readiness-path",
        type=str,
        default=None,
        help="ZMQ socket path to signal readiness (optional)",
    )
    parser.add_argument(
        "--readiness-id",
        type=int,
        default=0,
        help="Identity to send in the readiness signal",
    )
    args = parser.parse_args()
    setup_logging(level="INFO")

    writer_classes = tuple(_WRITER_REGISTRY[name] for name in args.writers)
    shutdown_event = asyncio.Event()
    loop = LoopManager().default_loop
    with ManagedZMQContext.scoped(socket_dir=args.socket_dir) as zmq_ctx:
        service = EventLoggerService(
            args.log_dir,
            args.socket_name,
            zmq_ctx,
            loop,
            topics=None,  # Subscribe to all topics for logging
            writer_classes=writer_classes,
            shutdown_event=shutdown_event,
        )
        _install_signal_handlers(loop, service)

        service.start()
        try:
            if args.readiness_path:
                await send_ready_signal(zmq_ctx, args.readiness_path, args.readiness_id)

            await shutdown_event.wait()
        finally:
            service.close()

    if not service.log_complete:
        logger.error(
            "event logger exiting without a complete log "
            "(session.ended not reached or a write failed)"
        )
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(LoopManager().default_loop.run_until_complete(main()))
    except SystemExit:
        raise
    except Exception as e:
        logger.exception("event logger subprocess crashed (%s)", type(e).__name__)
        raise
