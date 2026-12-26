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

"""Unit tests for ServiceLauncher exit-status tracking and crash reporting."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from inference_endpoint.async_utils.services.launcher import (
    ServiceConfig,
    ServiceLauncher,
)


def _fake_proc(pid: int, exit_code: int | None) -> MagicMock:
    proc = MagicMock(spec=subprocess.Popen)
    proc.pid = pid
    proc.poll.return_value = exit_code
    return proc


@pytest.mark.unit
class TestCrashedServices:
    def test_empty_when_no_services_launched(self):
        launcher = ServiceLauncher(MagicMock())
        assert launcher.crashed_services() == []

    def test_excludes_running_and_zero_exit_and_formats_crashes(self):
        launcher = ServiceLauncher(MagicMock())
        running = _fake_proc(101, None)
        clean = _fake_proc(102, 0)
        killed = _fake_proc(103, -9)
        errored = _fake_proc(104, 1)
        launcher._procs = [running, clean, killed, errored]
        launcher._proc_modules = {
            running: "svc.running",
            clean: "svc.clean",
            killed: "svc.event_logger",
            errored: "svc.metrics_aggregator",
        }

        assert launcher.crashed_services() == [
            "svc.event_logger (pid=103 exit=-9)",
            "svc.metrics_aggregator (pid=104 exit=1)",
        ]

    def test_unknown_module_fallback(self):
        launcher = ServiceLauncher(MagicMock())
        launcher._procs = [_fake_proc(201, -15)]
        assert launcher.crashed_services() == ["unknown (pid=201 exit=-15)"]

    def test_wait_for_exit_and_crashed_services_with_real_subprocesses(self):
        launcher = ServiceLauncher(MagicMock())
        ok_proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(0)"])
        bad_proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(7)"])
        launcher._procs = [ok_proc, bad_proc]
        launcher._proc_modules = {
            ok_proc: "svc.ok",
            bad_proc: "svc.bad",
        }

        launcher.wait_for_exit(timeout=10.0)

        assert launcher.crashed_services() == [f"svc.bad (pid={bad_proc.pid} exit=7)"]


@pytest.mark.unit
class TestLaunchStartupCrash:
    @pytest.mark.asyncio
    async def test_startup_crash_reports_module_and_kills_peers(self):
        launcher = ServiceLauncher(MagicMock())
        crashed_proc = _fake_proc(301, 2)
        healthy_proc = _fake_proc(302, None)
        receiver = MagicMock()
        receiver.wait = AsyncMock(side_effect=TimeoutError("ready timed out"))

        with (
            patch(
                "inference_endpoint.async_utils.services.launcher.ReadyCheckReceiver",
                return_value=receiver,
            ),
            patch(
                "inference_endpoint.async_utils.services.launcher.subprocess.Popen",
                side_effect=[crashed_proc, healthy_proc],
            ),
            pytest.raises(
                RuntimeError,
                match=r"1 service\(s\) crashed during startup: svc\.a \(pid=301 exit=2\)",
            ),
        ):
            await launcher.launch(
                [ServiceConfig(module="svc.a"), ServiceConfig(module="svc.b")],
                timeout=1.0,
            )

        healthy_proc.kill.assert_called_once()
        crashed_proc.kill.assert_not_called()
        receiver.close.assert_called_once()
