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

"""The ``docker`` shim's ``run`` stops its desktop agent when it is stopped itself.

CUA-Lite sends SIGTERM to a ``docker run`` that passes its limit. A desktop the
shim left starting would come up after CUA-Lite's ``docker rm -f`` found nothing
to remove, and nobody would remove it.
"""

import json
import os
import signal
import subprocess
import sys
import time

import pytest
from inference_endpoint.evaluation.cua_lite_service.cua_lite_service.cua_lite import (
    RUNTIME_DIR,
)

pytestmark = pytest.mark.unit

# A desktop agent that never reports STARTED; on SIGTERM it records it and exits.
FAKE_AGENT = """\
import pathlib, signal, sys, time
spec = pathlib.Path(sys.argv[2])
def stop(*_):
    (spec.parent / "agent-stopped").write_text("yes")
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
(spec.parent / "agent-running").write_text("yes")
while True:
    time.sleep(0.1)
"""


def _shim(tmp_path, run_timeout: str) -> subprocess.Popen:
    agent_dir = tmp_path / "agents"
    agent_dir.mkdir()
    (agent_dir / "fake_agent.py").write_text(FAKE_AGENT)
    conf = tmp_path / "capshim.json"
    image = {"image": "osworld", "id": "abc", "config": {"Cmd": ["true"]}}
    conf.write_text(
        json.dumps({"images": {"osworld": image}, "agent_dir": str(agent_dir)})
    )
    env = {
        **os.environ,
        "CAPSHIM_CONF": str(conf),
        "ARMGP_BASE": str(tmp_path / "base"),
        "CAPSHIM_AGENT": "fake_agent.py",
        "CAPSHIM_RUN_TIMEOUT": run_timeout,
    }
    return subprocess.Popen(
        [
            sys.executable,
            str(RUNTIME_DIR / "docker"),
            "run",
            "-d",
            "--name",
            "desk",
            "osworld",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for(path, timeout=20.0):
    end = time.time() + timeout
    while not path.exists():
        assert time.time() < end, f"{path} never appeared"
        time.sleep(0.05)


def test_sigterm_stops_the_starting_desktop(tmp_path):
    shim = _shim(tmp_path, run_timeout="60")
    specs = tmp_path / "base" / "specs"
    _wait_for(specs / "agent-running")
    shim.send_signal(signal.SIGTERM)
    _out, err = shim.communicate(timeout=20)
    assert shim.returncode == 125
    assert "stopped by signal 15" in err
    _wait_for(specs / "agent-stopped")


def test_run_limit_stops_the_starting_desktop(tmp_path):
    shim = _shim(tmp_path, run_timeout="1")
    _out, err = shim.communicate(timeout=20)
    assert shim.returncode == 125
    assert "no start within 1s" in err
    _wait_for(tmp_path / "base" / "specs" / "agent-stopped")
