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

"""The desktop runtime's safety rules, without a desktop: ``docker cp`` unpacks
the container's tar only inside its extraction dir, ``capreap.py`` signals only
this user's agents of this base, ``pyxis_init.py`` refuses a desktop without the
image's ``/run``, and ``portmap.c``'s ``unmap`` stays inside the caller's buffer."""

import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time

import pytest
from inference_endpoint.evaluation.cua_lite_service.cua_lite_service.cua_lite import (
    RUNTIME_DIR,
)

# The image edits (portmap.c among them) live with the image build, not the runtime.
SCRIPTS_DIR = RUNTIME_DIR.parents[1] / "docker" / "scripts"

pytestmark = pytest.mark.unit


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"runtime_{name}", RUNTIME_DIR / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- docker cp ---------------------------------------------------------------

# Stands in for armgp_relay.py: whatever command it is asked to run in the
# container, it writes the prepared tar stream to stdout.
FAKE_RELAY = """\
import os, sys
sys.stdout.buffer.write(open(os.environ["FAKE_TAR"], "rb").read())
"""


def _tar(path, members):
    """members: (TarInfo, bytes or None)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for info, data in members:
            tf.addfile(info, io.BytesIO(data) if data is not None else None)
    path.write_bytes(buf.getvalue())


def _file(name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    return info, data


def _device(name):
    info = tarfile.TarInfo(name)
    info.type = tarfile.CHRTYPE
    return info, None


def _symlink(name, target):
    info = tarfile.TarInfo(name)
    info.type = tarfile.SYMTYPE
    info.linkname = target
    return info, None


def _docker_cp(tmp_path, members, dest):
    agent_dir = tmp_path / "agents"
    agent_dir.mkdir()
    (agent_dir / "armgp_relay.py").write_text(FAKE_RELAY)
    conf = tmp_path / "capshim.json"
    conf.write_text(json.dumps({"images": {}, "agent_dir": str(agent_dir)}))
    state = tmp_path / "base" / "shimstate"
    state.mkdir(parents=True)
    (state / "desk.json").write_text(json.dumps({"sock": str(tmp_path / "sock")}))
    _tar(tmp_path / "stream.tar", members)
    env = {
        **os.environ,
        "CAPSHIM_CONF": str(conf),
        "ARMGP_BASE": str(tmp_path / "base"),
        "FAKE_TAR": str(tmp_path / "stream.tar"),
    }
    return subprocess.run(
        [
            sys.executable,
            str(RUNTIME_DIR / "docker"),
            "cp",
            "desk:/home/user/out.txt",
            str(dest),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_docker_cp_copies_a_file(tmp_path):
    dest = tmp_path / "dest"
    dest.mkdir()
    r = _docker_cp(tmp_path, [_file("out.txt", b"result")], dest)
    assert r.returncode == 0, r.stderr
    assert (dest / "out.txt").read_bytes() == b"result"


@pytest.mark.parametrize(
    "members",
    [
        [_file("../escape.txt", b"planted"), _file("out.txt", b"result")],
        [_device("out.txt")],
        [_symlink("out.txt", "/etc/passwd")],
        [_symlink("out.txt", "../../escape.txt")],
    ],
    ids=["dotdot-path", "device-file", "absolute-link", "escaping-link"],
)
def test_docker_cp_refuses_members_outside_its_dir(tmp_path, members):
    dest = tmp_path / "dest"
    dest.mkdir()
    r = _docker_cp(tmp_path, members, dest)
    assert r.returncode != 0
    assert "refusing to copy" in r.stderr
    assert not (tmp_path / "base" / "shimstate" / "escape.txt").exists()
    assert not (dest / "out.txt").exists()


# ---- capreap.py --------------------------------------------------------------


@pytest.fixture
def capreap():
    return _load("capreap")


@pytest.fixture
def start_agent(tmp_path):
    """A process that looks like `capagent2.py run SPEC` with ARMGP_BASE=base."""
    script = tmp_path / "agents" / "capagent2.py"
    script.parent.mkdir(exist_ok=True)
    script.write_text("import time\nwhile True:\n    time.sleep(0.1)\n")
    procs = []

    def start(base):
        proc = subprocess.Popen(
            [sys.executable, str(script), "run", "spec.json"],
            env={**os.environ, "ARMGP_BASE": str(base)},
        )
        procs.append(proc)
        end = time.time() + 10
        while b"capagent2.py" not in open(f"/proc/{proc.pid}/cmdline", "rb").read():
            assert time.time() < end, "fake agent never started"
            time.sleep(0.05)
        return proc

    yield start
    for proc in procs:
        proc.kill()
        proc.wait()


def test_capreap_stops_only_this_base(tmp_path, capreap, start_agent):
    ours = start_agent(tmp_path / "base")
    theirs = start_agent(tmp_path / "other")

    assert capreap.reap_agents(os.path.realpath(tmp_path / "base")) == 1

    assert ours.wait(timeout=10) == -signal.SIGTERM
    assert theirs.poll() is None


def test_capreap_skips_other_users_agents(tmp_path, capreap, start_agent, monkeypatch):
    agent = start_agent(tmp_path / "base")
    uid = os.getuid()
    monkeypatch.setattr(capreap.os, "getuid", lambda: uid + 1)

    assert capreap.reap_agents(os.path.realpath(tmp_path / "base")) == 0
    assert agent.poll() is None


def test_capreap_survives_a_permission_error(
    tmp_path, capreap, start_agent, monkeypatch, capsys
):
    agent = start_agent(tmp_path / "base")

    def denied(pid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(capreap.os, "kill", denied)

    reaped = capreap.reap_agents(os.path.realpath(tmp_path / "base"))
    monkeypatch.undo()

    assert reaped == 0
    assert f"no permission to signal pid {agent.pid}" in capsys.readouterr().out


# ---- pyxis_init.py -----------------------------------------------------------


class FakeLibc:
    """mount() fails from call number `fail_at` (1-based) on; umount2 succeeds."""

    def __init__(self, fail_at=None):
        self.fail_at = fail_at
        self.mounts = 0
        self.umounts = []

    def mount(self, *args):
        self.mounts += 1
        return -1 if self.fail_at is not None and self.mounts >= self.fail_at else 0

    def umount2(self, target, flags):
        self.umounts.append(target)
        return 0


@pytest.fixture
def pyxis_init(tmp_path, monkeypatch):
    mod = _load("pyxis_init")
    monkeypatch.setattr(mod, "ROOT_BIND", str(tmp_path / "lite_root"))
    return mod


@pytest.mark.parametrize("fail_at", [1, 2], ids=["bind-root", "bind-run"])
def test_pyxis_init_refuses_the_hosts_run(tmp_path, pyxis_init, monkeypatch, fail_at):
    libc = FakeLibc(fail_at=fail_at)
    monkeypatch.setattr(pyxis_init, "libc", libc)
    notes = []

    with pytest.raises(OSError, match="/run"):
        pyxis_init.own_run(notes)

    assert notes == []
    assert not (tmp_path / "lite_root").exists()
    # the temporary bind of / is undone when it was made
    assert len(libc.umounts) == (1 if fail_at == 2 else 0)


def test_pyxis_init_binds_the_images_run(tmp_path, pyxis_init, monkeypatch):
    libc = FakeLibc()
    monkeypatch.setattr(pyxis_init, "libc", libc)
    notes = []

    pyxis_init.own_run(notes)

    assert notes == ["image's /run"]
    assert libc.mounts == 2 and len(libc.umounts) == 1
    assert not (tmp_path / "lite_root").exists()


# ---- portmap.c ---------------------------------------------------------------

# Includes portmap.c to reach its static unmap(); heap buffers of the caller's
# exact size, so AddressSanitizer reports any access past them.
PORTMAP_HARNESS = r"""
#include "portmap.c"
#include <stdlib.h>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main(void) {
    slot_cache = 3;
    const char *name = "/tmp/.X11-unix/X1";
    size_t off = offsetof(struct sockaddr_un, sun_path), nn = strlen(name);
    socklen_t full = (socklen_t)(off + 1 + 5 + nn);          /* "\0lite3" + name */

    struct sockaddr_un *u = calloc(1, sizeof *u);             /* the whole address fits */
    u->sun_family = AF_UNIX;
    memcpy(u->sun_path + 1, "lite3", 5);
    memcpy(u->sun_path + 6, name, nn);
    socklen_t len = full;
    unmap((struct sockaddr *)u, (socklen_t)sizeof *u, &len);
    CHECK(len == full - 5);
    CHECK(u->sun_path[0] == '\0' && memcmp(u->sun_path + 1, name, nn) == 0);
    free(u);

    /* the buffer holds 4 name bytes after the prefix: truncated, *len is the full length */
    socklen_t cap = (socklen_t)(off + 1 + 5 + 4);
    char *buf = malloc(cap);
    sa_family_t fam = AF_UNIX;
    memcpy(buf, &fam, sizeof fam);
    buf[off] = '\0';
    memcpy(buf + off + 1, "lite3", 5);
    memcpy(buf + off + 6, name, 4);
    len = full;
    unmap((struct sockaddr *)buf, cap, &len);
    CHECK(len == full - 5);
    CHECK(memcmp(buf + off + 1, name, 4) == 0);
    free(buf);

    struct sockaddr_in *in = calloc(1, sizeof *in);           /* the slot's port maps back */
    in->sin_family = AF_INET;
    in->sin_port = htons(21003);
    len = sizeof *in;
    unmap((struct sockaddr *)in, len, &len);
    CHECK(ntohs(in->sin_port) == 5000);
    free(in);

    char *two = malloc(sizeof fam);                           /* too short for the port: left alone */
    fam = AF_INET;
    memcpy(two, &fam, sizeof fam);
    len = sizeof(struct sockaddr_in);
    unmap((struct sockaddr *)two, (socklen_t)sizeof fam, &len);
    CHECK(len == sizeof(struct sockaddr_in));
    free(two);

    printf("fails=%d\n", fails);
    return fails != 0;
}
"""


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
def test_portmap_builds_cleanly(tmp_path):
    r = subprocess.run(
        [
            "gcc",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            "-o",
            str(tmp_path / "liblite_portmap.so"),
            str(SCRIPTS_DIR / "portmap.c"),
            "-ldl",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
def test_portmap_unmap_stays_in_the_callers_buffer(tmp_path):
    src = tmp_path / "harness.c"
    src.write_text(PORTMAP_HARNESS)
    exe = tmp_path / "harness"
    base = ["gcc", "-g", "-I", str(SCRIPTS_DIR), str(src), "-o", str(exe), "-ldl"]
    # AddressSanitizer where the toolchain has it; else the result checks only
    if subprocess.run(base + ["-fsanitize=address"], capture_output=True).returncode:
        subprocess.run(base, check=True, capture_output=True)
    r = subprocess.run(
        [str(exe)],
        capture_output=True,
        text=True,
        env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"},
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "fails=0" in r.stdout
