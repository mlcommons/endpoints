#!/usr/bin/env python3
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

"""Stop every container of this service's runtime (BASE): {"op": "stop"} to each exec socket under BASE, then SIGTERM to
its agents that are still alive (found in /proc by their argv, and only those whose ARMGP_BASE is BASE, so another
service or evaluation on the node keeps its desktops). usage: capreap.py BASE"""
import json, os, signal, socket, sys, time

base = sys.argv[1]
real_base = os.path.realpath(base)


def owned_by_this_base(pid):
    """True when the process's environment names this BASE (agents inherit ARMGP_BASE from the docker shim)."""
    try:
        environ = open('/proc/%s/environ' % pid, 'rb').read().split(b'\0')
    except OSError:
        return False
    for entry in environ:
        if entry.startswith(b'ARMGP_BASE='):
            value = entry[len(b'ARMGP_BASE='):].decode(errors='replace')
            return os.path.realpath(value) == real_base
    return False


ctr = os.path.join(base, 'ctr')
n = 0
for c in (os.listdir(ctr) if os.path.isdir(ctr) else []):
    sock = os.path.join(ctr, c, 'exec.sock')
    if not os.path.exists(sock):
        continue
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(60)
        s.connect(sock)
        s.sendmsg([json.dumps({'op': 'stop'}).encode()])
        s.recv(64)
        s.close()
        n += 1
    except OSError:
        pass
time.sleep(2)
k = 0
for pid in os.listdir('/proc'):
    if not pid.isdigit():
        continue
    try:
        argv = open('/proc/%s/cmdline' % pid, 'rb').read().split(b'\0')
    except OSError:
        continue
    is_agent = any(x.endswith((b'capagent.py', b'capagent2.py')) for x in argv) and b'run' in argv
    if is_agent and owned_by_this_base(pid):
        try:
            os.kill(int(pid), signal.SIGTERM); k += 1
        except ProcessLookupError:
            pass
print('capreap: stop sent to %d containers, SIGTERM to %d leftover agents' % (n, k))
