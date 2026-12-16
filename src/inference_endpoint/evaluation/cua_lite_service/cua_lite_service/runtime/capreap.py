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
its agents that are still alive. An agent is a `capagent2.py run` process (found in /proc by its argv) owned by this
user whose ARMGP_BASE is BASE, so another user, service or evaluation on the node keeps its desktops. usage: capreap.py BASE"""
import json, os, signal, socket, sys, time

AGENT = b'capagent2.py'


def owned_by_this_base(pid, real_base):
    """True when the process belongs to this user and its environment names this BASE (agents inherit ARMGP_BASE
    from the docker shim)."""
    try:
        if os.stat('/proc/%s' % pid).st_uid != os.getuid():
            return False
        environ = open('/proc/%s/environ' % pid, 'rb').read().split(b'\0')
    except OSError:
        return False                                   # exited, or not readable by this user: not ours
    for entry in environ:
        if entry.startswith(b'ARMGP_BASE='):
            value = entry[len(b'ARMGP_BASE='):].decode(errors='replace')
            return os.path.realpath(value) == real_base
    return False


def stop_containers(base):
    """{"op": "stop"} to every exec socket under BASE; returns how many agents answered."""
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
            pass                                       # agent already gone or not answering: the SIGTERM pass covers it
    return n


def reap_agents(real_base):
    """SIGTERM to every agent of this BASE still alive; returns how many were signalled."""
    k = 0
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            argv = open('/proc/%s/cmdline' % pid, 'rb').read().split(b'\0')
        except OSError:
            continue                                   # exited while listing
        is_agent = any(x.endswith(AGENT) for x in argv) and b'run' in argv
        if is_agent and owned_by_this_base(pid, real_base):
            try:
                os.kill(int(pid), signal.SIGTERM)
                k += 1
            except ProcessLookupError:
                pass                                   # exited since the check: nothing to stop
            except PermissionError:
                print('capreap: no permission to signal pid %s; left running' % pid)
    return k


def main(argv):
    base = argv[1]
    n = stop_containers(base)
    time.sleep(2)
    k = reap_agents(os.path.realpath(base))
    print('capreap: stop sent to %d containers, SIGTERM to %d leftover agents' % (n, k))


if __name__ == '__main__':
    main(sys.argv)
